#include "loader.h"
#include "binary_io.h"

#include <algorithm>
#include <array>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

namespace {

using mini_llama_detail::BinaryReader;
using mini_llama_detail::U64;
using mini_llama_detail::checked_add;
using mini_llama_detail::checked_mul;
using mini_llama_detail::host_size;
constexpr U64 header_bytes = 7 * 4;
constexpr std::size_t transpose_capacity = 64 * 1024 / sizeof(float);

static_assert(std::numeric_limits<int>::max() >= std::numeric_limits<std::int32_t>::max());
static_assert(std::is_nothrow_move_assignable_v<LLaMAModel>,
              "transactional loader requires nonthrowing model move assignment");

struct Layout {
    Config config{};
    bool tied = true;
    bool has_rope = false;
    std::size_t kv_dim = 0;
    U64 rope_floats = 0;
};

Layout verify_layout(BinaryReader& file, std::size_t max_model_bytes) {
    if (file.size() < header_bytes)
        throw std::runtime_error("truncated 28-byte legacy checkpoint header");
    Layout layout;
    Config& p = layout.config;
    p.dim = file.i32();
    if (p.dim == 0x46554747 || p.dim == 0x616b3432)
        throw std::runtime_error("unsupported checkpoint format; expected legacy/v0 float32, not GGUF or versioned llama2.c");
    p.hidden_dim = file.i32();
    p.n_layers = file.i32();
    p.n_heads = file.i32();
    p.n_kv_heads = file.i32();
    const std::int32_t raw_vocab = file.i32();
    p.seq_len = file.i32();

    if (raw_vocab == std::numeric_limits<std::int32_t>::min() || raw_vocab == 0)
        throw std::runtime_error("invalid legacy vocabulary size");
    layout.tied = raw_vocab > 0;
    p.vocab_size = layout.tied ? raw_vocab : -raw_vocab;
    if (p.dim <= 0 || p.hidden_dim <= 0 || p.n_layers <= 0 || p.seq_len <= 0 ||
        p.vocab_size < 3 || p.n_heads <= 0 || p.n_kv_heads <= 0 ||
        p.dim % p.n_heads != 0 || p.n_heads % p.n_kv_heads != 0 ||
        (p.dim / p.n_heads) % 2 != 0)
        throw std::runtime_error("invalid legacy dimensions or attention head configuration");

    const U64 d = p.dim, h = p.hidden_dim, layers = p.n_layers, seq = p.seq_len;
    const U64 head_dim = p.dim / p.n_heads;
    const U64 kv = checked_mul(head_dim, p.n_kv_heads);
    layout.kv_dim = host_size(kv);
    const U64 embedding = checked_mul(p.vocab_size, d);
    const U64 square = checked_mul(d, d);
    const U64 kv_projection = checked_mul(d, kv);
    const U64 ffn = checked_mul(d, h);
    // Two norms, two d×d projections, two d×kv projections and three
    // d×h or h×d matrices per layer. On-disk matrices are output-major.
    U64 per_layer = checked_add(checked_mul(2, d), checked_mul(2, square));
    per_layer = checked_add(per_layer, checked_mul(2, kv_projection));
    per_layer = checked_add(per_layer, checked_mul(3, ffn));
    const U64 core_floats = checked_add(checked_add(embedding, checked_mul(layers, per_layer)), d);
    const U64 core_bytes = checked_add(header_bytes, checked_mul(core_floats, 4));
    // Two obsolete tables, each seq_len * head_dim/2 values.
    layout.rope_floats = checked_mul(seq, head_dim);
    U64 full_bytes = checked_add(core_bytes, checked_mul(layout.rope_floats, 4));
    if (!layout.tied)
        full_bytes = checked_add(full_bytes, checked_mul(embedding, 4));
    if (file.size() == full_bytes) {
        layout.has_rope = true;
    } else if (layout.tied && file.size() == core_bytes) {
        layout.has_rope = false;
    } else {
        throw std::runtime_error("checkpoint size does not match supported legacy/v0 layout");
    }

    const U64 weights = checked_add(core_floats, layout.tied ? 0 : embedding);
    const U64 cache = checked_mul(checked_mul(checked_mul(2, layers), seq), kv);
    const U64 temporary = std::min<U64>(transpose_capacity, std::max({square, kv_projection, ffn}));
    const U64 records = checked_mul(layers, sizeof(TransformerBlockWeights) + sizeof(KVCache));
    const U64 floats = checked_add(checked_add(weights, cache), temporary);
    const U64 estimate = checked_add(checked_mul(floats, 4), records);
    if (max_model_bytes == 0 || estimate > max_model_bytes)
        throw std::runtime_error("checkpoint requires more than the configured model memory budget");
    (void)host_size(estimate);
    return layout;
}

void read_tensor(BinaryReader& file, Tensor& tensor) {
    file.floats(tensor.data.data(), tensor.data.size());
}

void read_matrix(BinaryReader& file, std::size_t file_rows, std::size_t file_cols, Tensor& out) {
    out = Tensor(file_cols, file_rows);
    std::vector<float> scratch(std::min(transpose_capacity, out.data.size()));
    // File dimensions are positive. Read contiguous full rows when they fit;
    // if even one row is wider than scratch, split that single row instead.
    const auto block_cols = std::min(file_cols, scratch.size());
    const auto block_rows = scratch.size() / block_cols;
    for (std::size_t row = 0; row < file_rows; row += block_rows) {
        const auto rows = std::min(block_rows, file_rows - row);
        for (std::size_t col = 0; col < file_cols; col += block_cols) {
            const auto cols = std::min(block_cols, file_cols - col);
            file.floats(scratch.data(), rows * cols);
            for (std::size_t c = 0; c < cols; ++c) {
                float* dst = out.data.data() + (col + c) * file_rows + row;
                for (std::size_t r = 0; r < rows; ++r)
                    dst[r] = scratch[r * cols + c];
            }
        }
    }
}

void discard_rope(BinaryReader& file, U64 count) {
    // The engine recomputes standard RoPE. Validate and discard the old
    // tables in small blocks instead of allocating another large array.
    std::array<float, 1024> buffer{};
    while (count != 0) {
        const auto take = static_cast<std::size_t>(std::min<U64>(count, buffer.size()));
        file.floats(buffer.data(), take);
        count -= take;
    }
}

} // namespace

bool load_model(const std::string& checkpoint_path, LLaMAModel& model) {
    return load_model(checkpoint_path, model, kDefaultModelMemoryBytes);
}

bool load_model(const std::string& checkpoint_path, LLaMAModel& model,
                std::size_t max_model_bytes) {
    try {
        BinaryReader file(checkpoint_path);
        const auto layout = verify_layout(file, max_model_bytes);
        LLaMAModel result{};
        result.config = layout.config;
        const auto& p = result.config;
        const std::size_t d = p.dim, h = p.hidden_dim, kv = layout.kv_dim;
        result.token_embedding_table = Tensor(p.vocab_size, d);
        read_tensor(file, result.token_embedding_table);
        result.layers.resize(p.n_layers);

        for (auto& layer : result.layers) {
            layer.attn_norm_w = Tensor(1, d);
            read_tensor(file, layer.attn_norm_w);
        }
        for (auto& layer : result.layers) read_matrix(file, d, d, layer.w_q);
        for (auto& layer : result.layers) read_matrix(file, kv, d, layer.w_k);
        for (auto& layer : result.layers) read_matrix(file, kv, d, layer.w_v);
        for (auto& layer : result.layers) read_matrix(file, d, d, layer.w_o);
        for (auto& layer : result.layers) {
            layer.ffn_norm_w = Tensor(1, d);
            read_tensor(file, layer.ffn_norm_w);
        }
        for (auto& layer : result.layers) read_matrix(file, h, d, layer.w_gate);
        for (auto& layer : result.layers) read_matrix(file, d, h, layer.w_down);
        for (auto& layer : result.layers) read_matrix(file, h, d, layer.w_up);

        result.final_norm_w = Tensor(1, d);
        read_tensor(file, result.final_norm_w);
        if (layout.has_rope) discard_rope(file, layout.rope_floats);
        if (!layout.tied) {
            result.classifier = Tensor(p.vocab_size, d);
            read_tensor(file, result.classifier);
        }
        file.finish();

        result.caches.reserve(p.n_layers);
        for (int i = 0; i < p.n_layers; ++i)
            result.caches.emplace_back(p.seq_len, kv);
        model = std::move(result);
        return true;
    } catch (const std::exception& error) {
        std::cerr << "[model loader] " << error.what() << '\n';
        return false;
    }
}
