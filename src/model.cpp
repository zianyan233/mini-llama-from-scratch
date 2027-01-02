#include "model.h"
#include "ops.h"
#include "ops_detail.h"
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

void require_shape(const Tensor& t, size_t rows, size_t cols, const char* name) {
    if (t.rows != rows || t.cols != cols ||
        (cols != 0 && rows > std::numeric_limits<size_t>::max() / cols) ||
        t.data.size() != rows * cols) {
        throw std::invalid_argument(std::string("Invalid tensor shape: ") + name);
    }
}

struct HeadLayout {
    size_t head_dim;
    size_t kv_dim;
    size_t queries_per_kv;
};

HeadLayout head_layout(size_t dim, size_t n_heads, size_t n_kv_heads) {
    if (dim == 0 || n_heads == 0 || n_kv_heads == 0 ||
        dim % n_heads != 0 || n_heads % n_kv_heads != 0) {
        throw std::invalid_argument("Invalid hidden dimension or query/KV head counts");
    }
    const size_t head_dim = dim / n_heads;
    if (head_dim % 2 != 0) {
        throw std::invalid_argument("RoPE requires an even head dimension");
    }
    return {head_dim, head_dim * n_kv_heads, n_heads / n_kv_heads};
}

void validate_block(size_t rows, size_t dim, size_t pos,
                    const TransformerBlockWeights& w, const KVCache& cache,
                    const HeadLayout& layout) {
    if (rows == 0 || w.w_gate.cols == 0) {
        throw std::invalid_argument("Empty input or FFN hidden dimension");
    }

    require_shape(w.attn_norm_w, 1, dim, "attention norm");
    require_shape(w.w_q, dim, dim, "Wq");
    require_shape(w.w_k, dim, layout.kv_dim, "Wk");
    require_shape(w.w_v, dim, layout.kv_dim, "Wv");
    require_shape(w.w_o, dim, dim, "Wo");
    require_shape(w.ffn_norm_w, 1, dim, "FFN norm");
    const size_t hidden_dim = w.w_gate.cols;
    require_shape(w.w_gate, dim, hidden_dim, "Wgate");
    require_shape(w.w_up, dim, hidden_dim, "Wup");
    require_shape(w.w_down, hidden_dim, dim, "Wdown");

    const size_t capacity = cache.key_cache.rows;
    require_shape(cache.key_cache, capacity, layout.kv_dim, "key cache");
    require_shape(cache.value_cache, capacity, layout.kv_dim, "value cache");
    // Use subtraction, not pos + rows, to avoid unsigned overflow.
    if (pos > capacity || rows > capacity - pos) {
        throw std::out_of_range("KV cache capacity exceeded");
    }
    if (cache.valid_tokens > capacity || (pos != 0 && pos != cache.valid_tokens)) {
        throw std::invalid_argument("KV cache position must append to the valid prefix");
    }
}

// All projected Q/K heads use the same adjacent-pair RoPE angles, based on
// head width rather than total projection width. Shapes and position range
// have already been validated by transformer_block.
void rotate_projected_qk(Tensor& q, Tensor& k, size_t head_dim, size_t pos) {
    const double width = static_cast<double>(head_dim);
    const auto frequency = [width](size_t column) {
        return std::pow(10000.0, -static_cast<double>(column) / width);
    };
    const auto rotate_pair = [head_dim](float* row, size_t cols, size_t column,
                                       double sine, double cosine) {
        for (size_t offset = 0; offset < cols; offset += head_dim) {
            const size_t j = offset + column;
            const double v0 = row[j];
            const double v1 = row[j + 1];
            row[j] = static_cast<float>(v0 * cosine - v1 * sine);
            row[j + 1] = static_cast<float>(v0 * sine + v1 * cosine);
        }
    };
    // No frequency table allocation for the single-token decode path. For
    // chunks, reuse one head-width table rather than one table per head.
    std::vector<double> frequencies;
    if (q.rows > 1) {
        frequencies.resize(head_dim / 2);
        for (size_t j = 0; j < head_dim; j += 2) {
            frequencies[j / 2] = frequency(j);
        }
    }
    for (size_t i = 0; i < q.rows; ++i) {
        const double position = static_cast<double>(pos + i);
        float* q_row = q.data.data() + i * q.cols;
        float* k_row = k.data.data() + i * k.cols;
        for (size_t j = 0; j < head_dim; j += 2) {
            const double freq = frequencies.empty() ? frequency(j) : frequencies[j / 2];
            const double angle = position * freq;
            const double sine = std::sin(angle);
            const double cosine = std::cos(angle);
            rotate_pair(q_row, q.cols, j, sine, cosine);
            rotate_pair(k_row, k.cols, j, sine, cosine);
        }
    }
}

bool classifier_is_tied(const LLaMAModel& model) {
    const auto& c = model.classifier;
    return c.rows == 0 && c.cols == 0 && c.data.empty();
}

} // namespace

void transformer_block(Tensor& x, size_t pos, const TransformerBlockWeights& w,
                       KVCache& cache, size_t n_heads) {
    transformer_block(x, pos, w, cache, n_heads, n_heads);
}

void transformer_block(Tensor& x, size_t pos, const TransformerBlockWeights& w,
                       KVCache& cache, size_t n_heads, size_t n_kv_heads) {
    if (n_kv_heads == 0) {
        n_kv_heads = n_heads;
    }
    const auto layout = head_layout(x.cols, n_heads, n_kv_heads);
    require_shape(x, x.rows, x.cols, "block input");
    validate_block(x.rows, x.cols, pos, w, cache, layout);

    const size_t head_dim = layout.head_dim;
    const size_t total_len = pos + x.rows; // validated above

    // 1. RMSNorm and query/key/value projection. K/V have the smaller GQA width.
    Tensor x_norm(x.rows, x.cols);
    rmsnorm(x, w.attn_norm_w, x_norm);
    Tensor q(x.rows, x.cols), k(x.rows, layout.kv_dim), v(x.rows, layout.kv_dim);
    matmul(x_norm, w.w_q, q);
    matmul(x_norm, w.w_k, k);
    matmul(x_norm, w.w_v, v);

    // 2. Rotate all new Q/K heads in place, sharing their RoPE angles.
    // The rotated K and unmodified V rows already match the cache layout.
    // No K-head buffer, K/V replication or history copies are needed.
    rotate_projected_qk(q, k, head_dim, pos);
    Tensor attn_v(x.rows, x.cols);
    std::vector<double> scores, weighted;
    if (pos == 0) {
        cache.reset(); // any overwritten old prefix is no longer valid
    }
    for (size_t i = 0; i < x.rows; ++i) {
        const size_t src = i * layout.kv_dim;
        const size_t dst = (pos + i) * layout.kv_dim;
        std::copy_n(k.data.data() + src, layout.kv_dim, cache.key_cache.data.data() + dst);
        std::copy_n(v.data.data() + src, layout.kv_dim, cache.value_cache.data.data() + dst);
    }

    // Attend directly to strided projected Q and cached K/V slices, writing
    // each head's result into its final row-major location. Reuse scratch;
    // there are no per-head query gathers or output scatters.
    for (size_t kv_h = 0; kv_h < n_kv_heads; ++kv_h) {
        const size_t kv_offset = kv_h * head_dim;
        const size_t first_q_head = kv_h * layout.queries_per_kv;
        for (size_t group_idx = 0; group_idx < layout.queries_per_kv; ++group_idx) {
            const size_t q_offset = (first_q_head + group_idx) * head_dim;
            // Query row i has absolute position pos+i, so keys > pos+i are
            // future tokens even when this is a resumed multi-token chunk.
            mini_llama_detail::attention_cached_head_slice(
                q, cache.key_cache, cache.value_cache, attn_v, q_offset,
                kv_offset, q_offset, head_dim, total_len, pos, scores, weighted);
        }
    }

    // 3. Output projection, residual, RMSNorm, SwiGLU, and final residual.
    // Keep x unchanged until the whole block succeeds; cache writes beyond
    // valid_tokens remain logically invisible if a later operation fails.
    Tensor updated(x.rows, x.cols);
    matmul(attn_v, w.w_o, updated);
    add(updated, x);
    rmsnorm(updated, w.ffn_norm_w, x_norm);
    Tensor ffn_out(x.rows, x.cols);
    swiglu(x_norm, w.w_gate, w.w_up, w.w_down, ffn_out);
    add(updated, ffn_out);
    x = std::move(updated);
    cache.valid_tokens = total_len;
}

void forward(LLaMAModel& model, int token_id, size_t pos, Tensor& logits) {
    const Config& c = model.config;
    if (c.dim <= 0 || c.hidden_dim <= 0 || c.n_layers < 0 ||
        c.n_heads <= 0 || c.n_kv_heads <= 0 || c.vocab_size <= 0 || c.seq_len <= 0) {
        throw std::invalid_argument("Invalid model configuration");
    }

    const size_t dim = static_cast<size_t>(c.dim);
    const size_t vocab = static_cast<size_t>(c.vocab_size);
    const size_t layers = static_cast<size_t>(c.n_layers);
    const size_t n_heads = static_cast<size_t>(c.n_heads);
    const size_t n_kv_heads = static_cast<size_t>(c.n_kv_heads);
    const size_t capacity = static_cast<size_t>(c.seq_len);
    const auto layout = head_layout(dim, n_heads, n_kv_heads);

    if (token_id < 0 || static_cast<size_t>(token_id) >= vocab) {
        throw std::out_of_range("Token id outside vocabulary");
    }
    if (pos >= capacity) {
        throw std::out_of_range("Position outside model context");
    }
    require_shape(model.token_embedding_table, vocab, dim, "embedding table");
    require_shape(model.final_norm_w, 1, dim, "final norm");
    require_shape(logits, 1, vocab, "logits");
    if (!classifier_is_tied(model)) {
        require_shape(model.classifier, vocab, dim, "classifier");
    }
    if (model.layers.size() != layers || model.caches.size() != layers) {
        throw std::invalid_argument("Layer or KV cache count does not match configuration");
    }

    // Validate all layers before changing even the first cache.
    for (size_t i = 0; i < layers; ++i) {
        if (model.layers[i].w_gate.cols != static_cast<size_t>(c.hidden_dim) ||
            model.caches[i].key_cache.rows != capacity) {
            throw std::invalid_argument("FFN dimension or cache capacity does not match configuration");
        }
        validate_block(1, dim, pos, model.layers[i], model.caches[i], layout);
    }

    Tensor x(1, dim);
    for (size_t j = 0; j < dim; ++j) {
        x(0, j) = model.token_embedding_table(static_cast<size_t>(token_id), j);
    }

    try {
        for (size_t i = 0; i < layers; ++i) {
            transformer_block(x, pos, model.layers[i], model.caches[i], n_heads, n_kv_heads);
        }

        // Final RMSNorm and LM head. Tied checkpoints use embedding rows;
        // untied checkpoints supply their own classifier in the same layout.
        Tensor normalized(1, dim);
        rmsnorm(x, model.final_norm_w, normalized);
        const Tensor& classifier = classifier_is_tied(model)
            ? model.token_embedding_table : model.classifier;
        // Publish logits only after every score is valid; a finite but
        // extreme checkpoint may still overflow float arithmetic.
        std::vector<float> checked_logits;
        checked_logits.reserve(vocab);
        const float* input = normalized.data.data();
        size_t i = 0;
        // Four independent row accumulators expose instruction-level
        // parallelism without changing the increasing-column reduction order
        // within any score. The classifier's row-major layout is unchanged.
        for (; vocab - i >= 4; i += 4) {
            const float* row0 = classifier.data.data() + i * dim;
            const float* row1 = row0 + dim;
            const float* row2 = row1 + dim;
            const float* row3 = row2 + dim;
            float score0 = 0.0f, score1 = 0.0f, score2 = 0.0f, score3 = 0.0f;
            for (size_t j = 0; j < dim; ++j) {
                const float value = input[j];
                score0 += value * row0[j];
                score1 += value * row1[j];
                score2 += value * row2[j];
                score3 += value * row3[j];
            }
            for (float score : {score0, score1, score2, score3}) {
                if (!std::isfinite(score)) {
                    throw std::domain_error("Nonfinite classifier logit");
                }
                checked_logits.push_back(score);
            }
        }
        for (; i < vocab; ++i) {
            const float* row = classifier.data.data() + i * dim;
            float score = 0.0f;
            for (size_t j = 0; j < dim; ++j) {
                score += input[j] * row[j];
            }
            if (!std::isfinite(score)) {
                throw std::domain_error("Nonfinite classifier logit");
            }
            checked_logits.push_back(score);
        }
        logits.data.swap(checked_logits);
    } catch (...) {
        // Previous valid prefix (pos>0) was never touched. For pos==0 the
        // old sequence may have been overwritten, so invalidate all layers.
        for (auto& cache : model.caches) {
            cache.valid_tokens = pos;
        }
        throw;
    }
}
