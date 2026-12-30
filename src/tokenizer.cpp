#include "tokenizer.h"
#include "binary_io.h"

#include <bit>
#include <cstdint>
#include <iostream>
#include <limits>
#include <queue>
#include <stdexcept>
#include <string_view>
#include <type_traits>
#include <utility>

namespace {

using mini_llama_detail::BinaryReader;
using mini_llama_detail::finite_bits;

constexpr std::size_t max_vocabulary = 262144;
constexpr std::size_t max_file_bytes = 64 * 1024 * 1024;
constexpr std::size_t max_piece_bytes = 1024 * 1024;
constexpr std::size_t max_text_bytes = 1024 * 1024;
// Encoding creates at most one node per input byte plus the optional dummy
// prefix. Every successful merge removes one live node, so a node's
// generation can increase at most node_count - 1 times.
using NodeIndex = std::uint32_t;
using NodeGeneration = std::uint32_t;
constexpr NodeIndex no_index = std::numeric_limits<NodeIndex>::max();
static_assert(max_text_bytes + 1 < no_index,
              "tokenizer input bound must fit compact node indices");
static_assert(max_text_bytes <= std::numeric_limits<NodeGeneration>::max(),
              "tokenizer merge bound must fit compact node generations");
static_assert(std::is_nothrow_move_assignable_v<Tokenizer>,
              "transactional tokenizer load requires nonthrowing move assignment");

int hex_digit(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    return -1;
}

// A byte fallback token is exactly <0xHH>, not an arbitrary string
// that happens to begin with that marker.
int byte_piece(std::string_view piece) {
    if (piece.size() != 6 || piece.substr(0, 3) != "<0x" || piece[5] != '>')
        return -1;
    const int hi = hex_digit(piece[3]), lo = hex_digit(piece[4]);
    return (hi < 0 || lo < 0) ? -1 : hi * 16 + lo;
}

bool continuation(unsigned char c) { return (c & 0xc0U) == 0x80U; }

// Recognize a single legal UTF-8 scalar, or consume one byte for a malformed
// sequence. This also preserves arbitrary binary input through byte fallback.
std::size_t utf8_length(std::string_view text, std::size_t i) {
    const auto c = static_cast<unsigned char>(text[i]);
    std::size_t n = 1;
    if (c >= 0xc2 && c <= 0xdf) n = 2;
    else if (c >= 0xe0 && c <= 0xef) n = 3;
    else if (c >= 0xf0 && c <= 0xf4) n = 4;
    if (n == 1 || n > text.size() - i) return 1;
    const auto second = static_cast<unsigned char>(text[i + 1]);
    if (!continuation(second) ||
        (c == 0xe0 && second < 0xa0) || (c == 0xed && second >= 0xa0) ||
        (c == 0xf0 && second < 0x90) || (c == 0xf4 && second >= 0x90))
        return 1;
    for (std::size_t j = 2; j < n; ++j) {
        if (!continuation(static_cast<unsigned char>(text[i + j]))) return 1;
    }
    return n;
}

struct Node {
    int id;
    NodeIndex prev, next;
    NodeGeneration version = 0;
    bool alive = true;
};

struct Merge {
    float score;
    int token;
    NodeIndex left, right;
    NodeGeneration left_version, right_version;
};

struct MergePriority {
    bool operator()(const Merge& a, const Merge& b) const {
        // Left indices preserve the ordering of live nodes. Equal-score
        // merges therefore select the leftmost pair, independent of hash order.
        if (a.score != b.score) return a.score < b.score;
        return a.left > b.left;
    }
};

} // namespace

bool Tokenizer::load(const std::string& tokenizer_path, int count) {
    try {
        if (count < 3 || static_cast<std::size_t>(count) > max_vocabulary)
            throw std::runtime_error("tokenizer vocabulary size outside supported range");
        BinaryReader file(tokenizer_path);
        if (file.size() > max_file_bytes ||
            file.size() < 4 + static_cast<std::uint64_t>(count) * 9)
            throw std::runtime_error("tokenizer file size outside supported range or too short");

        const auto max_length = file.u32();
        if (max_length == 0 || max_length > max_piece_bytes)
            throw std::runtime_error("invalid maximum token byte length");
        Tokenizer result;
        result.vocab_size = count;
        result.max_token_length = static_cast<int>(max_length);
        result.vocab.reserve(count);
        result.vocab_scores.reserve(count);
        result.token_to_id.reserve(count);

        for (int id = 0; id < count; ++id) {
            const float score = file.fp32();
            const auto length = file.u32();
            if (length == 0 || length > max_length || length > file.remaining())
                throw std::runtime_error("invalid or truncated token piece length");
            std::string piece(length, '\0');
            file.read(piece.data(), length);
            if (!result.token_to_id.emplace(piece, id).second)
                throw std::runtime_error("duplicate tokenizer piece");
            const int byte = byte_piece(piece);
            if (byte >= 0) {
                if (id < 3 || result.byte_token_ids_[byte] != -1)
                    throw std::runtime_error("invalid or duplicate byte fallback token");
                result.byte_token_ids_[byte] = id;
            }
            result.vocab.push_back(std::move(piece));
            result.vocab_scores.push_back(score);
        }
        file.finish();
        *this = std::move(result);
        return true;
    } catch (const std::exception& error) {
        std::cerr << "[tokenizer] " << error.what() << '\n';
        return false;
    }
}

std::string Tokenizer::decode(int token_id) const {
    return decode(token_id, -1);
}

std::string Tokenizer::decode(int token_id, int previous_token_id) const {
    if (token_id < 0 || token_id >= vocab_size ||
        static_cast<std::size_t>(token_id) >= vocab.size() || token_id == 1 || token_id == 2)
        return {};
    const auto& piece = vocab[token_id];
    const int byte = token_id >= 3 ? byte_piece(piece) : -1;
    if (byte >= 0) return std::string(1, static_cast<char>(byte));
    if (previous_token_id == 1 && !piece.empty() && piece.front() == ' ')
        return piece.substr(1);
    return piece;
}

std::vector<int> Tokenizer::encode(const std::string& text) const {
    return encode(text, false);
}

std::vector<int> Tokenizer::encode(const std::string& text, bool add_dummy_prefix) const {
    if (text.empty()) return {};
    if (text.size() > max_text_bytes)
        throw std::runtime_error("tokenizer input exceeds 1 MiB");
    if (vocab_size < 3 || vocab.size() != static_cast<std::size_t>(vocab_size) ||
        vocab_scores.size() != vocab.size() || max_token_length <= 0)
        throw std::runtime_error("tokenizer must be successfully loaded before encoding");

    // The public vocabulary fields are retained for source compatibility;
    // validate an observed lookup rather than using an unchecked mutable ID.
    const auto lookup = [this](const std::string& piece) -> int {
        const auto it = token_to_id.find(piece);
        if (it == token_to_id.end()) return -1;
        const int id = it->second;
        if (id < 0 || static_cast<std::size_t>(id) >= vocab.size() || vocab[id] != piece)
            throw std::runtime_error("inconsistent tokenizer lookup table");
        // Special tokens and byte markers must never be synthesized by
        // ordinary textual BPE merges.
        if (id < 3 || byte_piece(piece) >= 0) return -1;
        return id;
    };

    std::vector<int> initial;
    initial.reserve(text.size() + (add_dummy_prefix ? 1 : 0));
    if (add_dummy_prefix) {
        const int id = lookup(" ");
        if (id < 0) throw std::runtime_error("dummy prefix requested but tokenizer has no space piece");
        initial.push_back(id);
    }
    for (std::size_t i = 0; i < text.size();) {
        const auto n = utf8_length(text, i);
        const int id = lookup(text.substr(i, n));
        if (id >= 0) {
            initial.push_back(id);
        } else {
            for (std::size_t j = 0; j < n; ++j) {
                const auto byte = static_cast<unsigned char>(text[i + j]);
                const int fallback = byte_token_ids_[byte];
                if (fallback < 3 || fallback >= vocab_size ||
                    byte_piece(vocab[fallback]) != byte)
                    throw std::runtime_error("input byte is missing a valid tokenizer fallback piece");
                initial.push_back(fallback);
            }
        }
        i += n;
    }
    if (initial.size() < 2) return initial;

    // Use stable indices and a heap of adjacent merge candidates instead of
    // rescanning the entire token list after every merge. Candidate versions
    // invalidate stale heap entries whenever either endpoint changes.
    if (initial.size() >= no_index)
        throw std::runtime_error("tokenizer node count exceeds internal index range");
    const auto node_count = static_cast<NodeIndex>(initial.size());
    std::vector<Node> nodes;
    nodes.reserve(node_count);
    for (NodeIndex i = 0; i < node_count; ++i) {
        const NodeIndex prev = i == 0 ? no_index : static_cast<NodeIndex>(i - 1);
        const NodeIndex next = i + 1 == node_count ? no_index : static_cast<NodeIndex>(i + 1);
        nodes.push_back(Node{initial[i], prev, next});
    }
    std::priority_queue<Merge, std::vector<Merge>, MergePriority> pending;
    const auto add_pair = [&](NodeIndex left) {
        if (left == no_index || !nodes[left].alive) return;
        const auto right = nodes[left].next;
        if (right == no_index) return;
        const auto& a = vocab[nodes[left].id];
        const auto& b = vocab[nodes[right].id];
        // Raw byte pieces are atomic: treating their display markers as
        // literal text during merging would break exact byte round-trips.
        if (byte_piece(a) >= 0 || byte_piece(b) >= 0) return;
        const auto limit = static_cast<std::size_t>(max_token_length);
        if (a.size() > limit || b.size() > limit - a.size()) return;
        const int id = lookup(a + b);
        if (id < 0) return;
        const float score = vocab_scores[id];
        if (!finite_bits(std::bit_cast<std::uint32_t>(score)))
            throw std::runtime_error("nonfinite tokenizer merge score");
        pending.push(Merge{score, id, left, right, nodes[left].version, nodes[right].version});
    };
    for (NodeIndex i = 0; i + 1 < node_count; ++i) add_pair(i);

    while (!pending.empty()) {
        const auto best = pending.top();
        pending.pop();
        auto& left = nodes[best.left];
        auto& right = nodes[best.right];
        if (!left.alive || !right.alive || left.next != best.right ||
            left.version != best.left_version || right.version != best.right_version)
            continue;
        left.id = best.token;
        ++left.version;
        left.next = right.next;
        right.alive = false;
        if (left.next != no_index) nodes[left.next].prev = best.left;
        add_pair(left.prev);
        add_pair(best.left);
    }

    std::vector<int> result;
    result.reserve(initial.size());
    for (NodeIndex i = 0; i != no_index; i = nodes[i].next)
        result.push_back(nodes[i].id);
    return result;
}
