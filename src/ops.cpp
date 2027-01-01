#include "ops.h"
#include "ops_detail.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

namespace {

void require(bool condition, const char* message) {
    if (!condition) {
        throw std::invalid_argument(message);
    }
}

// Contiguous row update; no architecture-specific intrinsics or alignment
// requirement. The compiler can vectorize this inner loop.
void accumulate_row(float* dst, const float* src, std::size_t count, float a) {
    for (std::size_t j = 0; j < count; ++j) {
        dst[j] += a * src[j];
    }
}

}  // namespace

/**
 * C = A * B. Unlike i,j,k, traversing B and C in the inner j loop gives
 * contiguous accesses in row-major storage. The reduction order for each
 * C(i,j) remains increasing k. Tile sizes are a portable heuristic, not a
 * claim about cache hit rates on a particular CPU.
 */
void matmul(const Tensor& a, const Tensor& b, Tensor& c) {
    a.validate();
    b.validate();
    c.validate();
    require(a.cols == b.rows && c.rows == a.rows && c.cols == b.cols,
            "matmul: incompatible input/output shapes");

    if (c.data.empty()) {
        return;
    }
    if (&c == &a || &c == &b) {
        Tensor result(c.rows, c.cols);
        matmul(a, b, result);
        c.data.swap(result.data);
        return;
    }

    std::fill(c.data.begin(), c.data.end(), 0.0f);
    const std::size_t m = a.rows;
    const std::size_t n = b.cols;
    const std::size_t inner = a.cols;
    if (inner == 0) {
        return;
    }

    // Token-by-token decoding typically has M=1. Stream each entire B row,
    // avoiding the extra tile loops for this important special case.
    if (m == 1) {
        for (std::size_t k = 0; k < inner; ++k) {
            accumulate_row(c.data.data(), b.data.data() + k * n,
                           n, a.data[k]);
        }
        return;
    }

    constexpr std::size_t block_m = 16;
    constexpr std::size_t block_k = 32;
    constexpr std::size_t block_n = 128;

    for (std::size_t i0 = 0; i0 < m;) {
        const std::size_t i_end = i0 + std::min(block_m, m - i0);
        for (std::size_t k0 = 0; k0 < inner;) {
            const std::size_t k_end = k0 + std::min(block_k, inner - k0);
            for (std::size_t j0 = 0; j0 < n;) {
                const std::size_t j_end = j0 + std::min(block_n, n - j0);
                for (std::size_t i = i0; i < i_end; ++i) {
                    const float* a_row = a.data.data() + i * inner;
                    float* c_tile = c.data.data() + i * n + j0;
                    for (std::size_t k = k0; k < k_end; ++k) {
                        const float* b_tile = b.data.data() + k * n + j0;
                        accumulate_row(c_tile, b_tile, j_end - j0, a_row[k]);
                    }
                }
                j0 = j_end;
            }
            k0 = k_end;
        }
        i0 = i_end;
    }
}

/** A 16x16 tiled transpose with clipped boundaries for irregular sizes. */
void transpose(const Tensor& k, Tensor& k_T) {
    k.validate();
    k_T.validate();
    require(k.rows == k_T.cols && k.cols == k_T.rows,
            "transpose: incompatible input/output shapes");
    if (k.data.empty()) {
        return;
    }
    if (&k == &k_T) {
        Tensor result(k_T.rows, k_T.cols);
        transpose(k, result);
        k_T.data.swap(result.data);
        return;
    }

    constexpr std::size_t block = 16;
    for (std::size_t i = 0; i < k.rows;) {
        const std::size_t i_end = i + std::min(block, k.rows - i);
        for (std::size_t j = 0; j < k.cols;) {
            const std::size_t j_end = j + std::min(block, k.cols - j);
            for (std::size_t r = i; r < i_end; ++r) {
                const float* row = k.data.data() + r * k.cols;
                for (std::size_t c = j; c < j_end; ++c) {
                    k_T.data[c * k_T.cols + r] = row[c];
                }
            }
            j = j_end;
        }
        i = i_end;
    }
}

/** Subtract each row maximum before exponentiation; accumulate the denominator in double. */
void softmax(Tensor& x) {
    x.validate();
    if (x.rows == 0) {
        return;
    }
    require(x.cols != 0, "softmax: nonempty rows require at least one column");

    for (std::size_t i = 0; i < x.rows; ++i) {
        float* row = x.data.data() + i * x.cols;
        float maximum = -std::numeric_limits<float>::infinity();
        for (std::size_t j = 0; j < x.cols; ++j) {
            if (std::isnan(row[j]) || row[j] == std::numeric_limits<float>::infinity()) {
                throw std::domain_error("softmax: NaN or positive infinity");
            }
            maximum = std::max(maximum, row[j]);
        }
        if (!std::isfinite(maximum)) {
            throw std::domain_error("softmax: no finite value in row");
        }

        double sum = 0.0;
        for (std::size_t j = 0; j < x.cols; ++j) {
            const double exponent = std::exp(static_cast<double>(row[j]) - maximum);
            row[j] = static_cast<float>(exponent);
            sum += exponent;
        }
        const double inv_sum = 1.0 / sum;
        for (std::size_t j = 0; j < x.cols; ++j) {
            row[j] = static_cast<float>(static_cast<double>(row[j]) * inv_sum);
        }
    }
}

namespace {

// The callers validate all shapes, ranges and aliases. Access one contiguous
// column slice per row, without materializing a copy of a cached head history.
// Both the regular and cached paths use the same increasing-order reductions.
void attention_compute(const Tensor& q, const Tensor& k, const Tensor& v,
                       Tensor& output, std::size_t query_column,
                       std::size_t query_width, std::size_t key_column,
                       std::size_t value_column, std::size_t output_column,
                       std::size_t value_width, std::size_t query_offset,
                       std::vector<double>& scores, std::vector<double>& weighted) {
    const std::size_t max_visible = query_offset + q.rows;

    // Only the prefix used by at least one query matters. A cached head must
    // neither test nor read other heads or unused future cache rows.
    if (value_column == 0 && value_width == v.cols) {
        for (std::size_t p = 0; p < max_visible * v.cols; ++p) {
            if (!std::isfinite(v.data[p])) {
                throw std::domain_error("attention: nonfinite visible value");
            }
        }
    } else {
        for (std::size_t row = 0; row < max_visible; ++row) {
            const float* v_row = v.data.data() + row * v.cols + value_column;
            for (std::size_t col = 0; col < value_width; ++col) {
                if (!std::isfinite(v_row[col])) {
                    throw std::domain_error("attention: nonfinite visible value");
                }
            }
        }
    }
    scores.resize(max_visible);
    weighted.resize(value_width);
    const double scale = 1.0 / std::sqrt(static_cast<double>(query_width));

    for (std::size_t i = 0; i < q.rows; ++i) {
        const std::size_t visible = query_offset + i + 1;
        const float* q_row = q.data.data() + i * q.cols + query_column;
        double maximum = -std::numeric_limits<double>::infinity();

        for (std::size_t j = 0; j < visible; ++j) {
            const float* k_row = k.data.data() + j * k.cols + key_column;
            double dot = 0.0;
            for (std::size_t h = 0; h < query_width; ++h) {
                dot += static_cast<double>(q_row[h]) * k_row[h];
            }
            const double score = dot * scale;
            if (!std::isfinite(score)) {
                throw std::domain_error("attention: nonfinite visible score");
            }
            scores[j] = score;
            maximum = std::max(maximum, score);
        }

        double sum = 0.0;
        std::fill(weighted.begin(), weighted.end(), 0.0);
        for (std::size_t j = 0; j < visible; ++j) {
            const double weight = std::exp(scores[j] - maximum);
            sum += weight;
            // A zero probability need not touch the value row.
            if (weight == 0.0) {
                continue;
            }
            const float* v_row = v.data.data() + j * v.cols + value_column;
            for (std::size_t col = 0; col < value_width; ++col) {
                weighted[col] += weight * v_row[col];
            }
        }
        const double inv_sum = 1.0 / sum;
        float* out_row = output.data.data() + i * output.cols + output_column;
        for (std::size_t col = 0; col < value_width; ++col) {
            out_row[col] = static_cast<float>(weighted[col] * inv_sum);
        }
    }
}

} // namespace

void attention(const Tensor& q, const Tensor& k, const Tensor& v, Tensor& output) {
    // Historical single-query calls attend to the entire cached prefix.
    // For chunked prefill callers should use the explicit-offset overload.
    const std::size_t query_offset = q.rows == 1 && k.rows != 0 ? k.rows - 1 : 0;
    attention(q, k, v, output, query_offset);
}

/**
 * Causal scaled dot-product attention. Only one row of scores is retained;
 * no [query length, key length] score tensor or separate K transpose.
 * Double intermediates avoid premature overflow for finite float inputs.
 */
void attention(const Tensor& q, const Tensor& k, const Tensor& v,
               Tensor& output, std::size_t query_offset) {
    q.validate();
    k.validate();
    v.validate();
    output.validate();
    require(q.cols == k.cols && k.rows == v.rows &&
                output.rows == q.rows && output.cols == v.cols,
            "attention: incompatible input/output shapes");
    require(query_offset <= k.rows && q.rows <= k.rows - query_offset,
            "attention: query range exceeds key positions");
    if (q.rows == 0) {
        return;
    }
    require(q.cols != 0, "attention: nonempty queries require positive head width");
    if (output.data.empty()) {
        return;
    }
    if (&output == &q || &output == &k || &output == &v) {
        Tensor result(output.rows, output.cols);
        attention(q, k, v, result, query_offset);
        output.data.swap(result.data);
        return;
    }

    std::vector<double> scores, weighted;
    attention_compute(q, k, v, output, 0, q.cols, 0, 0, 0, output.cols,
                      query_offset, scores, weighted);
}

void mini_llama_detail::attention_cached_head(
    const Tensor& q, const Tensor& key_cache, const Tensor& value_cache,
    Tensor& output, std::size_t kv_offset, std::size_t total_len,
    std::size_t query_offset, std::vector<double>& scores,
    std::vector<double>& weighted) {
    require(output.cols == q.cols, "cached attention: incompatible input/output shapes");
    attention_cached_head_slice(q, key_cache, value_cache, output, 0, kv_offset,
                                0, q.cols, total_len, query_offset, scores, weighted);
}

void mini_llama_detail::attention_cached_head_slice(
    const Tensor& q, const Tensor& key_cache, const Tensor& value_cache,
    Tensor& output, std::size_t q_column, std::size_t kv_offset,
    std::size_t output_column, std::size_t head_width, std::size_t total_len,
    std::size_t query_offset, std::vector<double>& scores,
    std::vector<double>& weighted) {
    q.validate();
    key_cache.validate();
    value_cache.validate();
    output.validate();
    require(key_cache.rows == value_cache.rows &&
                key_cache.cols == value_cache.cols &&
                output.rows == q.rows,
            "cached attention: incompatible input/output shapes");
    require(q_column <= q.cols && head_width <= q.cols - q_column &&
                output_column <= output.cols && head_width <= output.cols - output_column,
            "cached attention: head slice exceeds query/output width");
    require(kv_offset <= key_cache.cols && head_width <= key_cache.cols - kv_offset,
            "cached attention: head slice exceeds cache width");
    require(total_len <= key_cache.rows && query_offset <= total_len &&
                q.rows <= total_len - query_offset,
            "cached attention: query range exceeds available cache prefix");
    require(&output != &q && &output != &key_cache && &output != &value_cache &&
                &scores != &weighted,
            "cached attention: overlapping output or scratch vectors");
    if (q.rows == 0) {
        return;
    }
    require(head_width != 0, "cached attention: nonempty queries require positive head width");
    attention_compute(q, key_cache, value_cache, output, q_column, head_width,
                      kv_offset, kv_offset, output_column, head_width,
                      query_offset, scores, weighted);
}

/**
 * RMSNorm: summing squares in double avoids premature overflow/underflow for
 * large/small finite float values. Read the entire row before computing output,
 * so using the input tensor as output is safe.
 */
void rmsnorm(const Tensor& x, const Tensor& w, Tensor& output, float eps) {
    x.validate();
    w.validate();
    output.validate();
    require(w.rows == 1 && w.cols == x.cols &&
                output.rows == x.rows && output.cols == x.cols,
            "rmsnorm: incompatible input/weight/output shapes");
    require(std::isfinite(eps) && eps >= 0.0f,
            "rmsnorm: epsilon must be finite and nonnegative");
    if (x.rows == 0) {
        return;
    }
    require(x.cols != 0, "rmsnorm: nonempty rows require positive width");
    for (float weight : w.data) {
        if (!std::isfinite(weight)) {
            throw std::domain_error("rmsnorm: nonfinite weight");
        }
    }

    const double width = static_cast<double>(x.cols);
    for (std::size_t i = 0; i < x.rows; ++i) {
        const float* row = x.data.data() + i * x.cols;
        float* dest = output.data.data() + i * output.cols;
        double sum = 0.0;
        for (std::size_t j = 0; j < x.cols; ++j) {
            const double value = row[j];
            sum += value * value;
        }
        const double rms = std::sqrt(sum / width + static_cast<double>(eps));
        if (rms == 0.0 || !std::isfinite(rms)) {
            throw std::domain_error("rmsnorm: zero or nonfinite denominator");
        }
        const double inv = 1.0 / rms;
        for (std::size_t j = 0; j < x.cols; ++j) {
            dest[j] = static_cast<float>(static_cast<double>(row[j]) * inv * w.data[j]);
        }
    }
}

/** For negative inputs use exp(x), not exp(-x); very small negative results round to float only at the end. */
void silu(Tensor& x) {
    x.validate();
    for (float& f : x.data) {
        if (f >= 0.0f) {
            f = f / (1.0f + std::exp(-f));
        } else if (f == -std::numeric_limits<float>::infinity()) {
            f = -0.0f;
        } else if (f < -80.0f) {
            const double value = f;
            const double e = std::exp(value);
            f = static_cast<float>(value * e / (1.0 + e));
        } else {
            const float e = std::exp(f);
            f = f * e / (1.0f + e);
        }
    }
}

void swiglu(const Tensor& x, const Tensor& w_gate, const Tensor& w_up,
            const Tensor& w_down, Tensor& output) {
    x.validate();
    w_gate.validate();
    w_up.validate();
    w_down.validate();
    output.validate();
    require(w_gate.rows == x.cols && w_up.rows == x.cols &&
                w_gate.cols == w_up.cols && w_down.rows == w_gate.cols &&
                output.rows == x.rows && output.cols == w_down.cols,
            "swiglu: incompatible input/weight/output shapes");
    if (output.data.empty()) {
        return;
    }

    Tensor gate(x.rows, w_gate.cols);
    Tensor up(x.rows, w_up.cols);
    matmul(x, w_gate, gate);
    matmul(x, w_up, up);
    silu(gate);

    // Reuse gate as hidden; no third intermediate tensor is necessary.
    for (std::size_t i = 0; i < gate.data.size(); ++i) {
        gate.data[i] *= up.data[i];
    }
    matmul(gate, w_down, output);
}

/** RoPE: compute each frequency once per call, pairing adjacent elements. */
void rope(Tensor& x, std::size_t pos, float theta_base) {
    x.validate();
    require(x.cols % 2 == 0, "rope: feature width must be even");
    require(std::isfinite(theta_base) && theta_base > 0.0f,
            "rope: theta_base must be finite and positive");
    if (x.rows != 0 && x.rows - 1 > std::numeric_limits<std::size_t>::max() - pos) {
        throw std::overflow_error("rope: position range overflow");
    }
    if (x.data.empty()) {
        return;
    }

    const double base = theta_base;
    const double width = static_cast<double>(x.cols);
    const auto frequency = [&](std::size_t column) {
        return std::pow(base, -static_cast<double>(column) / width);
    };

    // Avoid allocating this table on the single-token decoding path.
    std::vector<double> frequencies;
    if (x.rows > 1) {
        frequencies.resize(x.cols / 2);
        for (std::size_t j = 0; j < x.cols; j += 2) {
            frequencies[j / 2] = frequency(j);
        }
    }
    for (std::size_t i = 0; i < x.rows; ++i) {
        float* row = x.data.data() + i * x.cols;
        const double position = static_cast<double>(pos + i);
        for (std::size_t j = 0; j < x.cols; j += 2) {
            const double freq = frequencies.empty() ? frequency(j) : frequencies[j / 2];
            const double angle = position * freq;
            const double sine = std::sin(angle);
            const double cosine = std::cos(angle);
            const double v0 = row[j];
            const double v1 = row[j + 1];
            row[j] = static_cast<float>(v0 * cosine - v1 * sine);
            row[j + 1] = static_cast<float>(v0 * sine + v1 * cosine);
        }
    }
}

void add(Tensor& a, const Tensor& b) {
    a.validate();
    b.validate();
    require(a.rows == b.rows && a.cols == b.cols,
            "add: incompatible shapes");
    for (std::size_t i = 0; i < a.data.size(); ++i) {
        a.data[i] += b.data[i];
    }
}
