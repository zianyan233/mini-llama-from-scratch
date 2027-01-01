#pragma once

#include "tensor.h"
#include <cstddef>
#include <vector>

namespace mini_llama_detail {

// Internal attention over one contiguous head slice of row-major KV caches.
// The caller provides reusable scratch vectors. Output and scratch must not alias
// their corresponding inputs. total_len is the available prefix (not capacity).
void attention_cached_head(const Tensor& q, const Tensor& key_cache,
                           const Tensor& value_cache, Tensor& output,
                           std::size_t kv_offset, std::size_t total_len,
                           std::size_t query_offset, std::vector<double>& scores,
                           std::vector<double>& weighted);

// Same kernel with explicit, independently strided query and output rows.
// Each selected slice has head_width columns. Only that output slice is
// written; unrelated query/cache columns and unused cache rows are ignored.
void attention_cached_head_slice(
    const Tensor& q, const Tensor& key_cache, const Tensor& value_cache,
    Tensor& output, std::size_t q_column, std::size_t kv_offset,
    std::size_t output_column, std::size_t head_width, std::size_t total_len,
    std::size_t query_offset, std::vector<double>& scores,
    std::vector<double>& weighted);

} // namespace mini_llama_detail
