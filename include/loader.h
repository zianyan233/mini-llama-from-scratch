#pragma once
#include "model.h"
#include <cstddef>
#include <string>

inline constexpr std::size_t kDefaultModelMemoryBytes = 1024ULL * 1024 * 1024;

// Loads little-endian llama2.c legacy/v0 float32 weights. Tied classifiers
// may omit the obsolete RoPE tables (the original compact mini format);
// untied classifiers require the complete legacy layout.
// Failure leaves the supplied model unchanged.
bool load_model(const std::string& checkpoint_path, LLaMAModel& model);

// Limits estimated allocations for the new model, KV caches, container
// records and bounded transpose scratch. Not a process-wide RAM limit:
// e.g. the previous model remains resident until a reload succeeds.
bool load_model(const std::string& checkpoint_path, LLaMAModel& model,
                std::size_t max_model_bytes);
