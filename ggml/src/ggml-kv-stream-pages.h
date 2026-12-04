#pragma once

#include "ggml-kv-stream.h"
#include "ggml-kv-stream-page-descriptor.h"

struct ggml_kv_stream_page_source {
    ggml_backend_memory_lease_t k_lease = nullptr;
    ggml_backend_memory_lease_t v_lease = nullptr;
    size_t tokens = 0;
    size_t k_offset = 0;
    size_t v_offset = 0;
};

struct ggml_kv_stream_page_plan;
using ggml_kv_stream_page_plan_t = ggml_kv_stream_page_plan *;

struct ggml_kv_stream_page_plan_view {
    ggml_kv_stream_shape shape;
    // Each page has local coordinates [0,tokens); rows retain the original attention coordinates.
    const ggml_kv_stream_span * pages = nullptr;
    // Host-resident serialized addresses, retained through their asynchronous metadata upload.
    const ggml_kv_stream_device_page * device_pages = nullptr;
    size_t count = 0;
    const uint32_t * rows = nullptr;
    size_t row_count = 0;
    size_t first = 0;
    size_t native_tokens = 0;
    size_t query_tokens = 0;
    uint64_t generation = 0;
};

// A row is (dense page index << 8) | local row, or ZERO_ROW. Physical sources retain their existing arena leases.
// The generation belongs to the caller's metadata/workspace binding. Callers order producers before readers.
// Leases preserve addresses; the caller keeps page contents stable through the last GPU read.
// Failure leaves output unchanged.
GGML_API ggml_kv_stream_result ggml_kv_stream_page_plan_make(
        const ggml_kv_stream_shape & shape, const ggml_kv_stream_page_source * pages, size_t count,
        const uint32_t * rows, size_t row_count, size_t first, size_t native_tokens,
        size_t query_tokens, uint64_t generation, ggml_kv_stream_page_plan_t & output);
GGML_API ggml_kv_stream_page_plan_t ggml_kv_stream_page_plan_retain(ggml_kv_stream_page_plan_t plan);
// Retain the plan through the last asynchronous reader; quiescing an arena does not retire GPU work.
GGML_API void ggml_kv_stream_page_plan_free(ggml_kv_stream_page_plan_t plan);
GGML_API bool ggml_kv_stream_page_plan_get_view(
        ggml_kv_stream_page_plan_t plan, uint64_t generation, ggml_kv_stream_page_plan_view & output);
