#pragma once

#include "kv-stream-span.h"
#include "../../include/ggml.h"
#include "../ggml-kv-stream-page-descriptor.h"

static constexpr uint32_t GGML_CUDA_KV_ZERO_ROW = GGML_KV_STREAM_ZERO_ROW;
static constexpr uint32_t GGML_CUDA_KV_PAGE_READABLE = GGML_KV_STREAM_PAGE_VALID;
using ggml_cuda_kv_page = ggml_kv_stream_device_page;

using ggml_cuda_kv_page_layout = ggml_kv_stream_page_metadata_layout;

static constexpr bool ggml_cuda_kv_page_format_supported(int32_t key, int32_t value) {
    return (key == GGML_TYPE_Q8_0 && (value == GGML_TYPE_Q4_0 || value == GGML_TYPE_Q8_0)) ||
        (key == GGML_TYPE_Q4_0 && value == GGML_TYPE_Q4_0);
}

static constexpr bool ggml_cuda_kv_page_arch_supported(int device, int compiled) {
    return device < 0x100000 && compiled >= 750 && compiled <= device;
}

static constexpr bool ggml_cuda_kv_page_columns_supported(int compiled, uint32_t columns) {
    return (compiled >= 750 && columns == 4) || (compiled >= 800 && columns == 8);
}

static constexpr bool ggml_cuda_kv_page_geometry_columns_supported(int compiled, uint32_t dimension, uint32_t columns) {
    if (dimension == 256) return ggml_cuda_kv_page_columns_supported(compiled,columns);
    if (dimension != 512) return false;
    const bool portable = compiled == 750 || compiled == 800 || compiled == 860 || compiled == 890 || compiled == 1200;
    return (portable && (columns == 1 || columns == 2 || columns == 4)) || (compiled == 1200 && columns == 8);
}

static inline bool ggml_cuda_kv_page_reference(size_t page, size_t row, uint32_t & output) {
    if (page >= UINT32_MAX/256 || row >= 256) return false;
    output = uint32_t(page*256 + row);
    return true;
}

static inline bool ggml_cuda_kv_page_layout_make(
        size_t rows, size_t pages, size_t budget, ggml_cuda_kv_page_layout & output) {
    return ggml_kv_stream_page_metadata_layout_make(rows,pages,budget,output);
}

// The owner retains leases, validates backing extents, and orders producers before the kernel reads them.
static inline bool ggml_cuda_kv_page_map_validate(
        const ggml_cuda_kv_page * pages, size_t count, const uint32_t * rows, size_t tokens,
        size_t heads, size_t key_row_bytes, size_t value_row_bytes, uint64_t generation) {
    if (!tokens) return count == 0;
    if (!rows || tokens > INT32_MAX || count > UINT32_MAX/256 || (count && !pages) || !generation ||
            !heads || heads > INT32_MAX || key_row_bytes > INT32_MAX || value_row_bytes > INT32_MAX) return false;
    for (size_t i = 0; i < count; ++i) {
        const auto & page = pages[i];
        if (!page.tokens || page.tokens > 256 || page.flags != GGML_CUDA_KV_PAGE_READABLE ||
                page.generation != generation) return false;
        const ggml_cuda_kv_span span{page.k, page.v, 0, int32_t(page.tokens),
            page.k_token_stride, page.v_token_stride, page.k_head_stride, page.v_head_stride};
        if (!ggml_cuda_kv_spans_validate(&span, 1, page.tokens, int64_t(heads),
                int64_t(key_row_bytes), int64_t(value_row_bytes))) return false;
    }
    for (size_t i = 0; i < tokens; ++i) {
        const uint32_t reference = rows[i];
        if (reference == GGML_CUDA_KV_ZERO_ROW) continue;
        if ((reference >> 8) >= count || (reference & 255) >= pages[reference >> 8].tokens) return false;
    }
    return true;
}
