#pragma once

#include <cstdint>
#include <cstddef>

static constexpr uint32_t GGML_KV_STREAM_ZERO_ROW = UINT32_MAX;
static constexpr uint32_t GGML_KV_STREAM_PAGE_VALID = 1;

struct alignas(16) ggml_kv_stream_device_page {
    const char * k = nullptr;
    const char * v = nullptr;
    int64_t k_token_stride = 0;
    int64_t v_token_stride = 0;
    int64_t k_head_stride = 0;
    int64_t v_head_stride = 0;
    uint32_t tokens = 0;
    uint32_t flags = 0;
    uint64_t generation = 0;
};
static_assert(sizeof(ggml_kv_stream_device_page) == 64, "page descriptor size changed");

struct ggml_kv_stream_page_metadata_layout {
    size_t rows_offset = 0, pages_offset = 0, bytes = 0;
};

static inline bool ggml_kv_stream_page_metadata_layout_make(
        size_t rows, size_t pages, size_t budget, ggml_kv_stream_page_metadata_layout & output) {
    if (rows > INT32_MAX || pages > UINT32_MAX/256 || (!rows && pages) || rows > (SIZE_MAX-127)/4) return false;
    ggml_kv_stream_page_metadata_layout next;
    next.pages_offset=(rows*4+127)/128*128;
    if (pages > (SIZE_MAX-next.pages_offset)/sizeof(ggml_kv_stream_device_page)) return false;
    const size_t end=next.pages_offset+pages*sizeof(ggml_kv_stream_device_page);
    if (end > SIZE_MAX-127) return false;
    next.bytes=(end+127)/128*128;
    if (next.bytes > budget) return false;
    output=next;
    return true;
}
