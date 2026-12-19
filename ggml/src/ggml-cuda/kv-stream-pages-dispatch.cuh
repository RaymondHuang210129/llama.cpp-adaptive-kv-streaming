#pragma once

#include "fattn-common.cuh"
#include "fattn-mma-resume.h"
#include "kv-stream-pages.h"

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
using ggml_kv_mma_page_kernel_t = void (*)(
    const char *, const char *, const char *, const char *, const char *, const int *, float *, float2 *,
    float, float, float, float, uint32_t, float,
    int32_t, uint3, int32_t, int32_t, int32_t, int32_t, int32_t,
    int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int64_t,
    int32_t, int32_t, int64_t, int32_t, int32_t, int32_t, int32_t, int32_t, int64_t,
    const ggml_cuda_kv_page *, const uint32_t *, uint32_t, ggml_cuda_fattn_mma_resume_control);

ggml_kv_mma_page_kernel_t ggml_cuda_kv_stream_page_kernel(ggml_type key, ggml_type value, uint32_t columns, bool dense_strided);

ggml_kv_mma_page_kernel_t ggml_cuda_kv_stream_page_d512_kernel(uint32_t columns, bool dense);

ggml_kv_mma_page_kernel_t ggml_cuda_kv_stream_page_d512_typed_kernel(
        ggml_type key, ggml_type value, uint32_t columns, bool dense);

struct ggml_cuda_kv_page_kernel_selection {
    ggml_kv_mma_page_kernel_t kernel = nullptr;
    uint32_t physical_threads = 0;
};

ggml_cuda_kv_page_kernel_selection ggml_cuda_kv_stream_page_select(
        ggml_type key, ggml_type value, uint32_t dimension, uint32_t columns, uint32_t groups,
        uint32_t gqa, bool dense, int cc, int compiled);
#endif
