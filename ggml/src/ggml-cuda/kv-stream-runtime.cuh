#pragma once

#include "kv-stream-dispatch.cuh"

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
using ggml_kv_mma_runtime_kernel_t = void (*)(
        const char *, const char *, const char *, const char *, const char *, const int *, float *, float2 *,
        float, float, float, float, uint32_t, float,
        int32_t, uint3, int32_t, int32_t, int32_t, int32_t, int32_t,
        int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int64_t,
        int32_t, int32_t, int64_t, int32_t, int32_t, int32_t, int32_t, int32_t, int64_t,
        const ggml_cuda_kv_span *, int, int, uint32_t, ggml_cuda_fattn_mma_resume_control, ggml_type, ggml_type);

#define RUNTIME_DECLARE(C,G) ggml_kv_mma_runtime_kernel_t ggml_cuda_kv_stream_mma_runtime_kernel_##C##_##G(bool,bool,bool);
RUNTIME_DECLARE(1,8)
RUNTIME_DECLARE(2,8)
RUNTIME_DECLARE(4,8)
RUNTIME_DECLARE(8,8)
RUNTIME_DECLARE(4,2)
RUNTIME_DECLARE(8,2)
#undef RUNTIME_DECLARE

ggml_kv_mma_runtime_kernel_t ggml_cuda_kv_stream_mma_runtime_kernel(
        ggml_type key, ggml_type value, uint32_t columns, uint32_t groups, bool resume, bool dense);

ggml_kv_mma_runtime_kernel_t ggml_cuda_kv_stream_mma_typed_kernel_1_8(bool dense);
ggml_kv_mma_runtime_kernel_t ggml_cuda_kv_stream_mma_typed_kernel_4_8(bool dense);
ggml_kv_mma_runtime_kernel_t ggml_cuda_kv_stream_mma_role_kernel(bool dense);
ggml_kv_mma_runtime_kernel_t ggml_cuda_kv_stream_mma_role_kernel(ggml_type key, ggml_type value, bool dense);

struct ggml_cuda_kv_mma_runtime_selection {
    ggml_kv_mma_runtime_kernel_t kernel = nullptr;
    uint32_t physical_threads = 0;
};

ggml_cuda_kv_mma_runtime_selection ggml_cuda_kv_stream_mma_runtime_select(
        ggml_type key, ggml_type value, uint32_t columns, uint32_t groups, uint32_t gqa,
        bool resume, bool dense, int cc, int compiled_arch);
#endif
