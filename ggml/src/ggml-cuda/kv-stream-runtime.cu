#include "kv-stream-runtime.cuh"

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
// Reuse native compiled-pair admission even though the arithmetic reader supports more formats.
ggml_kv_mma_runtime_kernel_t ggml_cuda_kv_stream_mma_runtime_kernel(
        ggml_type key, ggml_type value, uint32_t columns, uint32_t groups, bool resume, bool dense) {
    if (!ggml_cuda_kv_stream_kernel(key,value)) return nullptr;
    const bool encoded=key != GGML_TYPE_F16 || value != GGML_TYPE_F16;
#define RUNTIME_SELECT(C,G) if (columns == C && groups == G) return ggml_cuda_kv_stream_mma_runtime_kernel_##C##_##G(encoded,resume,dense);
    RUNTIME_SELECT(1,8)
    RUNTIME_SELECT(2,8)
    RUNTIME_SELECT(4,8)
    RUNTIME_SELECT(8,8)
    RUNTIME_SELECT(4,2)
    RUNTIME_SELECT(8,2)
#undef RUNTIME_SELECT
    return nullptr;
}

ggml_cuda_kv_mma_runtime_selection ggml_cuda_kv_stream_mma_runtime_select(
        ggml_type key, ggml_type value, uint32_t columns, uint32_t groups, uint32_t gqa,
        bool resume, bool dense, int cc, int compiled_arch) {
    ggml_cuda_kv_mma_runtime_selection result;
    result.kernel = ggml_cuda_kv_stream_mma_runtime_kernel(key, value, columns, groups, resume, dense);
    if (!result.kernel || cc != GGML_CUDA_CC_BLACKWELL || compiled_arch != GGML_CUDA_CC_BLACKWELL ||
            !resume || gqa != 8 || groups != 8) return result;
    ggml_kv_mma_runtime_kernel_t selected = nullptr;
    if (key == GGML_TYPE_Q8_0 && value == GGML_TYPE_Q4_0) {
        if (columns == 1) selected = ggml_cuda_kv_stream_mma_typed_kernel_1_8(dense);
        if (columns == 4) selected = ggml_cuda_kv_stream_mma_typed_kernel_4_8(dense);
    }
    if (columns == 8) selected = ggml_cuda_kv_stream_mma_role_kernel(key,value,dense);
    if (selected) {
        result.kernel = selected;
        result.physical_threads = columns == 8 ? 512 : 0;
    }
    return result;
}
#endif
