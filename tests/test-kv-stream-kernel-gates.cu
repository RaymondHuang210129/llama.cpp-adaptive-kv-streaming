#include "../ggml/src/ggml-cuda/kv-stream-runtime.cuh"
#include "../ggml/src/ggml-cuda/kv-stream-pages-dispatch.cuh"
#include "testing.h"
#include "../ggml/src/ggml-cuda/fattn-gemma-swa.h"

#include <cstring>

int main(int argc, char ** argv) {
    if (argc > 2 || (argc == 2 && std::strcmp(argv[1], "--available") && std::strcmp(argv[1], "--unavailable"))) return 2;
    const bool specified = argc == 2;
    const bool expected = specified && !std::strcmp(argv[1], "--available");
    testing t;
    t.test("Gemma_factories_share_the_compiled_capability_without_initializing_a_device", [&](testing & t) {
        const bool available = ggml_cuda_kv_stream_mma_role_kernel(false) != nullptr;
        if (specified) t.assert_true("factories match the requested build configuration", available == expected);
#if defined(GGML_CUDA_NO_FA) || !GGML_CUDA_FA_Q8_0_Q4_0
        t.assert_true("disabled attention or storage pairs leave no Gemma fast-path factories", !available);
#endif
        for (bool contiguous : {false,true}) {
            for (uint32_t columns : {4u,8u,16u})
                t.assert_true((ggml_cuda_fattn_gemma_swa_kernel(columns,contiguous)!=nullptr)==available);
            for (uint32_t columns : {0u,1u,2u,3u,32u,UINT32_MAX})
                t.assert_true(ggml_cuda_fattn_gemma_swa_kernel(columns,contiguous)==nullptr);
        }
        for (bool dense : {false, true}) {
            t.assert_true((ggml_cuda_kv_stream_mma_role_kernel(dense) != nullptr) == available);
            t.assert_true((ggml_cuda_kv_stream_mma_typed_kernel_1_8(dense) != nullptr) == available);
            t.assert_true((ggml_cuda_kv_stream_mma_typed_kernel_4_8(dense) != nullptr) == available);
            for (uint32_t columns : {1u, 2u, 4u, 8u})
                t.assert_true((ggml_cuda_kv_stream_page_d512_kernel(columns, dense) != nullptr) == available);
            for (uint32_t columns : {0u, 3u, 16u, UINT32_MAX})
                t.assert_true(ggml_cuda_kv_stream_page_d512_kernel(columns, dense) == nullptr);
        }
    });
    return t.summary();
}
