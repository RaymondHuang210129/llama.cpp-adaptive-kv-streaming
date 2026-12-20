#include "../ggml/src/ggml-cuda/kv-stream-runtime.cuh"
#include "../ggml/src/ggml-cuda/kv-stream-pages-dispatch.cuh"
#include "testing.h"
#include "../ggml/src/ggml-cuda/fattn-gemma-swa.h"

#include <cstring>
#include <utility>

int main(int argc, char ** argv) {
    if (argc > 2 || (argc == 2 && std::strcmp(argv[1], "--available") && std::strcmp(argv[1], "--unavailable"))) return 2;
    const bool specified = argc == 2;
    const bool expected = specified && !std::strcmp(argv[1], "--available");
    testing t;
    t.test("Gemma_specialized_factories_keep_their_compiled_capability_without_initializing_a_device", [&](testing & t) {
        const bool available = ggml_cuda_kv_stream_mma_role_kernel(false) != nullptr;
        bool portable=false;
#if !defined(GGML_CUDA_NO_FA) && GGML_CUDA_FA_Q8_0_Q4_0
#ifdef __CUDA_ARCH_LIST__
        for(int arch:{__CUDA_ARCH_LIST__})
            portable=portable || arch==750 || arch==800 || arch==860 || arch==890 || arch==1200;
#endif
#endif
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
            for (uint32_t columns : {1u, 2u, 4u})
                t.assert_true((ggml_cuda_kv_stream_page_d512_kernel(columns, dense) != nullptr) == portable);
            t.assert_true((ggml_cuda_kv_stream_page_d512_kernel(8,dense)!=nullptr)==available);
            for (uint32_t columns : {0u, 3u, 16u, UINT32_MAX})
                t.assert_true(ggml_cuda_kv_stream_page_d512_kernel(columns, dense) == nullptr);
        }
    });
    t.test("portable_D512_small_page_geometry_and_formats_do_not_depend_on_role_kernels", [&](testing & t) {
        bool portable=false;
#ifdef __CUDA_ARCH_LIST__
        for(int arch:{__CUDA_ARCH_LIST__})
            portable=portable || arch==750 || arch==800 || arch==860 || arch==890 || arch==1200;
#endif
        const bool role=ggml_cuda_kv_stream_mma_role_kernel(false)!=nullptr;
        const std::pair<ggml_type,ggml_type> formats[]={{GGML_TYPE_Q8_0,GGML_TYPE_Q8_0},
            {GGML_TYPE_Q8_0,GGML_TYPE_Q4_0},{GGML_TYPE_Q4_0,GGML_TYPE_Q4_0}};
        for(int compiled:{750,800,860,890,1200}) for(uint32_t columns:{1u,2u,4u}) {
            t.assert_true("requested portable small geometry is admitted",ggml_cuda_kv_page_geometry_columns_supported(compiled,512,columns));
            for(bool dense:{false,true}) for(auto pair:formats) {
                bool enabled=false;
#if !defined(GGML_CUDA_NO_FA)
#if GGML_CUDA_FA_Q8_0_Q8_0
                enabled=enabled || (pair.first==GGML_TYPE_Q8_0 && pair.second==GGML_TYPE_Q8_0);
#endif
#if GGML_CUDA_FA_Q8_0_Q4_0
                enabled=enabled || (pair.first==GGML_TYPE_Q8_0 && pair.second==GGML_TYPE_Q4_0);
#endif
#if GGML_CUDA_FA_Q4_0_Q4_0
                enabled=enabled || (pair.first==GGML_TYPE_Q4_0 && pair.second==GGML_TYPE_Q4_0);
#endif
#endif
                const auto selected=ggml_cuda_kv_stream_page_select(pair.first,pair.second,512,columns,8,8,dense,compiled,compiled);
                t.assert_true("every enabled format has a small-page factory",(selected.kernel!=nullptr)==(portable && enabled));
                t.assert_true("portable small kernels retain stock physical geometry",selected.physical_threads==0);
            }
        }
        for(int compiled:{600,610,700,720,760,900,1000}) for(uint32_t columns:{1u,2u,4u}) {
            t.assert_true("unqualified compiled target retains fallback",!ggml_cuda_kv_page_geometry_columns_supported(compiled,512,columns));
            const auto selected=ggml_cuda_kv_stream_page_select(GGML_TYPE_Q8_0,GGML_TYPE_Q4_0,512,columns,8,8,false,compiled,compiled);
            t.assert_true(selected.kernel==nullptr);
        }
        for(int compiled:{750,800,860,890,1200}) for(uint32_t columns:{0u,3u,8u,16u,UINT32_MAX}) {
            const auto selected=ggml_cuda_kv_stream_page_select(GGML_TYPE_Q8_0,GGML_TYPE_Q4_0,512,columns,8,8,false,compiled,compiled);
            const bool old_role=role && compiled==1200 && columns==8;
            t.assert_true("C8 remains restricted to the qualified role path",(selected.kernel!=nullptr)==old_role);
            t.assert_true(selected.physical_threads==(old_role?512u:0u));
        }
        const std::pair<ggml_type,ggml_type> unsupported[]={{GGML_TYPE_Q4_0,GGML_TYPE_Q8_0},
            {GGML_TYPE_F16,GGML_TYPE_F16},{GGML_TYPE_Q5_0,GGML_TYPE_Q4_0}};
        for(auto pair:unsupported) {
            for(uint32_t columns:{1u,2u,4u,8u})
                t.assert_true("unsupported storage pair does not borrow another format's readiness",
                    ggml_cuda_kv_stream_page_select(pair.first,pair.second,512,columns,8,8,false,1200,1200).kernel==nullptr);
        }
        for(uint32_t gqa:{1u,2u,6u,16u})
            t.assert_true(ggml_cuda_kv_stream_page_select(GGML_TYPE_Q8_0,GGML_TYPE_Q4_0,512,4,8,gqa,false,1200,1200).kernel==nullptr);
        for(uint32_t groups:{1u,2u,4u,16u})
            t.assert_true(ggml_cuda_kv_stream_page_select(GGML_TYPE_Q8_0,GGML_TYPE_Q4_0,512,4,groups,8,false,1200,1200).kernel==nullptr);
        t.assert_true(ggml_cuda_kv_stream_page_select(GGML_TYPE_Q8_0,GGML_TYPE_Q4_0,512,4,8,8,false,750,800).kernel==nullptr);
    });
    t.test("qualified_Blackwell_C8_span_and_page_formats_share_physical_geometry", [&](testing & t) {
        bool qualified=false;
#if defined(KV_STREAM_GEMMA_ROLE_TEST) && KV_STREAM_GEMMA_ROLE_TEST && !defined(GGML_CUDA_NO_FA)
        qualified=true;
#endif
        const std::pair<ggml_type,ggml_type> formats[]={{GGML_TYPE_Q8_0,GGML_TYPE_Q8_0},
            {GGML_TYPE_Q8_0,GGML_TYPE_Q4_0},{GGML_TYPE_Q4_0,GGML_TYPE_Q4_0}};
        for (auto pair:formats) for (bool dense:{false,true}) {
            bool enabled=false;
#if !defined(GGML_CUDA_NO_FA)
#if GGML_CUDA_FA_Q8_0_Q8_0
            enabled=enabled || (pair.first==GGML_TYPE_Q8_0 && pair.second==GGML_TYPE_Q8_0);
#endif
#if GGML_CUDA_FA_Q8_0_Q4_0
            enabled=enabled || (pair.first==GGML_TYPE_Q8_0 && pair.second==GGML_TYPE_Q4_0);
#endif
#if GGML_CUDA_FA_Q4_0_Q4_0
            enabled=enabled || (pair.first==GGML_TYPE_Q4_0 && pair.second==GGML_TYPE_Q4_0);
#endif
#endif
            const bool expected=qualified && enabled;
            const auto ordinary=ggml_cuda_kv_stream_mma_runtime_kernel(pair.first,pair.second,8,8,true,dense);
            const auto span=ggml_cuda_kv_stream_mma_runtime_select(pair.first,pair.second,8,8,8,true,dense,1200,1200);
            const auto page=ggml_cuda_kv_stream_page_select(pair.first,pair.second,512,8,8,8,dense,1200,1200);
            t.assert_true("each enabled C8 span format selects the 512-thread role kernel",
                span.physical_threads==(expected?512u:0u) && (expected ? span.kernel && span.kernel!=ordinary : span.kernel==ordinary));
            t.assert_true("each enabled C8 page format has the matching physical geometry",
                (page.kernel!=nullptr)==expected && page.physical_threads==(expected?512u:0u));
            if (pair.first==GGML_TYPE_Q8_0 && pair.second==GGML_TYPE_Q4_0)
                t.assert_true("the original Q8V4 role entry is preserved",
                    !expected || span.kernel==ggml_cuda_kv_stream_mma_role_kernel(dense));
            const std::pair<int,int> targets[]={{750,750},{800,800},{860,860},{890,890},{900,900},{1200,890},{890,1200}};
            for (auto target:targets) {
                const auto fallback=ggml_cuda_kv_stream_mma_runtime_select(pair.first,pair.second,8,8,8,true,dense,target.first,target.second);
                const auto unavailable=ggml_cuda_kv_stream_page_select(pair.first,pair.second,512,8,8,8,dense,target.first,target.second);
                t.assert_true("other targets retain their ordinary span execution",fallback.kernel==ordinary && !fallback.physical_threads);
                t.assert_true("other targets do not expose the Blackwell C8 page kernel",!unavailable.kernel && !unavailable.physical_threads);
            }
            for (bool resume:{false,true}) for (uint32_t groups:{2u,8u}) for (uint32_t gqa:{2u,8u}) {
                if (resume && groups==8 && gqa==8) continue;
                const auto fallback=ggml_cuda_kv_stream_mma_runtime_select(pair.first,pair.second,8,groups,gqa,resume,dense,1200,1200);
                t.assert_true("role dispatch does not widen the native resume/group contract",
                    !fallback.physical_threads && fallback.kernel==ggml_cuda_kv_stream_mma_runtime_kernel(pair.first,pair.second,8,groups,resume,dense));
            }
            for (uint32_t columns:{1u,2u,4u}) {
                const auto small=ggml_cuda_kv_stream_mma_runtime_select(pair.first,pair.second,columns,8,8,true,dense,1200,1200);
                t.assert_true("the C8 extension does not widen small-span geometry",!small.physical_threads);
                if (pair.first!=GGML_TYPE_Q8_0 || pair.second!=GGML_TYPE_Q4_0)
                    t.assert_true("other small-span formats keep their original implementation",
                        small.kernel==ggml_cuda_kv_stream_mma_runtime_kernel(pair.first,pair.second,columns,8,true,dense));
            }
        }
    });
    return t.summary();
}
