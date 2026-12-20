#include "kv-stream-pages-dispatch.cuh"

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
#include "kv-stream-pages.cuh"
#include "kv-stream-mma-role.cuh"

#if defined(GGML_CUDA_FATTN_ROLE_SM120) && !defined(GGML_CUDA_NO_FA)
template<ggml_type key, ggml_type value, bool dense>
__launch_bounds__(512,1)
static __global__ void ggml_cuda_fattn_mma_role_pages(
        const char * Q, const char * K, const char * V, const char * mask, const char * sinks, const int * KV_max,
        float * dst, float2 * meta, float scale, float bias, float m0, float m1, uint32_t log2, float softcap,
        int32_t ne00, uint3 ne01, int32_t ne02, int32_t ne03, int32_t nb01, int32_t nb02, int32_t nb03,
        int32_t ne10, int32_t ne11, int32_t ne12, int32_t ne13, int32_t nb11, int32_t nb12, int64_t nb13,
        int32_t nb21, int32_t nb22, int64_t nb23,
        int32_t ne31, int32_t ne32, int32_t ne33, int32_t nb31, int32_t nb32, int64_t nb33,
        const ggml_cuda_kv_page * pages, const uint32_t * map, uint32_t flags,
        ggml_cuda_fattn_mma_resume_control control) {
    ggml_cuda_pdl_sync();
    __syncthreads();
    if (threadIdx.y < 256/ggml_cuda_get_physical_warp_size()) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 48;" ::: "memory");
        using base = ggml_cuda_fattn_mma_page_kv<key,value,true,dense>;
        const ggml_cuda_fattn_mma_role_kv<base,true> reader{base{pages,map,flags,control}};
        flash_attn_ext_f16_impl<512,512,8,8,false,false,false>(
            Q,K,V,mask,sinks,KV_max,dst,meta,scale,bias,m0,m1,log2,softcap,
            ne00,ne01,ne02,ne03,nb01,nb02,nb03,ne10,ne11,ne12,ne13,nb11,nb12,nb13,nb21,nb22,nb23,
            ne31,ne32,ne33,nb31,nb32,nb33,reader);
    } else {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 208;" ::: "memory");
        using base = ggml_cuda_fattn_mma_page_kv<key,value,true,dense>;
        const ggml_cuda_fattn_mma_role_kv<base,false> reader{base{pages,map,flags,control}};
        flash_attn_ext_f16_impl<512,512,8,8,false,false,false>(
            Q,K,V,mask,sinks,KV_max,dst,meta,scale,bias,m0,m1,log2,softcap,
            ne00,ne01,ne02,ne03,nb01,nb02,nb03,ne10,ne11,ne12,ne13,nb11,nb12,nb13,nb21,nb22,nb23,
            ne31,ne32,ne33,nb31,nb32,nb33,reader);
    }
}

#endif

#if !defined(GGML_CUDA_NO_FA)
static constexpr bool portable_pages_compiled() {
#ifdef __CUDA_ARCH_LIST__
    for (int arch : {__CUDA_ARCH_LIST__})
        if (arch == 750 || arch == 800 || arch == 860 || arch == 890 || arch == 1200) return true;
#endif
    return false;
}

template<ggml_type key, ggml_type value>
static ggml_kv_mma_page_kernel_t native_page_kernel(uint32_t columns, bool dense) {
    if constexpr (portable_pages_compiled()) {
#define PAGE(C) if (columns == C) return dense ? \
        ggml_cuda_fattn_mma_pages<512,C,8,key,value,true,true> : \
        ggml_cuda_fattn_mma_pages<512,C,8,key,value,true,false>;
        PAGE(1) PAGE(2) PAGE(4)
#undef PAGE
    }
    GGML_UNUSED(columns); GGML_UNUSED(dense);
    return nullptr;
}
#endif

ggml_kv_mma_page_kernel_t ggml_cuda_kv_stream_page_d512_typed_kernel(
        ggml_type key, ggml_type value, uint32_t columns, bool dense) {
    if (columns == 8) {
#if defined(GGML_CUDA_FATTN_ROLE_SM120) && !defined(GGML_CUDA_NO_FA)
#if GGML_CUDA_FA_Q8_0_Q8_0
        if (key == GGML_TYPE_Q8_0 && value == GGML_TYPE_Q8_0)
            return dense ? ggml_cuda_fattn_mma_role_pages<GGML_TYPE_Q8_0,GGML_TYPE_Q8_0,true> : ggml_cuda_fattn_mma_role_pages<GGML_TYPE_Q8_0,GGML_TYPE_Q8_0,false>;
#endif
#if GGML_CUDA_FA_Q8_0_Q4_0
        if (key == GGML_TYPE_Q8_0 && value == GGML_TYPE_Q4_0)
            return dense ? ggml_cuda_fattn_mma_role_pages<GGML_TYPE_Q8_0,GGML_TYPE_Q4_0,true> : ggml_cuda_fattn_mma_role_pages<GGML_TYPE_Q8_0,GGML_TYPE_Q4_0,false>;
#endif
#if GGML_CUDA_FA_Q4_0_Q4_0
        if (key == GGML_TYPE_Q4_0 && value == GGML_TYPE_Q4_0)
            return dense ? ggml_cuda_fattn_mma_role_pages<GGML_TYPE_Q4_0,GGML_TYPE_Q4_0,true> : ggml_cuda_fattn_mma_role_pages<GGML_TYPE_Q4_0,GGML_TYPE_Q4_0,false>;
#endif
#endif
        return nullptr;
    }
#if !defined(GGML_CUDA_NO_FA)
#if GGML_CUDA_FA_Q8_0_Q8_0
    if (key == GGML_TYPE_Q8_0 && value == GGML_TYPE_Q8_0)
        return native_page_kernel<GGML_TYPE_Q8_0,GGML_TYPE_Q8_0>(columns,dense);
#endif
#if GGML_CUDA_FA_Q8_0_Q4_0
    if (key == GGML_TYPE_Q8_0 && value == GGML_TYPE_Q4_0)
        return native_page_kernel<GGML_TYPE_Q8_0,GGML_TYPE_Q4_0>(columns,dense);
#endif
#if GGML_CUDA_FA_Q4_0_Q4_0
    if (key == GGML_TYPE_Q4_0 && value == GGML_TYPE_Q4_0)
        return native_page_kernel<GGML_TYPE_Q4_0,GGML_TYPE_Q4_0>(columns,dense);
#endif
#endif
    GGML_UNUSED(key); GGML_UNUSED(value); GGML_UNUSED(columns); GGML_UNUSED(dense);
    return nullptr;
}

// Preserve the existing Q8V4 factory entry for native-reference fixtures.
ggml_kv_mma_page_kernel_t ggml_cuda_kv_stream_page_d512_kernel(uint32_t columns, bool dense) {
    return ggml_cuda_kv_stream_page_d512_typed_kernel(GGML_TYPE_Q8_0,GGML_TYPE_Q4_0,columns,dense);
}
#endif
