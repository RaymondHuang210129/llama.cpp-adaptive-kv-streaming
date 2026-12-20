#include "kv-stream-runtime.cuh"

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
#include "kv-stream-mma-runtime.cuh"
#include "kv-stream-mma-role.cuh"

#if defined(GGML_CUDA_FATTN_ROLE_SM120) && !defined(GGML_CUDA_NO_FA)
template<ggml_type type_key, ggml_type type_value, bool dense>
__launch_bounds__(512,1)
static __global__ void ggml_cuda_fattn_mma_role_span(
        const char * Q, const char * K, const char * V, const char * mask, const char * sinks, const int * KV_max,
        float * dst, float2 * meta, float scale, float bias, float m0, float m1, uint32_t log2, float softcap,
        int32_t ne00, uint3 ne01, int32_t ne02, int32_t ne03, int32_t nb01, int32_t nb02, int32_t nb03,
        int32_t ne10, int32_t ne11, int32_t ne12, int32_t ne13, int32_t nb11, int32_t nb12, int64_t nb13,
        int32_t nb21, int32_t nb22, int64_t nb23,
        int32_t ne31, int32_t ne32, int32_t ne33, int32_t nb31, int32_t nb32, int64_t nb33,
        const ggml_cuda_kv_span * spans, int count, int offset, uint32_t flags,
        ggml_cuda_fattn_mma_resume_control control, ggml_type key, ggml_type value) {
    if (key != type_key || value != type_value) { asm("trap;"); return; }
    ggml_cuda_pdl_sync();
    extern __shared__ unsigned char storage[];
    auto * cached = reinterpret_cast<ggml_cuda_kv_span *>(storage + offset);
    const unsigned thread = threadIdx.y*blockDim.x + threadIdx.x;
    if (thread < unsigned(count)) {
        cached[thread] = spans[thread];
    }
    __syncthreads();
    if (threadIdx.y < 256/ggml_cuda_get_physical_warp_size()) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 48;" ::: "memory");
        using base = ggml_cuda_fattn_mma_runtime_span_kv<true,true,dense,type_key,type_value>;
        const ggml_cuda_fattn_mma_role_kv<base,true> reader{{cached,count,0,flags,control,0,key,value}};
        flash_attn_ext_f16_impl<512,512,8,8,false,false,false>(
            Q,K,V,mask,sinks,KV_max,dst,meta,scale,bias,m0,m1,log2,softcap,
            ne00,ne01,ne02,ne03,nb01,nb02,nb03,ne10,ne11,ne12,ne13,nb11,nb12,nb13,nb21,nb22,nb23,
            ne31,ne32,ne33,nb31,nb32,nb33,reader);
    } else {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 208;" ::: "memory");
        using base = ggml_cuda_fattn_mma_runtime_span_kv<true,true,dense,type_key,type_value>;
        const ggml_cuda_fattn_mma_role_kv<base,false> reader{{cached,count,0,flags,control,0,key,value}};
        flash_attn_ext_f16_impl<512,512,8,8,false,false,false>(
            Q,K,V,mask,sinks,KV_max,dst,meta,scale,bias,m0,m1,log2,softcap,
            ne00,ne01,ne02,ne03,nb01,nb02,nb03,ne10,ne11,ne12,ne13,nb11,nb12,nb13,nb21,nb22,nb23,
            ne31,ne32,ne33,nb31,nb32,nb33,reader);
    }
}

#endif

ggml_kv_mma_runtime_kernel_t ggml_cuda_kv_stream_mma_role_kernel(bool dense) {
    return ggml_cuda_kv_stream_mma_role_kernel(GGML_TYPE_Q8_0,GGML_TYPE_Q4_0,dense);
}

ggml_kv_mma_runtime_kernel_t ggml_cuda_kv_stream_mma_role_kernel(ggml_type key, ggml_type value, bool dense) {
#if defined(GGML_CUDA_FATTN_ROLE_SM120) && !defined(GGML_CUDA_NO_FA)
#if GGML_CUDA_FA_Q8_0_Q8_0
    if (key==GGML_TYPE_Q8_0 && value==GGML_TYPE_Q8_0) return dense ?
        ggml_cuda_fattn_mma_role_span<GGML_TYPE_Q8_0,GGML_TYPE_Q8_0,true> : ggml_cuda_fattn_mma_role_span<GGML_TYPE_Q8_0,GGML_TYPE_Q8_0,false>;
#endif
#if GGML_CUDA_FA_Q8_0_Q4_0
    if (key==GGML_TYPE_Q8_0 && value==GGML_TYPE_Q4_0) return dense ?
        ggml_cuda_fattn_mma_role_span<GGML_TYPE_Q8_0,GGML_TYPE_Q4_0,true> : ggml_cuda_fattn_mma_role_span<GGML_TYPE_Q8_0,GGML_TYPE_Q4_0,false>;
#endif
#if GGML_CUDA_FA_Q4_0_Q4_0
    if (key==GGML_TYPE_Q4_0 && value==GGML_TYPE_Q4_0) return dense ?
        ggml_cuda_fattn_mma_role_span<GGML_TYPE_Q4_0,GGML_TYPE_Q4_0,true> : ggml_cuda_fattn_mma_role_span<GGML_TYPE_Q4_0,GGML_TYPE_Q4_0,false>;
#endif
#endif
    GGML_UNUSED(key); GGML_UNUSED(value); GGML_UNUSED(dense);
    return nullptr;
}

#endif
