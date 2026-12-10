#include "fattn-gemma-swa.h"
#include "fattn-mma-f16.cuh"
#include "kv-stream-attention-dispatch.h"

#include <mutex>

#if defined(GGML_CUDA_FATTN_GEMMA_SWA_SM120) && !defined(GGML_CUDA_NO_FA) && GGML_CUDA_FA_Q8_0_Q4_0 && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
#define GGML_CUDA_GEMMA_SWA_AVAILABLE 1
#else
#define GGML_CUDA_GEMMA_SWA_AVAILABLE 0
#endif

#if GGML_CUDA_GEMMA_SWA_AVAILABLE
namespace {
template<int warps, int rows, bool asynchronous>
static __device__ __forceinline__ void ggml_cuda_fattn_swa_prefetch(
        const char * raw, int64_t token_stride, int64_t head_stride, int head, int first,
        char * staging, int bytes, int live) {
    constexpr int warp = ggml_cuda_get_physical_warp_size();
    const int chunks = bytes/16;
    const int4 zero = {};
#ifdef CP_ASYNC_AVAILABLE
    constexpr bool use_async = asynchronous;
#else
    constexpr bool use_async = false;
#endif
    unsigned int shared = 0;
    if constexpr (use_async) shared = ggml_cuda_cvta_generic_to_shared(staging);
    auto load = [&] __device__ (const int n) {
        const int step = warp >> n;
        const int begin = step == warp ? 0 : chunks-chunks%(2*step), end = chunks-chunks%step;
        const int stride_i = warp/step;
        if (begin == end) return;
#pragma unroll
        for (int i0 = 0; i0 < rows; i0 += warps*stride_i) {
            const int row = i0 + threadIdx.y*stride_i + (step == warp ? 0 : threadIdx.x/step);
            if (i0 + warps*stride_i > rows && row >= rows) break;
            const auto * source = row < live ? raw+int64_t(first+row)*token_stride+int64_t(head)*head_stride : nullptr;
#pragma unroll
            for (int k0 = begin; k0 < end; k0 += step) {
                const int k = k0 + (step == warp ? threadIdx.x : threadIdx.x%step);
                if constexpr (use_async) {
                    if (source) cp_async_cg_16<64>(shared + row*bytes + k*16, source+k*16);
                    else ggml_cuda_memcpy_1<16>(staging + row*bytes + k*16, &zero);
                } else ggml_cuda_memcpy_1<16>(staging + row*bytes + k*16,
                    source ? source+k*16 : reinterpret_cast<const char *>(&zero));
            }
        }
    };
    ggml_cuda_unroll<6>{}(load);
}

template<ggml_type type, int stride, int warps, int rows, bool group_strided = false>
static __device__ __forceinline__ void ggml_cuda_fattn_swa_decode(
        const char * raw, int64_t token_stride, int64_t head_stride, int head, int first, int feature,
        half2 * tile, int width, int live, bool contiguous) {
    constexpr int warp = ggml_cuda_get_physical_warp_size();
    const int chunks = width/4;
    auto load = [&] __device__ (const int n) {
        const int step = warp >> n;
        const int begin = step == warp ? 0 : chunks-chunks%(2*step), end = chunks-chunks%step;
        const int stride_i = warp/step;
        if (begin == end) return;
#pragma unroll
        for (int i0 = 0; i0 < rows; i0 += warps*stride_i) {
            const int row = i0 + threadIdx.y*stride_i + (step == warp ? 0 : threadIdx.x/step);
            if (i0 + warps*stride_i > rows && row >= rows) break;
            const auto * source = row < live ? raw+int64_t(first+row)*token_stride+int64_t(head)*head_stride : nullptr;
#pragma unroll
            for (int k0 = begin; k0 < end; k0 += step) {
                const int k = k0 + (step == warp ? threadIdx.x : threadIdx.x%step);
                half2 decoded[4];
                if constexpr (group_strided) {
                    ggml_cuda_fattn_decode_strided_chunk8<type>(source, 2*feature+8*k, decoded);
                } else {
#pragma unroll
                    for (int pair = 0; pair < 4; ++pair)
                        decoded[pair] = ggml_cuda_fattn_decode_pair<type>(source, 2*feature+8*k+2*pair, contiguous);
                }
                ggml_cuda_memcpy_1<16>(swizzle<stride>(tile, row*stride+k*4, row), decoded);
            }
        }
    };
    ggml_cuda_unroll<6>{}(load);
}


// Use the original bounded device allocation directly. Contiguous and strided
// ingress retain their native FP16 rounding expressions; no span/page metadata
// or full-history conversion buffer is needed for this ordinary operator.
template<bool contiguous>
struct ggml_cuda_fattn_swa_kv {
    static constexpr bool spanned=true, encoded=true, staged=true, resumable=false, feature_pipelined=false;
    static constexpr ggml_type key_type=GGML_TYPE_Q8_0, v_type=GGML_TYPE_Q4_0;
    const char * k;
    const char * v;
    int64_t kt, vt, kh, vh;
    int head;

    __device__ const int32_t * mask_bounds() const {return nullptr;}
    __device__ uint32_t block_index() const {return blockIdx.x;}
    __device__ uint32_t block_count() const {return gridDim.x;}
    __device__ ggml_cuda_fattn_swa_kv with_head(int next) const {auto result=*this; result.head=next; return result;}
    __device__ ggml_cuda_fattn_swa_kv with_slice(int) const {return *this;}
    __device__ const half2 * offset(const half2 *,int) const {return nullptr;}

    template<int stride,int warps,int rows,bool asynchronous,bool bounds,bool sparse>
    __device__ __forceinline__ void load(bool value,const half2 *,half2 * tile,int width,int,
            int first,int live,const int32_t *,int feature) const {
        static_assert(encoded && !sparse,"native GQA2 encoded loads");
        if constexpr (asynchronous) {
            const int bytes=value ? ggml_cuda_fattn_encoded_traits<v_type>::row_bytes(width) :
                ggml_cuda_fattn_encoded_traits<key_type>::row_bytes(width);
            ggml_cuda_fattn_swa_prefetch<warps,rows,true>(value ? v : k,value ? vt : kt,value ? vh : kh,
                head,first,reinterpret_cast<char *>(tile),bytes,live);
        } else if (value) {
            ggml_cuda_fattn_swa_decode<v_type,stride,warps,rows,!contiguous>(
                v,vt,vh,head,first,feature,tile,width,live,contiguous);
        } else {
            ggml_cuda_fattn_swa_decode<key_type,stride,warps,rows,!contiguous>(
                k,kt,kh,head,first,feature,tile,width,live,contiguous);
        }
    }
    template<int stride,int warps,int rows>
    __device__ __forceinline__ void finish_key(const char * raw,half2 * tile,int width) const {
        ggml_cuda_fattn_finish_encoded_tile<key_type,stride,warps,rows,!contiguous>(raw,tile,width,0,width,contiguous);
    }
    template<int stride,int warps,int rows>
    __device__ __forceinline__ void finish_value(const char * raw,half2 * tile,int width) const {
        ggml_cuda_fattn_finish_encoded_tile<v_type,stride,warps,rows,!contiguous>(raw,tile,width,0,width,contiguous);
    }
};

template<int C,bool contiguous>
__launch_bounds__(ggml_cuda_fattn_mma_get_nthreads(256,256,C*2),ggml_cuda_fattn_mma_get_occupancy(256,256,C*2))
static __global__ void ggml_cuda_fattn_swa_encoded(
        const char * q, const char * k, const char * v, const char * mask, const char * sinks, const int * maximum,
        float * destination, float2 * metadata, float scale, float bias, float m0, float m1, uint32_t log2, float softcap,
        int32_t ne00, uint3 ne01, int32_t ne02, int32_t ne03, int32_t nb01, int32_t nb02, int32_t nb03,
        int32_t ne10, int32_t ne11, int32_t ne12, int32_t ne13, int32_t nb11, int32_t nb12, int64_t nb13,
        int32_t nb21, int32_t nb22, int64_t nb23,
        int32_t ne31, int32_t ne32, int32_t ne33, int32_t nb31, int32_t nb32, int64_t nb33) {
 ggml_cuda_pdl_sync();

 flash_attn_ext_f16_impl<256,256,C,2,false,false,false>(
 q,k,v,mask,sinks,maximum,destination,metadata,scale,bias,m0,m1,log2,softcap,
 ne00,ne01,ne02,ne03,nb01,nb02,nb03,ne10,ne11,ne12,ne13,nb11,nb12,nb13,nb21,nb22,nb23,
 ne31,ne32,ne33,nb31,nb32,nb33,
 ggml_cuda_fattn_swa_kv<contiguous>{k,v,nb11,nb21,nb12,nb22,0});
}
struct swa_launch_settings {
    size_t shared;
    int warps, batch;
    bool asynchronous;
};

template<int C>
swa_launch_settings swa_settings(int device) {
    constexpr int dimension=256, columns=C*2;
    const int cc=ggml_cuda_info().devices[device].cc;
    const int threads=ggml_cuda_fattn_mma_get_nthreads(dimension,dimension,columns,cc), warps=threads/32;
    const int batch=ggml_cuda_fattn_mma_get_nbatch_fa(dimension,dimension,columns,cc);
    const int k2=ggml_cuda_fattn_mma_get_nbatch_K2(dimension,dimension,columns,cc);
    const int v2=ggml_cuda_fattn_mma_get_nbatch_V2(dimension,dimension,columns,cc);
    const int combine=ggml_cuda_fattn_mma_get_nbatch_combine(dimension,dimension,columns,cc);
    const int stages=ggml_cuda_fattn_mma_get_nstages(dimension,dimension,C,2,cc);
    const bool qreg=ggml_cuda_fattn_mma_get_Q_in_reg(dimension,dimension,columns,cc);
    const bool swizzled=ggml_cuda_fattn_mma_get_swizzled(dimension,dimension,columns,cc);
    const int sk=swizzled ? k2 : k2+4, sv=swizzled ? v2 : v2+4;
    const size_t kv_bytes=batch*(stages<=1 ? std::max(sk,sv) : sk+sv)*sizeof(half2);
    const size_t q_bytes=columns*(dimension/2+4)*sizeof(half2), mask_bytes=C*(batch/2+4)*sizeof(half2);
    const size_t combine_bytes=warps*std::min(columns,get_cols_per_warp(cc))*(combine+4)*sizeof(half2);
    const size_t shared=std::max(combine_bytes,qreg ? std::max(q_bytes,kv_bytes+mask_bytes) : q_bytes+kv_bytes+mask_bytes);
    return {shared,warps,batch,stages==2};
}

// Load every qualified query tile and conversion policy before publishing the
// family as prepared. A later slot count/layout must not allocate code at the
// fitted arena ceiling or initialize operators inside a captured graph.
template<int C>
void prepare_swa_case(int device) {
    const auto settings=swa_settings<C>(device);
    for (bool contiguous : {false,true}) {
        const auto kernel=contiguous ? ggml_cuda_fattn_swa_encoded<C,true> : ggml_cuda_fattn_swa_encoded<C,false>;
        cudaFuncAttributes attributes;
        CUDA_CHECK(cudaFuncGetAttributes(&attributes,kernel));
        CUDA_CHECK(cudaFuncSetAttribute(kernel,cudaFuncAttributeMaxDynamicSharedMemorySize,int(settings.shared)));
    }
}

static void prepare_swa_family(int device) {
    static std::once_flag prepared[GGML_CUDA_MAX_DEVICES];
    std::call_once(prepared[device],[&] {
        prepare_swa_case<4>(device);
        prepare_swa_case<8>(device);
        prepare_swa_case<16>(device);
    });
}

template<int C>
void launch_swa(ggml_backend_cuda_context & ctx,ggml_tensor * dst) {
    const auto * k=dst->src[1]; const auto * v=dst->src[2];
    const bool contiguous=ggml_is_contiguously_allocated(k);
    GGML_ASSERT(contiguous==ggml_is_contiguously_allocated(v));
    const auto kernel=contiguous ? ggml_cuda_fattn_swa_encoded<C,true> : ggml_cuda_fattn_swa_encoded<C,false>;
    const auto settings=swa_settings<C>(ctx.device);
    prepare_swa_family(ctx.device);
    launch_fattn<256,C,2>(ctx,dst,kernel,settings.warps,settings.shared,settings.batch,
        false,false,true,false,32,settings.asynchronous);
}

} // namespace
#endif

const void * ggml_cuda_fattn_gemma_swa_kernel(uint32_t columns, bool contiguous) {
#if GGML_CUDA_GEMMA_SWA_AVAILABLE
#define SWA_CASE(C) case C: return contiguous ? reinterpret_cast<const void *>(ggml_cuda_fattn_swa_encoded<C,true>) : reinterpret_cast<const void *>(ggml_cuda_fattn_swa_encoded<C,false>);
    switch (columns) { SWA_CASE(4) SWA_CASE(8) SWA_CASE(16) default: return nullptr; }
#undef SWA_CASE
#else
    GGML_UNUSED(columns); GGML_UNUSED(contiguous);
    return nullptr;
#endif
}

uint32_t ggml_cuda_fattn_gemma_swa_columns(int device, const ggml_tensor * op) {
#if GGML_CUDA_GEMMA_SWA_AVAILABLE
    if (!ggml_cuda_fattn_gemma_swa_kernel(4,false) || device<0 || !op ||
            op->op!=GGML_OP_FLASH_ATTN_EXT || op->type!=GGML_TYPE_F32 ||
            !op->src[0] || !op->src[1] || !op->src[2] || !op->src[3] || op->src[4] || op->src[5]) return 0;
    const auto * q=op->src[0];const auto * k=op->src[1];const auto * v=op->src[2];const auto * mask=op->src[3];
    if (q->type!=GGML_TYPE_F32 || q->ne[0]!=256 || q->ne[1]<3 || q->ne[1]>16 || q->ne[2]!=32 || q->ne[3]!=1 ||
            k->type!=GGML_TYPE_Q8_0 || v->type!=GGML_TYPE_Q4_0 || k->ne[0]!=256 || v->ne[0]!=256 ||
            k->ne[1]!=v->ne[1] || k->ne[2]!=16 || v->ne[2]!=16 || k->ne[3]!=1 || v->ne[3]!=1 ||
            k->nb[1]%16 || v->nb[1]%16 || k->nb[2]%16 || v->nb[2]%16 || k->view_offs%16 || v->view_offs%16 ||
            ggml_is_contiguously_allocated(k)!=ggml_is_contiguously_allocated(v) ||
            mask->type!=GGML_TYPE_F16 ||
            (ggml_get_op_params_i32(op,4)!=0 && ggml_get_op_params_i32(op,4)!=1024)) return 0;
    float scale,bias,softcap;
    memcpy(&scale,op->op_params,sizeof(float));
    memcpy(&bias,reinterpret_cast<const char *>(op->op_params)+sizeof(float),sizeof(float));
    memcpy(&softcap,reinterpret_cast<const char *>(op->op_params)+2*sizeof(float),sizeof(float));
    if (scale!=1.0f || bias!=0.0f || softcap!=0.0f) return 0;
    const auto & info=ggml_cuda_info();
    if (device>=info.device_count || info.devices[device].cc!=1200 || ggml_cuda_highest_compiled_arch(1200)!=1200) return 0;
    return uint32_t(ggml_cuda_kv_stream_mma_ncols1(uint32_t(q->ne[1]),2));
#else
    GGML_UNUSED(device); GGML_UNUSED(op);
    return 0;
#endif
}

bool ggml_cuda_fattn_gemma_swa(ggml_backend_cuda_context & ctx, ggml_tensor * op) {
#if GGML_CUDA_GEMMA_SWA_AVAILABLE
    switch (ggml_cuda_fattn_gemma_swa_columns(ctx.device,op)) {
        case 4: launch_swa<4>(ctx,op); return true;
        case 8: launch_swa<8>(ctx,op); return true;
        case 16: launch_swa<16>(ctx,op); return true;
        default: break;
    }
#else
    GGML_UNUSED(ctx); GGML_UNUSED(op);
#endif
    return false;
}
