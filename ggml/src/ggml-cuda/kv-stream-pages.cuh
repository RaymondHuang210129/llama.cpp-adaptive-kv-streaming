#pragma once

#include "fattn-mma-f16.cuh"
#include "kv-stream-pages.h"

static __device__ __forceinline__ const char * ggml_cuda_kv_page_row(
        const ggml_cuda_kv_page * pages, const uint32_t * rows, bool value, int head, int token,
        int map_first = 0, int map_tokens = INT32_MAX) {
    if (token < map_first || map_tokens <= 0) return nullptr;
    const uint32_t offset = uint32_t(token)-uint32_t(map_first);
    if (offset >= uint32_t(map_tokens)) return nullptr;
    const uint32_t reference = rows[offset];
    if (reference == GGML_CUDA_KV_ZERO_ROW) return nullptr;
    const auto & page = pages[reference >> 8];
    return (value ? page.v : page.k) + int64_t(reference & 255)*(value ? page.v_token_stride : page.k_token_stride) +
        int64_t(head)*(value ? page.v_head_stride : page.k_head_stride);
}

template<int warps, int rows, bool asynchronous>
static __device__ __forceinline__ void ggml_cuda_kv_pages_prefetch(
        const ggml_cuda_kv_page * pages, const uint32_t * map, bool value, int head, int first,
        char * staging, int bytes, int live, int map_first = 0, int map_tokens = INT32_MAX) {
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
            const auto * source = row < live ? ggml_cuda_kv_page_row(pages, map, value, head, first+row, map_first, map_tokens) : nullptr;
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
static __device__ __forceinline__ void ggml_cuda_kv_pages_decode(
        const ggml_cuda_kv_page * pages, const uint32_t * map, bool value, int head, int first, int feature,
        half2 * tile, int width, int live, bool contiguous, int map_first = 0, int map_tokens = INT32_MAX) {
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
            const auto * source = row < live ? ggml_cuda_kv_page_row(pages, map, value, head, first+row, map_first, map_tokens) : nullptr;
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

template<ggml_type key, ggml_type value_type, bool resume, bool dense_strided = false>
struct ggml_cuda_fattn_mma_page_kv : ggml_cuda_fattn_mma_typed_span_kv<key, value_type, resume> {
    static_assert((key == GGML_TYPE_Q4_0 || key == GGML_TYPE_Q8_0) &&
        (value_type == GGML_TYPE_Q4_0 || value_type == GGML_TYPE_Q8_0), "unqualified page MMA storage format");
    using base = ggml_cuda_fattn_mma_typed_span_kv<key, value_type, resume>;
    const ggml_cuda_kv_page * pages;
    const uint32_t * map;

    __device__ ggml_cuda_fattn_mma_page_kv(const ggml_cuda_kv_page * pages, const uint32_t * map,
            uint32_t flags, ggml_cuda_fattn_mma_resume_control control) :
        base{nullptr, 0, 0, flags, control}, pages(pages), map(map) {}

    __device__ __forceinline__ const int32_t * mask_bounds() const {
        if constexpr (dense_strided) return nullptr;
        return base::mask_bounds();
    }

    __device__ __forceinline__ ggml_cuda_fattn_mma_page_kv with_head(int next) const {
        auto result = *this; result.head = next; return result;
    }
    __device__ __forceinline__ ggml_cuda_fattn_mma_page_kv with_slice(int next) const {
        auto result = *this; result.slice = next; return result;
    }
    template<int stride, int warps, int rows, bool asynchronous, bool bounds, bool sparse>
    __device__ __forceinline__ void load(bool value, const half2 *, half2 * tile, int width, int,
            int first, int live, const int32_t *, int feature) const {
        static_assert(!sparse && base::encoded, "unsupported page attention loader");
        const int map_first = resume ? this->control.first : 0;
        const int map_tokens = resume ? this->control.end-this->control.first : INT32_MAX;
        if constexpr (asynchronous) {
            const int bytes = value ? ggml_cuda_fattn_encoded_traits<value_type>::row_bytes(width) :
                ggml_cuda_fattn_encoded_traits<key>::row_bytes(width);
            ggml_cuda_kv_pages_prefetch<warps, rows, true>(pages, map, value, this->head, first,
                reinterpret_cast<char *>(tile), bytes, live, map_first, map_tokens);
        } else if (value) {
            ggml_cuda_kv_pages_decode<value_type, stride, warps, rows, dense_strided>(pages, map, true, this->head, first,
                feature, tile, width, live, this->conversion_flags & 2, map_first, map_tokens);
        } else {
            ggml_cuda_kv_pages_decode<key, stride, warps, rows, dense_strided>(pages, map, false, this->head, first,
                feature, tile, width, live, this->conversion_flags & 1, map_first, map_tokens);
        }
    }
    template<int stride, int warps, int rows>
    __device__ __forceinline__ void finish_key(const char * raw, half2 * tile, int width) const {
        ggml_cuda_fattn_finish_encoded_tile<base::key_type, stride, warps, rows, dense_strided>(
            raw, tile, width, 0, width, dense_strided ? false : bool(this->conversion_flags & 1));
    }
    template<int stride, int warps, int rows>
    __device__ __forceinline__ void finish_value(const char * raw, half2 * tile, int width) const {
        ggml_cuda_fattn_finish_encoded_tile<base::v_type, stride, warps, rows, dense_strided>(
            raw, tile, width, 0, width, dense_strided ? false : bool(this->conversion_flags & 2));
    }
};

template<int dimension, int columns, int groups, ggml_type key, ggml_type value, bool resume = true, bool dense_strided = false>
__launch_bounds__(ggml_cuda_fattn_mma_get_nthreads(dimension, dimension, columns*groups),
    ggml_cuda_fattn_mma_get_occupancy(dimension, dimension, columns*groups))
static __global__ void ggml_cuda_fattn_mma_pages(
        const char * q, const char * k, const char * v, const char * mask, const char * sinks, const int * maximum,
        float * destination, float2 * metadata, float scale, float bias, float m0, float m1, uint32_t log2, float softcap,
        int32_t ne00, uint3 ne01, int32_t ne02, int32_t ne03, int32_t nb01, int32_t nb02, int32_t nb03,
        int32_t ne10, int32_t ne11, int32_t ne12, int32_t ne13, int32_t nb11, int32_t nb12, int64_t nb13,
        int32_t nb21, int32_t nb22, int64_t nb23,
        int32_t ne31, int32_t ne32, int32_t ne33, int32_t nb31, int32_t nb32, int64_t nb33,
        const ggml_cuda_kv_page * pages, const uint32_t * map, uint32_t flags,
        ggml_cuda_fattn_mma_resume_control control) {
    static_assert(dimension == 256 || dimension == 512, "unqualified page MMA head dimension");
#if defined(TURING_MMA_AVAILABLE)
    ggml_cuda_pdl_sync();
    flash_attn_ext_f16_impl<dimension, dimension, columns, groups, false, false, false>(
        q, k, v, mask, sinks, maximum, destination, metadata, scale, bias, m0, m1, log2, softcap,
        ne00, ne01, ne02, ne03, nb01, nb02, nb03, ne10, ne11, ne12, ne13, nb11, nb12, nb13, nb21, nb22, nb23,
        ne31, ne32, ne33, nb31, nb32, nb33,
        ggml_cuda_fattn_mma_page_kv<key, value, resume, dense_strided>{pages, map, flags, control});
#else
    NO_DEVICE_CODE;
#endif
}
