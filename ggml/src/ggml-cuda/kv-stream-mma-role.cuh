#pragma once

#include "kv-stream-mma-runtime.cuh"

static __device__ __forceinline__ half2 * ggml_cuda_fattn_mma_role_buffer() {
    __shared__ __align__(16) half2 buffer[4096];
    return buffer;
}

template<typename Base, bool producer_role>
struct ggml_cuda_fattn_mma_role_kv : Base {
    static constexpr bool producer = producer_role;
    mutable uint32_t pipeline_step = 0;

    __device__ __forceinline__ ggml_cuda_fattn_mma_role_kv with_head(int head) const {
        auto result = *this;
        result.head = head;
        return result;
    }

    __device__ __forceinline__ ggml_cuda_fattn_mma_role_kv with_slice(int slice) const {
        auto result = *this;
        result.slice = slice;
        return result;
    }

    template<int stride, int warps, int rows, bool asynchronous, bool bounds, bool sparse>
    __device__ __forceinline__ void load(bool value, const half2 * source, half2 * tile, int width, int row_stride,
            int first, int live, const int32_t * indices, int feature) const {
        static_assert(stride == 128 && rows == 32 && warps == 8 && !sparse, "unsupported role tile");
        if constexpr (producer) {
            if (!pipeline_step) Base::template load<stride,warps,rows,asynchronous,bounds,sparse>(
                value, source, tile, width, row_stride, first, live, indices, feature);
        }
    }

    __device__ __forceinline__ const half2 * pipeline_buffer(const half2 * tile) const {
        return pipeline_step & 1 ? ggml_cuda_fattn_mma_role_buffer() : tile;
    }

    template<bool last>
    __device__ __forceinline__ void retire(bool value, int feature, int first, int live, half2 * tile) const {
        if constexpr (producer) {
            if (!(last && value && feature)) {
                const bool next_value = feature == 0;
                const int next_feature = value ? 128 : 0;
                const int next_first = first + (value && feature ? 32 : 0);
                const int next_live = value && feature ? min(32, this->control.end - next_first) : live;
                half2 * destination = (pipeline_step + 1) & 1 ? ggml_cuda_fattn_mma_role_buffer() : tile;
                Base::template load<128,8,32,false,false,false>(
                    next_value, nullptr, destination, 128, 0, next_first, next_live, nullptr, next_feature);
            }
        }
        ++pipeline_step;
    }

    template<int columns, int warps, int rows, bool asynchronous, bool bounds, bool sparse>
    __device__ __forceinline__ void load_mask(const half * source, half * tile, int pitch, int first, int live,
            int column, uint3 shape, const int32_t * indices, const int32_t * interval) const {
        if constexpr (producer) flash_attn_ext_f16_load_mask<columns,8,rows,asynchronous,bounds,sparse>(
            source, tile, pitch, first, live, column, shape, indices, interval);
    }
};
