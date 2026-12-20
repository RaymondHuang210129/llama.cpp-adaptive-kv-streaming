#pragma once

template<typename KV, typename = void>
struct ggml_cuda_fattn_mma_roles {
    static constexpr bool enabled = false;
    static constexpr bool producer = false;
};

template<typename KV>
struct ggml_cuda_fattn_mma_roles<KV, std::void_t<decltype(KV::producer)>> {
    static constexpr bool enabled = true;
    static constexpr bool producer = KV::producer;
};

template<typename KV>
static __device__ __forceinline__ unsigned ggml_cuda_fattn_mma_thread_y() {
    if constexpr (ggml_cuda_fattn_mma_roles<KV>::enabled && !ggml_cuda_fattn_mma_roles<KV>::producer) {
        return threadIdx.y - 256/ggml_cuda_get_physical_warp_size();
    }
    return threadIdx.y;
}

template<typename KV>
static __device__ __forceinline__ unsigned ggml_cuda_fattn_mma_block_y() {
    if constexpr (ggml_cuda_fattn_mma_roles<KV>::enabled) {
        return 256/ggml_cuda_get_physical_warp_size();
    }
    return blockDim.y;
}

template<typename KV>
static __device__ __forceinline__ void ggml_cuda_fattn_mma_barrier() {
    if constexpr (ggml_cuda_fattn_mma_roles<KV>::enabled) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
        if constexpr (ggml_cuda_fattn_mma_roles<KV>::producer) {
            asm volatile("bar.arrive 1,512;bar.sync 2,512;" ::: "memory");
        } else {
            asm volatile("bar.sync 1,512;bar.arrive 2,512;" ::: "memory");
        }
#endif
    } else {
        __syncthreads();
    }
}

template<typename KV>
static __device__ __forceinline__ const half2 * ggml_cuda_fattn_mma_pipeline_buffer(const KV & kv, const half2 * tile) {
    if constexpr (ggml_cuda_fattn_mma_roles<KV>::enabled) {
        return kv.pipeline_buffer(tile);
    }
    return tile;
}

template<bool last, typename KV>
static __device__ __forceinline__ void ggml_cuda_fattn_mma_retire(
        const KV & kv, bool value, int feature, int first, int live, half2 * tile) {
    if constexpr (ggml_cuda_fattn_mma_roles<KV>::enabled) {
        kv.template retire<last>(value, feature, first, live, tile);
    }
}

template<int columns, int warps, int rows, bool asynchronous, bool bounds, bool sparse, typename KV>
static __device__ __forceinline__ void ggml_cuda_fattn_mma_load_mask(
        const KV & kv, const half * source, half * tile, int pitch, int first, int live, int column,
        uint3 shape, const int32_t * indices, const int32_t * interval) {
    if constexpr (ggml_cuda_fattn_mma_roles<KV>::enabled) {
        kv.template load_mask<columns,warps,rows,asynchronous,bounds,sparse>(
            source, tile, pitch, first, live, column, shape, indices, interval);
    } else {
        flash_attn_ext_f16_load_mask<columns,warps,rows,asynchronous,bounds,sparse>(
            source, tile, pitch, first, live, column, shape, indices, interval);
    }
}
