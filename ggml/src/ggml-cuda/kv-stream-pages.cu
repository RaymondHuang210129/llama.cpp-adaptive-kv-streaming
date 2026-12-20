#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
#include "kv-stream-pages.cuh"
#include "kv-stream-pages-dispatch.cuh"

template<ggml_type key, ggml_type value>
static ggml_kv_mma_page_kernel_t page_kernel(uint32_t columns, bool dense_strided) {
    if (columns == 4) return dense_strided ?
        ggml_cuda_fattn_mma_pages<256,4,8,key,value,true,true> :
        ggml_cuda_fattn_mma_pages<256,4,8,key,value,true,false>;
    if (columns == 8) return dense_strided ?
        ggml_cuda_fattn_mma_pages<256,8,8,key,value,true,true> :
        ggml_cuda_fattn_mma_pages<256,8,8,key,value,true,false>;
    return nullptr;
}

ggml_kv_mma_page_kernel_t ggml_cuda_kv_stream_page_kernel(ggml_type key, ggml_type value, uint32_t columns, bool dense_strided) {
    if (key == GGML_TYPE_Q8_0 && value == GGML_TYPE_Q4_0) return page_kernel<GGML_TYPE_Q8_0,GGML_TYPE_Q4_0>(columns,dense_strided);
    if (key == GGML_TYPE_Q8_0 && value == GGML_TYPE_Q8_0) return page_kernel<GGML_TYPE_Q8_0,GGML_TYPE_Q8_0>(columns,dense_strided);
    if (key == GGML_TYPE_Q4_0 && value == GGML_TYPE_Q4_0) return page_kernel<GGML_TYPE_Q4_0,GGML_TYPE_Q4_0>(columns,dense_strided);
    return nullptr;
}

ggml_cuda_kv_page_kernel_selection ggml_cuda_kv_stream_page_select(
        ggml_type key, ggml_type value, uint32_t dimension, uint32_t columns, uint32_t groups,
        uint32_t gqa, bool dense, int cc, int compiled) {
    ggml_cuda_kv_page_kernel_selection result;
    if (groups != 8 || !ggml_cuda_kv_page_arch_supported(cc,compiled)) return result;
    if (dimension == 256 && (gqa == 6 || gqa == 8)) {
        if (ggml_cuda_kv_page_columns_supported(compiled,columns))
            result.kernel = ggml_cuda_kv_stream_page_kernel(key,value,columns,dense);
    } else if (dimension == 512 && gqa == 8 && ggml_cuda_kv_page_geometry_columns_supported(compiled,dimension,columns)) {
        if (columns == 8 && (cc != GGML_CUDA_CC_BLACKWELL || compiled != GGML_CUDA_CC_BLACKWELL)) return result;
        result.kernel = ggml_cuda_kv_stream_page_d512_typed_kernel(key,value,columns,dense);
        if (result.kernel && columns == 8) result.physical_threads = 512;
    }
    return result;
}
#endif
