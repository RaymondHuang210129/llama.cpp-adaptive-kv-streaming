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
#endif
