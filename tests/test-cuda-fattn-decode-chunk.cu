#include "fattn-mma-quant-chunk.cuh"
#include "kv-stream-pages.cuh"
#include "ggml.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <vector>

static void check(cudaError_t error) {
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}

// Compare aligned/unaligned eight-value groups and zero padding to the original converter's bits.
template<ggml_type type>
static __global__ void compare_chunks(const char * rows, int row_bytes, int count, half2 * output) {
    const int chunk = int(blockIdx.x*blockDim.x+threadIdx.x);
    if (chunk >= (count+1)*125) return;
    const int row = chunk/125, first = chunk%125*2;
    const char * source = row == count ? nullptr : rows+row*row_bytes;
    half2 decoded[4];
    ggml_cuda_fattn_decode_strided_chunk8<type>(source,first,decoded);
    for (int pair = 0; pair < 4; ++pair) {
        output[chunk*8+pair] = ggml_cuda_fattn_decode_pair<type>(source,first+2*pair,false);
        output[chunk*8+4+pair] = decoded[pair];
    }
}

// Exercise signed packed extrema and subnormal/negative/maximum finite FP16 block scales.
template<ggml_type type>
static void qualify() {
    constexpr int count = 256, width = 256;
    const size_t row_bytes = ggml_row_size(type,width);
    std::vector<char> rows(row_bytes*count);
    std::vector<float> values(count*width);
    for (size_t i = 0; i < values.size(); ++i) values[i] = float(int(i*19%251)-125)/128;
    ggml_quantize_chunk(type,values.data(),rows.data(),0,count,width,nullptr);
    if constexpr (type == GGML_TYPE_Q8_0 || type == GGML_TYPE_Q4_0) {
        const uint16_t scales[] = {0,0x8000,1,0x8001,0x03ff,0x0400,0x3555,0x3c00,0xbc00,0x7bff};
        constexpr int bytes = ggml_cuda_fattn_encoded_traits<type>::bytes;
        for (int row = 0; row < count; ++row) for (int block = 0; block < width/32; ++block) {
            char * encoded = rows.data()+row*row_bytes+block*bytes;
            const uint16_t scale = scales[(row+block)%10];
            std::memcpy(encoded,&scale,2);
            for (int byte = 2; byte < bytes; ++byte) encoded[byte] = char(row+byte*31+block*7);
        }
    }
    char * device_rows = nullptr;
    half2 * device_output = nullptr;
    const size_t output_bytes = (count+1)*125*8*sizeof(half2);
    check(cudaMalloc(&device_rows,rows.size()));
    check(cudaMalloc(&device_output,output_bytes));
    check(cudaMemcpy(device_rows,rows.data(),rows.size(),cudaMemcpyHostToDevice));
    compare_chunks<type><<<((count+1)*125+127)/128,128>>>(device_rows,int(row_bytes),count,device_output);
    check(cudaGetLastError());
    std::vector<uint32_t> output(output_bytes/4);
    check(cudaMemcpy(output.data(),device_output,output_bytes,cudaMemcpyDeviceToHost));
    check(cudaFree(device_output));
    check(cudaFree(device_rows));
    for (size_t chunk = 0; chunk < (count+1)*125; ++chunk) for (int pair = 0; pair < 4; ++pair)
        if (output[chunk*8+pair] != output[chunk*8+4+pair])
            throw std::runtime_error("eight-value conversion differs from stock pair bits");
    std::printf("%s: %d chunks bit-exact\n",ggml_type_name(type),(count+1)*125);
}

template<ggml_type type, int mode>
static __global__ void page_loads(const ggml_cuda_kv_page * pages, const uint32_t * map,
        const char * dense, uint32_t * output, int tokens, bool value, bool contiguous, bool null_holes=false) {
    constexpr int width=128, rows=32, warps=4, stride=136;
    constexpr int bytes=ggml_cuda_fattn_encoded_traits<type>::row_bytes(width);
    extern __shared__ __align__(16) char storage[];
    auto * tile=reinterpret_cast<half2 *>(storage+rows*bytes);
    const int first=int(blockIdx.x)*rows,head=int(blockIdx.y),thread=int(threadIdx.y)*32+int(threadIdx.x);
    const int live=min(rows,tokens-first);
    if constexpr (mode==0) {
        for (int i=thread;i<live*width;i+=warps*32) {
            const auto * source=null_holes && (first+i/width)%31==0 ? nullptr :
                dense+(size_t(first+i/width)*gridDim.y+head)*bytes;
            const half2 decoded=ggml_cuda_fattn_decode_pair<type>(source,2*(i%width),contiguous);
            uint32_t bits;memcpy(&bits,&decoded,sizeof(bits));
            output[(size_t(first+i/width)*gridDim.y+head)*width+i%width]=bits;
        }
        return;
    } else if constexpr (mode==1) {
        ggml_cuda_kv_pages_decode<type,stride,warps,rows>(pages,map,value,head,first,0,tile,width,live,contiguous);
    } else {
        ggml_cuda_kv_pages_prefetch<warps,rows,mode==3>(pages,map,value,head,first,storage,bytes,live);
#ifdef CP_ASYNC_AVAILABLE
        if constexpr (mode==3) cp_async_wait_all();
#endif
        __syncthreads();
        ggml_cuda_fattn_finish_encoded_tile<type,stride,warps,rows>(storage,tile,width,0,width,contiguous);
    }
    __syncthreads();
    for (int i=thread;i<live*width;i+=warps*32) {
        const half2 decoded=*swizzle<stride>(tile,(i/width)*stride+i%width,i/width);
        uint32_t bits;memcpy(&bits,&decoded,sizeof(bits));
        output[(size_t(first+i/width)*gridDim.y+head)*width+i%width]=bits;
    }
}

struct page_allocation {
    void * data=nullptr;
    explicit page_allocation(size_t bytes) { check(cudaMalloc(&data,bytes)); }
    ~page_allocation() { if (data) (void) cudaFree(data); }
    page_allocation(const page_allocation &)=delete;
    template<typename T> T * as() { return static_cast<T *>(data); }
};

template<ggml_type type>
static void qualify_pages(int tokens,int owners,bool holes,bool contiguous,bool inject) {
    constexpr int heads=4,width=128,rows=32;
    constexpr int bytes=ggml_cuda_fattn_encoded_traits<type>::row_bytes(width);
    constexpr int block_bytes=ggml_cuda_fattn_encoded_traits<type>::bytes;
    std::vector<int> first(owners+1);
    for (int owner=0;owner<owners;++owner) first[owner+1]=first[owner]+((tokens+owners-1-owner)/owners+255)/256;
    const int count=first.back();
    const size_t strides[2]={heads*bytes+16,heads*bytes+32};
    std::vector<char> encoded[2],packed[2];
    for (int side=0;side<2;++side) {
        encoded[side].resize(size_t(count)*256*strides[side]);packed[side].resize(size_t(tokens)*heads*bytes);
        for (int row=0;row<count*256;++row) for (int head=0;head<heads;++head) for (int block=0;block<8;++block) {
            auto * address=encoded[side].data()+size_t(row)*strides[side]+head*bytes+block*block_bytes;
            const uint16_t scale=uint16_t(0x1800+((row*3+head*7+block*5+side*11)%128)*8);
            std::memcpy(address,&scale,2);
            for (int i=2;i<block_bytes;++i) address[i]=char(row*17+head*13+block*19+i*23+side*31);
        }
    }
    page_allocation key(encoded[0].size()),value(encoded[1].size());
    check(cudaMemcpy(key.data,encoded[0].data(),encoded[0].size(),cudaMemcpyHostToDevice));
    check(cudaMemcpy(value.data,encoded[1].data(),encoded[1].size(),cudaMemcpyHostToDevice));
    std::vector<ggml_cuda_kv_page> pages(count);
    for (int owner=0;owner<owners;++owner) for (int page=first[owner];page<first[owner+1];++page) {
        const int physical=count-1-page,local=page-first[owner],valid=std::min(256,(tokens+owners-1-owner)/owners-local*256);
        pages[page]={key.as<char>()+size_t(physical)*256*strides[0],value.as<char>()+size_t(physical)*256*strides[1],
            int64_t(strides[0]),int64_t(strides[1]),bytes,bytes,uint32_t(valid),GGML_CUDA_KV_PAGE_READABLE,42};
    }
    std::vector<uint32_t> map(tokens,GGML_CUDA_KV_ZERO_ROW);
    for (int token=0;token<tokens;++token) {
        if (holes && token%31==0) continue;
        const int owner=token%owners,local=token/owners,page=first[owner]+local/256;
        map[token]=uint32_t(page*256+local%256);
        const size_t physical=size_t(count-1-page)*256+local%256;
        for (int side=0;side<2;++side) for (int head=0;head<heads;++head)
            std::memcpy(packed[side].data()+(size_t(token)*heads+head)*bytes,
                encoded[side].data()+physical*strides[side]+head*bytes,bytes);
    }
    if (!ggml_cuda_kv_page_map_validate(pages.data(),pages.size(),map.data(),map.size(),heads,bytes,bytes,42))
        throw std::runtime_error("invalid page-load fixture");
    if (inject) map[1]=map[2];
    page_allocation device_pages(pages.size()*sizeof(pages[0])),device_map(map.size()*sizeof(map[0]));
    check(cudaMemcpy(device_pages.data,pages.data(),pages.size()*sizeof(pages[0]),cudaMemcpyHostToDevice));
    check(cudaMemcpy(device_map.data,map.data(),map.size()*sizeof(map[0]),cudaMemcpyHostToDevice));
    const size_t output_bytes=size_t(tokens)*heads*width*sizeof(uint32_t),shared=rows*bytes+rows*136*sizeof(half2);
    page_allocation dense(packed[0].size()),expected(output_bytes),actual(output_bytes);
    const dim3 grid((tokens+rows-1)/rows,heads),block(32,4);
    std::vector<uint32_t> oracle(output_bytes/4),observed(output_bytes/4);
    for (bool side : {false,true}) {
        check(cudaMemcpy(dense.data,packed[side].data(),packed[side].size(),cudaMemcpyHostToDevice));
        for (int mode : {1,2,3}) {
            page_loads<type,0><<<grid,block,shared>>>(device_pages.as<ggml_cuda_kv_page>(),device_map.as<uint32_t>(),dense.as<char>(),expected.as<uint32_t>(),tokens,side,contiguous,holes && mode==1);
            check(cudaGetLastError());check(cudaMemcpy(oracle.data(),expected.data,output_bytes,cudaMemcpyDeviceToHost));
            if (mode==1) page_loads<type,1><<<grid,block,shared>>>(device_pages.as<ggml_cuda_kv_page>(),device_map.as<uint32_t>(),nullptr,actual.as<uint32_t>(),tokens,side,contiguous);
            if (mode==2) page_loads<type,2><<<grid,block,shared>>>(device_pages.as<ggml_cuda_kv_page>(),device_map.as<uint32_t>(),nullptr,actual.as<uint32_t>(),tokens,side,contiguous);
            if (mode==3) page_loads<type,3><<<grid,block,shared>>>(device_pages.as<ggml_cuda_kv_page>(),device_map.as<uint32_t>(),nullptr,actual.as<uint32_t>(),tokens,side,contiguous);
            check(cudaGetLastError());check(cudaMemcpy(observed.data(),actual.data,output_bytes,cudaMemcpyDeviceToHost));
            if (oracle!=observed) throw std::runtime_error("paged row decode differs from native converter");
        }
    }
}

int main(int argc,char ** argv) {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || !devices) return 77;
    try {
        const bool pages_only=argc>1 && !std::strcmp(argv[1],"--pages-only");
        const bool inject=argc>1 && !std::strcmp(argv[1],"--pages-inject");
        if (!pages_only && !inject) {
            qualify<GGML_TYPE_Q8_0>(); qualify<GGML_TYPE_Q4_0>();
            qualify<GGML_TYPE_Q4_1>(); qualify<GGML_TYPE_Q5_0>(); qualify<GGML_TYPE_Q5_1>();
            qualify<GGML_TYPE_F16>(); qualify<GGML_TYPE_BF16>(); qualify<GGML_TYPE_F32>();
        }
        for (int tokens : {529,8193}) for (int owners : {1,2,3,4}) for (bool holes : {false,true}) for (bool contiguous : {false,true}) {
            qualify_pages<GGML_TYPE_Q8_0>(tokens,owners,holes,contiguous,inject);
            qualify_pages<GGML_TYPE_Q4_0>(tokens,owners,holes,contiguous,inject);
        }
        std::puts("Page loads: synchronous decoding/copies and architecture-selected async copies are bit-exact");
    } catch (const std::exception & error) {
        std::fprintf(stderr,"%s\n",error.what()); return 1;
    }
    return 0;
}
