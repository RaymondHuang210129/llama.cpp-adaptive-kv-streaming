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


// Force the affected four-warp C4 geometry without changing device metadata.
template<bool paged>
__launch_bounds__(128,1)
static __global__ void gemma_output_retirement(const float * query, const ggml_cuda_kv_span * spans,
        const ggml_cuda_kv_page * pages, const uint32_t * map, const half * mask, float * output, uint3 queries) {
#if defined(TURING_MMA_AVAILABLE)
    constexpr int width=512, columns=4, groups=8, warps=4, heads=32, rows=64;
    static_assert(ggml_cuda_fattn_mma_get_nbatch_fa(width,width,columns*groups)==32 &&
        ggml_cuda_fattn_mma_get_nbatch_K2(width,width,columns*groups)==128 &&
        ggml_cuda_fattn_mma_get_nbatch_V2(width,width,columns*groups)==128,
        "retirement fixture requires the native C4 feature geometry");
    const ggml_cuda_fattn_mma_resume_control control{};
    const ggml_cuda_fattn_mma_typed_span_kv<GGML_TYPE_Q8_0,GGML_TYPE_Q4_0,false> span{spans,1,0,0,control};
    const ggml_cuda_fattn_mma_page_kv<GGML_TYPE_Q8_0,GGML_TYPE_Q4_0,false> page{pages,map,0,control};
    for(int head=0;head<4;++head) for(int tile=0;tile<2;++tile) {
        const auto * q=reinterpret_cast<const float2 *>(query)+head*groups*8*(width/2);
        auto * dst=reinterpret_cast<float2 *>(output)+size_t(blockIdx.x)*8*heads*(width/2)+head*groups*(width/2);
        if constexpr(paged) flash_attn_ext_f16_process_tile<width,width,columns,groups,warps,false,false,false,false,false>(
            q,nullptr,nullptr,mask,nullptr,nullptr,dst,nullptr,1.0f,1.0f,0.0f,
            queries,heads,groups,rows,width/2,width/2*8,0,0,rows,tile,0,0,2,page.with_head(head));
        else flash_attn_ext_f16_process_tile<width,width,columns,groups,warps,false,false,false,false,false>(
            q,nullptr,nullptr,mask,nullptr,nullptr,dst,nullptr,1.0f,1.0f,0.0f,
            queries,heads,groups,rows,width/2,width/2*8,0,0,rows,tile,0,0,2,span.with_head(head));
    }
#else
    GGML_UNUSED(query); GGML_UNUSED(spans); GGML_UNUSED(pages); GGML_UNUSED(map); GGML_UNUSED(mask); GGML_UNUSED(output); GGML_UNUSED(queries);
    NO_DEVICE_CODE;
#endif
}

// Constant rows give an independent scalar result with exactly representable FP16 accumulation.
static __global__ void gemma_output_expected(float * output, float offset) {
    const int i=int(blockIdx.x*blockDim.x+threadIdx.x);
    if(i>=4*512) return;
    const float probability=expf(-offset);
    const float value=(i%512<256 ? 0.25f : -0.75f)*float(i/512+1);
    const half product=__hmul(__float2half_rn(value),__float2half_rn(probability));
    output[i]=(__half2float(product)*64.0f)/(probability*64.0f);
}

static int qualify_output_retirement() {
    cudaDeviceProp props{};check(cudaGetDeviceProperties(&props,0));
    int compiled=0;
#ifdef __CUDA_ARCH_LIST__
    for(int arch:{__CUDA_ARCH_LIST__}) if(arch<=props.major*100+props.minor*10) compiled=std::max(compiled,arch);
#endif
    if(compiled<750) {std::puts("SKIP: CUDA attention retirement requires compiled Turing MMA support");return 77;}
    constexpr int width=512,rows=64,kv_heads=4,heads=32,queries=8,key_bytes=544,value_bytes=288;
    constexpr size_t shared=32*260*sizeof(half2)+32*128*sizeof(half2)+4*20*sizeof(half2);
    const int blocks=std::min(256,2*props.multiProcessorCount);
    const size_t count=size_t(blocks)*queries*heads*width;
    std::vector<char> key(size_t(rows)*kv_heads*key_bytes),value(size_t(rows)*kv_heads*value_bytes);
    const uint16_t key_scale=ggml_fp32_to_fp16(0.03125f);
    for(int row=0;row<rows;++row) for(int head=0;head<kv_heads;++head) for(int block=0;block<16;++block) {
        auto * k=key.data()+(size_t(row)*kv_heads+head)*key_bytes+block*34;
        auto * v=value.data()+(size_t(row)*kv_heads+head)*value_bytes+block*18;
        const uint16_t scale=ggml_fp32_to_fp16(0.125f*float(head+1));
        std::memcpy(k,&key_scale,2);std::memcpy(v,&scale,2);std::memset(v+2,block<8 ? 0xaa : 0x22,16);
    }
    page_allocation device_key(key.size()),device_value(value.size()),query(size_t(queries)*heads*width*sizeof(float));
    page_allocation output(count*sizeof(float)),expected(kv_heads*width*sizeof(float)),mask(size_t(queries)*rows*sizeof(half));
    page_allocation span(sizeof(ggml_cuda_kv_span)),page(sizeof(ggml_cuda_kv_page)),map(rows*sizeof(uint32_t));
    check(cudaMemcpy(device_key.data,key.data(),key.size(),cudaMemcpyHostToDevice));
    check(cudaMemcpy(device_value.data,value.data(),value.size(),cudaMemcpyHostToDevice));check(cudaMemset(query.data,0,size_t(queries)*heads*width*sizeof(float)));
    const ggml_cuda_kv_span source{device_key.as<char>(),device_value.as<char>(),0,rows,kv_heads*key_bytes,kv_heads*value_bytes,key_bytes,value_bytes};
    const ggml_cuda_kv_page owner{device_key.as<char>(),device_value.as<char>(),kv_heads*key_bytes,kv_heads*value_bytes,key_bytes,value_bytes,rows,GGML_CUDA_KV_PAGE_READABLE,1};
    std::vector<uint32_t> indices(rows);for(int i=0;i<rows;++i)indices[i]=uint32_t(i);
    check(cudaMemset(mask.data,0,size_t(queries)*rows*sizeof(half)));
    check(cudaMemcpy(span.data,&source,sizeof(source),cudaMemcpyHostToDevice));check(cudaMemcpy(page.data,&owner,sizeof(owner),cudaMemcpyHostToDevice));
    check(cudaMemcpy(map.data,indices.data(),indices.size()*sizeof(indices[0]),cudaMemcpyHostToDevice));
    gemma_output_expected<<<16,128>>>(expected.as<float>(),FATTN_KQ_MAX_OFFSET);check(cudaGetLastError());
    std::vector<uint32_t> gold(kv_heads*width),actual(count);
    check(cudaMemcpy(gold.data(),expected.data,gold.size()*sizeof(gold[0]),cudaMemcpyDeviceToHost));
    size_t failures=0;
    for(bool paged:{false,true}) {
        check(cudaMemset(output.data,0x5a,count*sizeof(float)));
        auto kernel=paged ? gemma_output_retirement<true> : gemma_output_retirement<false>;
        check(cudaFuncSetAttribute(kernel,cudaFuncAttributeMaxDynamicSharedMemorySize,int(shared)));
        kernel<<<blocks,dim3(32,4),shared>>>(query.as<float>(),span.as<ggml_cuda_kv_span>(),page.as<ggml_cuda_kv_page>(),map.as<uint32_t>(),mask.as<half>(),output.as<float>(),init_fastdiv_values(queries));
        check(cudaGetLastError());check(cudaMemcpy(actual.data(),output.data,count*sizeof(float),cudaMemcpyDeviceToHost));
        size_t mismatches=0;
        for(size_t i=0;i<count;++i) {
            const size_t feature=i%width,head=(i/width)%heads;
            const uint32_t want=gold[(head/8)*width+feature];
            if(actual[i]!=want) {
                if(mismatches<4)std::fprintf(stderr,"retirement mismatch: paged=%d word=%zu expected=%08x actual=%08x\n",int(paged),i,want,actual[i]);
                ++mismatches;
            }
        }
        std::printf("D512 C4 retirement: paged=%d blocks=%d compared=%zu mismatches=%zu\n",int(paged),blocks,count,mismatches);
        failures+=mismatches;
    }
    if(failures)throw std::runtime_error("shared output staging differs from independent constant-row result");
    return 0;
}

int main(int argc,char ** argv) {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || !devices) {std::puts("SKIP: CUDA attention device unavailable");return 77;}
    try {
        if(argc>1 && !std::strcmp(argv[1],"--output-retirement"))return qualify_output_retirement();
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
