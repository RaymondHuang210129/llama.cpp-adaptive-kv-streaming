#include "../ggml/src/ggml-cuda/common.cuh"
#include "../ggml/src/ggml-backend-impl.h"
#include "../ggml/src/ggml-cuda/kv-stream-dispatch.cuh"
#include "../ggml/src/ggml-cuda/kv-stream-runtime.cuh"
#include "../ggml/src/ggml-cuda/kv-stream-tile.cuh"
#include "../ggml/src/ggml-cuda/fattn.cuh"
#ifdef KV_STREAM_PASCAL_CUDA_TEST
#include "../ggml/src/ggml-cuda/kv-stream-pages.cuh"
#endif
#include "ggml-cpp.h"
#include <cstdlib>

#ifdef KV_STREAM_PASCAL_CUDA_TEST
template<ggml_type format, bool paged, bool dense>
static __global__ void page_load_probe(const ggml_cuda_kv_span * spans, int count,
        const ggml_cuda_kv_page * pages, const uint32_t * map, bool value, int head, int first,
        int live, int feature, bool contiguous, int map_first, int map_tokens, half2 * output) {
    __shared__ __align__(16) half2 tile[32*128];
    if constexpr (paged) {
        ggml_cuda_kv_pages_decode<format,128,8,32,dense>(
            pages,map,value,head,first,feature,tile,128,live,contiguous,map_first,map_tokens);
    } else {
        ggml_cuda_fattn_load_encoded_tile<format,128,8,32>(
            spans,count,value,0,0,feature,tile,128,live,contiguous);
    }
    __syncthreads();
    const unsigned thread = threadIdx.x + threadIdx.y*blockDim.x;
    for (unsigned i = thread; i < 32*128; i += blockDim.x*blockDim.y) output[i] = tile[i];
}

template<ggml_type format>
static bool page_load_probe_format(ggml_backend_t backend, const ggml_cuda_kv_span * spans, size_t count,
        const ggml_cuda_kv_page * pages, size_t page_count, const uint32_t * map, size_t map_tokens,
        bool value, bool dense, int head, int first, int live, int feature, bool contiguous, int map_first,
        std::vector<ggml_fp16_t> & expected, std::vector<ggml_fp16_t> & actual) {
    auto & ctx = *static_cast<ggml_backend_cuda_context *>(backend->context);
    ggml_cuda_set_device(ctx.device);
    const size_t pages_offset = (count*sizeof(*spans) + 127)/128*128;
    const size_t map_offset = (pages_offset + page_count*sizeof(*pages) + 127)/128*128;
    const size_t metadata_bytes = map_offset + map_tokens*sizeof(*map);
    constexpr size_t tile_bytes = 32*128*sizeof(half2);
    auto * type = ggml_backend_get_default_buffer_type(backend);
    ggml_backend_buffer_ptr metadata(ggml_backend_buft_alloc_buffer(type,metadata_bytes));
    ggml_backend_buffer_ptr output(ggml_backend_buft_alloc_buffer(type,2*tile_bytes));
    if (!metadata || !output) return false;
    auto * base = static_cast<char *>(ggml_backend_buffer_get_base(metadata.get()));
    auto * device_spans = reinterpret_cast<ggml_cuda_kv_span *>(base);
    auto * device_pages = reinterpret_cast<ggml_cuda_kv_page *>(base + pages_offset);
    auto * device_map = reinterpret_cast<uint32_t *>(base + map_offset);
    auto * result = static_cast<half2 *>(ggml_backend_buffer_get_base(output.get()));
    CUDA_CHECK(cudaMemcpyAsync(device_spans,spans,count*sizeof(*spans),cudaMemcpyHostToDevice,ctx.stream()));
    CUDA_CHECK(cudaMemcpyAsync(device_pages,pages,page_count*sizeof(*pages),cudaMemcpyHostToDevice,ctx.stream()));
    CUDA_CHECK(cudaMemcpyAsync(device_map,map,map_tokens*sizeof(*map),cudaMemcpyHostToDevice,ctx.stream()));
    const dim3 threads(ggml_cuda_info().devices[ctx.device].warp_size,8,1);
    page_load_probe<format,false,false><<<1,threads,0,ctx.stream()>>>(device_spans,int(count),device_pages,
        device_map,value,0,0,live,feature,contiguous,map_first,int(map_tokens),result);
    if (dense) page_load_probe<format,true,true><<<1,threads,0,ctx.stream()>>>(device_spans,int(count),device_pages,
        device_map,value,head,first,live,feature,contiguous,map_first,int(map_tokens),result + 32*128);
    else page_load_probe<format,true,false><<<1,threads,0,ctx.stream()>>>(device_spans,int(count),device_pages,
        device_map,value,head,first,live,feature,contiguous,map_first,int(map_tokens),result + 32*128);
    CUDA_CHECK(cudaGetLastError());
    expected.resize(tile_bytes/sizeof(ggml_fp16_t));actual.resize(expected.size());
    CUDA_CHECK(cudaMemcpyAsync(expected.data(),result,tile_bytes,cudaMemcpyDeviceToHost,ctx.stream()));
    CUDA_CHECK(cudaMemcpyAsync(actual.data(),result + 32*128,tile_bytes,cudaMemcpyDeviceToHost,ctx.stream()));
    CUDA_CHECK(cudaStreamSynchronize(ctx.stream()));
    return true;
}

bool kv_stream_test_page_load_bits(ggml_backend_t backend, int32_t format,
        const ggml_cuda_kv_span * spans, size_t count, const ggml_cuda_kv_page * pages, size_t page_count,
        const uint32_t * map, size_t map_tokens, bool value, bool dense, int head, int first, int live,
        int feature, bool contiguous, int map_first,
        std::vector<ggml_fp16_t> & expected, std::vector<ggml_fp16_t> & actual) {
    if (!backend || !count || !page_count || !map_tokens || map_tokens > INT_MAX) return false;
    if (format == GGML_TYPE_Q8_0) return page_load_probe_format<GGML_TYPE_Q8_0>(backend,spans,count,pages,
        page_count,map,map_tokens,value,dense,head,first,live,feature,contiguous,map_first,expected,actual);
    if (format == GGML_TYPE_Q4_0) return page_load_probe_format<GGML_TYPE_Q4_0>(backend,spans,count,pages,
        page_count,map,map_tokens,value,dense,head,first,live,feature,contiguous,map_first,expected,actual);
    return false;
}
#endif

// Exercise the real tile family on the current device, without pretending its architecture is older.
bool kv_stream_test_native_tile(ggml_backend_t backend, ggml_tensor * op) {
    auto & ctx=*static_cast<ggml_backend_cuda_context *>(backend->context);
    ggml_cuda_set_device(ctx.device);
    const size_t bytes=ggml_cuda_flash_attn_ext_selected_alloc_size(ggml_cuda_kv_stream_kernel_family::tile,op);
    ggml_backend_buffer_ptr buffer(ggml_backend_buft_alloc_buffer(ggml_backend_get_default_buffer_type(backend),bytes));
    if (!buffer) return false;
    auto native=*op;
    native.data=ggml_backend_buffer_get_base(buffer.get()); native.buffer=buffer.get();
    ggml_cuda_flash_attn_ext_selected(ctx,&native,ggml_cuda_kv_stream_kernel_family::tile);
    CUDA_CHECK(cudaMemcpyAsync(op->data,native.data,ggml_nbytes(op),cudaMemcpyDeviceToDevice,ctx.stream()));
    ggml_backend_synchronize(backend);
    return true;
}

bool kv_stream_test_tile_plan(ggml_backend_t backend, const ggml_tensor * op, size_t tokens,
        ggml_kv_stream_resume_plan & plan, size_t & bound) {
    auto & ctx=*static_cast<ggml_backend_cuda_context *>(backend->context);
    ggml_cuda_set_device(ctx.device);
    const auto * q=op->src[0], * k=op->src[1], * v=op->src[2];
    return ggml_cuda_kv_stream_tile_plan(ctx,k->type,v->type,uint32_t(q->ne[2]),uint32_t(k->ne[2]),
        uint32_t(q->ne[1]),tokens,plan,uint32_t(k->ne[0])) &&
        ggml_cuda_kv_stream_tile_prefill_bound(ctx,k->type,v->type,uint32_t(q->ne[2]),uint32_t(k->ne[2]),
            uint32_t(q->ne[1]),tokens,uint32_t(k->ne[0]),bound);
}

bool kv_stream_test_tile_run(ggml_backend_t backend, const ggml_tensor * op, const ggml_kv_stream_span_plan_view & view,
        ggml_backend_buffer_t workspace, const ggml_kv_stream_resume_plan & plan, size_t first, size_t end) {
    auto & ctx=*static_cast<ggml_backend_cuda_context *>(backend->context);
    ggml_cuda_set_device(ctx.device);
    return ggml_cuda_kv_stream_tile_launch(ctx,op,view,workspace,plan,first,end);
}

// Resolve and load real device code without claiming that the whole streamed workload is admitted.
bool kv_stream_test_dimension_instance(ggml_backend_t backend, ggml_type key, ggml_type value,
        uint32_t width, uint32_t columns, uint32_t groups, bool mma, bool resume, bool dense, bool report) {
    auto * ctx=static_cast<ggml_backend_cuda_context *>(backend->context);
    ggml_cuda_set_device(ctx->device);
    const auto prepared=[=](auto kernel) {
        if (!kernel) return false;
        cudaFuncAttributes attributes{};
        const auto status=cudaFuncGetAttributes(&attributes,kernel);
        if (status != cudaSuccess) { (void) cudaGetLastError(); return false; }
        if (report) std::printf("dimension-resource,k=%s,v=%s,width=%u,columns=%u,groups=%u,mma=%d,resume=%d,dense=%d,regs=%d,local=%zu,shared=%zu,maxthreads=%d\n",
            ggml_type_name(key),ggml_type_name(value),width,columns,groups,mma,resume,dense,
            attributes.numRegs,attributes.localSizeBytes,attributes.sharedSizeBytes,attributes.maxThreadsPerBlock);
        return attributes.maxThreadsPerBlock > 0 && attributes.numRegs > 0;
    };
    if (mma && width == 512) return prepared(ggml_cuda_kv_stream_mma_runtime_kernel(key,value,columns,groups,resume,dense));
    if (mma) return prepared(ggml_cuda_kv_stream_mma_kernel(key,value,columns,groups,resume,dense,width,width));
    return prepared(ggml_cuda_kv_stream_tile_kernel(key,value,columns,groups,width,width));
}

bool kv_stream_test_dimension_resources(ggml_backend_t backend, ggml_type key, ggml_type value,
        uint32_t width, uint32_t columns, uint32_t groups, bool resume, bool dense,
        size_t & shared_bytes, size_t & local_bytes, int & registers) {
    auto & ctx=*static_cast<ggml_backend_cuda_context *>(backend->context);
    ggml_cuda_set_device(ctx.device);
    const auto & device=ggml_cuda_info().devices[ctx.device];
    const void * kernel=width == 512 ? reinterpret_cast<const void *>(ggml_cuda_kv_stream_mma_runtime_select(
        key,value,columns,groups,groups,resume,dense,device.cc,ggml_cuda_highest_compiled_arch(device.cc)).kernel) : reinterpret_cast<const void *>(ggml_cuda_kv_stream_mma_kernel(
        key,value,columns,groups,resume,dense,width,width));
    if (!kernel) return false;
    cudaFuncAttributes attributes{};
    if (cudaFuncGetAttributes(&attributes,kernel) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    shared_bytes=attributes.sharedSizeBytes;
    local_bytes=attributes.localSizeBytes;
    registers=attributes.numRegs;
    return true;
}

bool kv_stream_test_runtime_role_available() {
    return ggml_cuda_kv_stream_mma_role_kernel(false) != nullptr;
}

bool kv_stream_test_runtime_role_admission(ggml_backend_t backend) {
    const auto & ctx = *static_cast<ggml_backend_cuda_context *>(backend->context);
    const auto & device = ggml_cuda_info().devices[ctx.device];
    const int cc = device.cc;
    const int compiled = ggml_cuda_highest_compiled_arch(cc);
    for (bool dense : {false, true}) {
        const auto fallback = [=](ggml_type key, ggml_type value, uint32_t columns, uint32_t groups,
                uint32_t gqa, bool resume, int selected_cc, int selected_arch) {
            const auto native = ggml_cuda_kv_stream_mma_runtime_kernel(key,value,columns,groups,resume,dense);
            const auto selected = ggml_cuda_kv_stream_mma_runtime_select(
                key,value,columns,groups,gqa,resume,dense,selected_cc,selected_arch);
            return selected.kernel == native && selected.physical_threads == 0;
        };
        if (!fallback(GGML_TYPE_Q8_0,GGML_TYPE_Q4_0,8,8,6,true,cc,compiled) ||
                !fallback(GGML_TYPE_Q8_0,GGML_TYPE_Q4_0,8,8,8,false,cc,compiled) ||
                !fallback(GGML_TYPE_Q8_0,GGML_TYPE_Q4_0,2,8,8,true,cc,compiled) ||
                !fallback(GGML_TYPE_Q8_0,GGML_TYPE_Q4_0,8,2,2,true,cc,compiled) ||
                !fallback(GGML_TYPE_Q8_0,GGML_TYPE_Q8_0,8,8,8,true,cc,compiled) ||
                !fallback(GGML_TYPE_Q4_0,GGML_TYPE_Q4_0,8,8,8,true,cc,compiled) ||
                !fallback(GGML_TYPE_F16,GGML_TYPE_F16,8,8,8,true,cc,compiled) ||
                !fallback(GGML_TYPE_Q8_0,GGML_TYPE_Q4_0,8,8,8,true,GGML_CUDA_CC_AMPERE,compiled) ||
                !fallback(GGML_TYPE_Q8_0,GGML_TYPE_Q4_0,8,8,8,true,cc,GGML_CUDA_CC_AMPERE)) return false;
        for (uint32_t columns : {1u,4u,8u}) {
            const auto native = ggml_cuda_kv_stream_mma_runtime_kernel(GGML_TYPE_Q8_0,GGML_TYPE_Q4_0,columns,8,true,dense);
            const auto selected = ggml_cuda_kv_stream_mma_runtime_select(
                GGML_TYPE_Q8_0,GGML_TYPE_Q4_0,columns,8,8,true,dense,cc,compiled);
            if (!selected.kernel || selected.kernel == native || selected.physical_threads != (columns == 8 ? 512u : 0u)) return false;
        }
    }
    return true;
}

// Encoded K/V pairs share one arithmetic body; input/resume policies remain distinct.
bool kv_stream_test_runtime_shared_instances() {
    const auto first=ggml_cuda_kv_stream_mma_runtime_kernel(GGML_TYPE_Q8_0,GGML_TYPE_Q4_0,4,8,false,false);
    return first && first == ggml_cuda_kv_stream_mma_runtime_kernel(GGML_TYPE_Q8_0,GGML_TYPE_Q8_0,4,8,false,false) &&
        first == ggml_cuda_kv_stream_mma_runtime_kernel(GGML_TYPE_Q5_1,GGML_TYPE_Q5_1,4,8,false,false) &&
        first != ggml_cuda_kv_stream_mma_runtime_kernel(GGML_TYPE_F16,GGML_TYPE_F16,4,8,false,false) &&
        first != ggml_cuda_kv_stream_mma_runtime_kernel(GGML_TYPE_Q8_0,GGML_TYPE_Q4_0,4,8,true,false) &&
        first != ggml_cuda_kv_stream_mma_runtime_kernel(GGML_TYPE_Q8_0,GGML_TYPE_Q4_0,8,8,false,false);
}

// A simulated host CC must match the code the driver actually loads, not just one target in a fat binary.
bool kv_stream_test_is_sm61_only() {
#ifdef __CUDA_ARCH_LIST__
    for (int arch : {__CUDA_ARCH_LIST__}) if (arch != 610) return false;
    return true;
#else
    return false;
#endif
}

// Never force a host architecture over a mixed-target binary with different device-side feature guards.
bool kv_stream_test_is_arch_only(int cc) {
#ifdef __CUDA_ARCH_LIST__
    for (int arch : {__CUDA_ARCH_LIST__}) if (arch != cc) return false;
    return true;
#else
    GGML_UNUSED(cc); return false;
#endif
}

// Constrain metadata only; this must not change any driver/device setting.
size_t kv_stream_test_shared_limit(ggml_backend_t backend, size_t limit) {
    ggml_backend_synchronize(backend);
    auto * ctx=static_cast<ggml_backend_cuda_context *>(backend->context);
    auto & info=const_cast<ggml_cuda_device_info &>(ggml_cuda_info());
    const size_t previous=info.devices[ctx->device].smpbo;
    info.devices[ctx->device].smpbo=limit;
    return previous;
}

// This single-process test restores the non-const device-info object before the borrowed backend is destroyed.
int kv_stream_test_override_cc(ggml_backend_t backend, int cc) {
    ggml_backend_synchronize(backend);
    auto * ctx = static_cast<ggml_backend_cuda_context *>(backend->context);
    auto & info = const_cast<ggml_cuda_device_info &>(ggml_cuda_info());
    const int previous = info.devices[ctx->device].cc;
    info.devices[ctx->device].cc = cc;
    return previous;
}

// The expected saved-state width belongs to the compiled kernel, including forward-JIT builds.
int kv_stream_test_compiled_cc(ggml_backend_t backend) {
    auto * ctx = static_cast<ggml_backend_cuda_context *>(backend->context);
    return ggml_cuda_highest_compiled_arch(ggml_cuda_info().devices[ctx->device].cc);
}

// Eager-only profiles must verify outputs and lifetime without expecting a native graph cache entry.
bool kv_stream_test_native_graphs_enabled() {
#ifdef GGML_CUDA_USE_GRAPHS
    return std::getenv("GGML_CUDA_DISABLE_GRAPHS") == nullptr;
#else
    return false;
#endif
}
