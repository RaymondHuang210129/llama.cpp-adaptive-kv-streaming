#include "kv-stream-block-test.h"
#include "../ggml/src/ggml-kv-stream-copy.h"
#include "../ggml/src/ggml-kv-stream-page-device.h"
#include "../src/llama-kv-stream-model.h"
#include "../src/llama-kv-stream-logical-cache.h"
#include "../src/llama-kv-stream-writer.h"
#include "../ggml/src/ggml-cuda/fattn-gemma-swa.h"
#include "../ggml/src/ggml-backend-operator-workspace.h"
#include <cuda_runtime_api.h>
#include <dlfcn.h>
#include <set>
#include <string>

namespace {
struct failure_probe {
    static failure_probe * active;
    size_t fail, calls = 0, invalid = 0, synchronizations = 0;
    size_t attributes = 0, fail_attribute = 0;
    bool poison;
    cudaError_t status;
    bool capture_llama;
    std::set<void *> streams, events;
    std::set<const void *> attribute_functions;
    std::string log;
    ggml_log_callback previous;
    void * user;
    // Interpose only one owner's initialization; all other CUDA calls remain real.
    failure_probe(size_t fail, bool poison, cudaError_t status = cudaErrorMemoryAllocation, bool capture_llama = false) :
            fail(fail), poison(poison), status(status), capture_llama(capture_llama) {
        GGML_ASSERT(!active); active = this;
        ggml_log_get(&previous, &user);
        const ggml_log_callback capture = [](ggml_log_level, const char * text, void * p) {
            static_cast<failure_probe *>(p)->log += text;
        };
        ggml_log_set(capture, this);
        if (capture_llama) llama_log_set(capture, this);
    }
    ~failure_probe() { if (capture_llama) llama_log_set(nullptr, nullptr); ggml_log_set(previous, user); active = nullptr; }
    template<class T> bool inject(T * output) {
        if (++calls != fail) return false;
        *output = poison ? reinterpret_cast<T>(UINTPTR_MAX) : nullptr;
        return true;
    }
};
failure_probe * failure_probe::active = nullptr;

template<class T> T original(const char * name) {
    auto symbol = dlsym(RTLD_NEXT, name);
    GGML_ASSERT(symbol); return reinterpret_cast<T>(symbol);
}
bool invalid(void * handle) {
    if (handle != reinterpret_cast<void *>(UINTPTR_MAX)) return false;
    if (failure_probe::active) ++failure_probe::active->invalid;
    return true;
}
}

extern "C" cudaError_t CUDARTAPI cudaStreamCreateWithFlags(cudaStream_t * output, unsigned flags) {
    auto * p = failure_probe::active;
    if (p && p->inject(output)) return p->status;
    const auto result = original<decltype(&cudaStreamCreateWithFlags)>("cudaStreamCreateWithFlags")(output, flags);
    if (p && result == cudaSuccess) p->streams.insert(*output);
    return result;
}
extern "C" cudaError_t CUDARTAPI cudaEventCreateWithFlags(cudaEvent_t * output, unsigned flags) {
    auto * p = failure_probe::active;
    if (p && p->inject(output)) return p->status;
    const auto result = original<decltype(&cudaEventCreateWithFlags)>("cudaEventCreateWithFlags")(output, flags);
    if (p && result == cudaSuccess) p->events.insert(*output);
    return result;
}
extern "C" cudaError_t CUDARTAPI cudaEventCreate(cudaEvent_t * output) {
    auto * p = failure_probe::active;
    if (p && p->inject(output)) return p->status;
    const auto result = original<decltype(&cudaEventCreate)>("cudaEventCreate")(output);
    if (p && result == cudaSuccess) p->events.insert(*output);
    return result;
}
extern "C" cudaError_t CUDARTAPI cudaFuncGetAttributes(cudaFuncAttributes * attributes, const void * function) {
    auto * p = failure_probe::active;
    if (p && ++p->attributes == p->fail_attribute) return cudaErrorMemoryAllocation;
    const auto result = original<decltype(&cudaFuncGetAttributes)>("cudaFuncGetAttributes")(attributes, function);
    if (p && result == cudaSuccess) p->attribute_functions.insert(function);
    return result;
}
extern "C" cudaError_t CUDARTAPI cudaStreamSynchronize(cudaStream_t stream) {
    if (failure_probe::active) ++failure_probe::active->synchronizations;
    if (invalid(stream)) return cudaErrorInvalidResourceHandle;
    return original<decltype(&cudaStreamSynchronize)>("cudaStreamSynchronize")(stream);
}
extern "C" cudaError_t CUDARTAPI cudaStreamDestroy(cudaStream_t stream) {
    if (invalid(stream)) return cudaErrorInvalidResourceHandle;
    const auto result = original<decltype(&cudaStreamDestroy)>("cudaStreamDestroy")(stream);
    if (failure_probe::active && result == cudaSuccess) failure_probe::active->streams.erase(stream);
    return result;
}
extern "C" cudaError_t CUDARTAPI cudaEventDestroy(cudaEvent_t event) {
    if (invalid(event)) return cudaErrorInvalidResourceHandle;
    const auto result = original<decltype(&cudaEventDestroy)>("cudaEventDestroy")(event);
    if (failure_probe::active && result == cudaSuccess) failure_probe::active->events.erase(event);
    return result;
}

int main(int argc, char ** argv) {
    const bool null_only = argc == 2 && !std::strcmp(argv[1], "--null-only");
    ggml_backend_load_all();
    auto * dev = ggml_backend_dev_by_name("CUDA0");
    if (!dev) return 77;
    ggml_backend_ptr backend(ggml_backend_dev_init(dev, nullptr));
    ggml_backend_synchronize(backend.get());
    auto get = reinterpret_cast<ggml_kv_stream_copy_ops_get>(ggml_backend_reg_get_proc_address(
        ggml_backend_dev_backend_reg(dev), "ggml_backend_kv_stream_copy_ops"));
    if (!get || !get()) return 77;
    const auto * ops = get();
    if (argc == 2 && !std::strcmp(argv[1], "--footprint")) {
        for (size_t slots : {size_t(2), size_t(2640), size_t(5514)}) {
            size_t before, after, total;
            GGML_ASSERT(cudaMemGetInfo(&before, &total) == cudaSuccess);
            std::unique_ptr<void, void(*)(void*)> bank(ops->prepare(backend.get(), slots, true), ops->free_prepared);
            GGML_ASSERT(bank && cudaMemGetInfo(&after, &total) == cudaSuccess);
            std::cout << "COPY_PREFLIGHT_FOOTPRINT,slots=" << slots << ",device_delta=" << (before >= after ? before-after : 0)
                      << ",feedback_bytes=" << (slots+5)*2*sizeof(uint64_t) << '\n';
        }
        return 0;
    }
    const ggml_kv_stream_shape shape{GGML_TYPE_Q8_0, GGML_TYPE_Q4_0, 256, 256, 4, 256, 128};
    ggml_kv_stream_layout layout;
    GGML_ASSERT(ggml_kv_stream_layout_make(shape, 512, layout).status == ggml_kv_stream_status::success);
    ggml_backend_buffer_ptr device(ggml_backend_buft_alloc_buffer(llama_kv_stream_device_buffer_type(dev), layout.bytes));
    ggml_backend_buffer_ptr host(ggml_backend_buft_alloc_buffer(llama_kv_stream_host_buffer_type(dev), layout.bytes));
    GGML_ASSERT(device && host);
    testing t;
    if (argc==2 && !std::strcmp(argv[1],"--gemma-swa-prepare-qualification")) {
        t.test("resident_SWA_prepares_all_query_tiles_and_layouts_before_first_use",[&](testing & t) {
            auto * registry=ggml_backend_dev_backend_reg(dev);
            const auto prepare=reinterpret_cast<ggml_backend_operator_workspace_prepare_t>(
                ggml_backend_reg_get_proc_address(registry,"ggml_backend_operator_workspace_prepare"));
            const auto query=reinterpret_cast<ggml_backend_operator_workspace_query_t>(
                ggml_backend_reg_get_proc_address(registry,"ggml_backend_operator_workspace_query"));
            using status=ggml_backend_operator_workspace_status;
            if (!t.assert_true(prepare && query && prepare(backend.get())==status::success)) return;
            std::set<const void *> expected;
            for (uint32_t columns : {4u,8u,16u}) for (bool contiguous : {false,true}) {
                const auto kernel=ggml_cuda_fattn_gemma_swa_kernel(columns,contiguous);
                if (!t.assert_true(kernel!=nullptr)) return;
                expected.insert(kernel);
            }
            t.assert_equal(size_t(6),expected.size());
            failure_probe probe(SIZE_MAX,false);
            size_t prepared=0;
            for (int queries : {3,4,8,12,16}) for (bool padded : {false,true}) {
                ggml_context_ptr metadata(ggml_init({1<<20,nullptr,true}));
                auto * q=ggml_new_tensor_3d(metadata.get(),GGML_TYPE_F32,256,queries,32);
                auto * kb=ggml_new_tensor_2d(metadata.get(),GGML_TYPE_Q8_0,256*(16+int(padded)),4096);
                auto * vb=ggml_new_tensor_2d(metadata.get(),GGML_TYPE_Q4_0,256*(16+int(padded)),4096);
                auto * k=ggml_view_3d(metadata.get(),kb,256,4096,16,kb->nb[1],ggml_row_size(kb->type,256),0);
                auto * v=ggml_view_3d(metadata.get(),vb,256,4096,16,vb->nb[1],ggml_row_size(vb->type,256),0);
                auto * mask=ggml_new_tensor_2d(metadata.get(),GGML_TYPE_F16,4096,queries);
                auto * op=ggml_flash_attn_ext(metadata.get(),q,k,v,mask,1.0f,0.0f,0.0f);
                ggml_backend_operator_workspace workspace;
                if (!t.assert_true(query(backend.get(),op,&workspace)==status::success)) return;
                if (!prepared) {
                    if (!t.assert_true("first query loads every future SWA geometry and conversion policy",
                            std::all_of(expected.begin(),expected.end(),[&](const void * kernel) {
                                return probe.attribute_functions.count(kernel)==1;
                            }))) return;
                    prepared=probe.attributes;
                } else t.assert_equal(prepared,probe.attributes);
            }
        });
        return t.summary();
    }
#ifdef KV_COPY_INIT_MODEL_TEST
    if (argc == 2 && !std::strcmp(argv[1], "--gemma-portable-page-qualification")) {
        int major = 0, minor = 0;
        if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, 0) != cudaSuccess ||
                cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, 0) != cudaSuccess || major != 12 || minor != 0) return 77;
        t.test("portable_D512_preparation_is_atomic_per_format_and_keeps_large_tile_fallback", [&](testing & t) {
            const auto * pages = ggml_kv_stream_page_ops_query(backend.get());
            if (!t.assert_true(pages != nullptr)) return;
            const bool role = ggml_cuda_fattn_gemma_swa_kernel(4, false) != nullptr;
            for (auto pair : {std::pair{GGML_TYPE_Q8_0, GGML_TYPE_Q4_0},
                              std::pair{GGML_TYPE_Q8_0, GGML_TYPE_Q8_0},
                              std::pair{GGML_TYPE_Q4_0, GGML_TYPE_Q4_0}}) {
                const ggml_kv_stream_attention_request request{{pair.first, pair.second, 512, 512, 4, 256, 128}, 32, 1, 512};
                const size_t family = role && pair.first == GGML_TYPE_Q8_0 && pair.second == GGML_TYPE_Q4_0 ? 8 : 6;
                fixture f(backend.get(), true, pair.first, pair.second, 512, false, 2, 4, 0, 512, 512);
                block_inputs input(f, 512, 1, false, 32);
                ggml_context_ptr metadata(ggml_init({65536, nullptr, true}));
                auto * k = ggml_new_tensor_3d(metadata.get(), pair.first, 512, 512, 4);
                auto * v = ggml_new_tensor_3d(metadata.get(), pair.second, 512, 512, 4);
                k->nb[1] = f.host->layout().k_token_bytes; k->nb[2] = f.host->layout().k_row_bytes;
                v->nb[1] = f.host->layout().v_token_bytes; v->nb[2] = f.host->layout().v_row_bytes;
                auto * op = ggml_flash_attn_ext(metadata.get(), input.q, k, v, input.mask, 1.0f, 0, 0);
                ggml_prec_set_acc(op, GGML_PREC_F32);
                op->buffer = input.output->buffer; op->data = input.output->data;
                const auto sentinel = input.read();
                failure_probe probe(SIZE_MAX, false);
                for (size_t failed = 1; failed <= family; ++failed) {
                    t.assert_true("another format's preparation cannot admit this format", !pages->supports(backend.get(), op));
                    const size_t before = probe.attributes;
                    probe.fail_attribute = before + failed;
                    if (!t.assert_true("any failed family member prevents readiness publication", !pages->prepare(backend.get(), request))) return;
                    if (!t.assert_equal(before + failed, probe.attributes)) return;
                    if (!t.assert_true("a failed preparation keeps the output and admission unchanged",
                            same_float_bits(sentinel, input.read()) && !pages->supports(backend.get(), op))) return;
                }
                probe.fail_attribute = 0;
                probe.attribute_functions.clear();
                const size_t before = probe.attributes;
                if (!t.assert_true("preparation retries every eligible member", pages->prepare(backend.get(), request))) return;
                if (!t.assert_equal(before + family, probe.attributes) || !t.assert_equal(family, probe.attribute_functions.size())) return;
                const size_t prepared = probe.attributes;
                if (!t.assert_true("ready families do not initialize again", pages->prepare(backend.get(), request) && probe.attributes == prepared)) return;
                for (int64_t queries : {1, 2, 3, 4, 8, 12}) {
                    block_inputs batch(f, 512, size_t(queries), false, 32);
                    auto * out = ggml_flash_attn_ext(metadata.get(), batch.q, k, v, batch.mask, 1.0f, 0, 0);
                    ggml_prec_set_acc(out, GGML_PREC_F32);
                    out->buffer = batch.output->buffer; out->data = batch.output->data;
                    const bool expected = queries <= 4 || family == 8;
                    if (!t.assert_true("readiness admits only query tiles with actual factories", pages->supports(backend.get(), out) == expected)) return;
                }
                if (!t.assert_true("all preparation and support queries preserve output", same_float_bits(sentinel, input.read()))) return;
                t.out << "portable page preparation exact: K=" << ggml_type_name(pair.first)
                      << " V=" << ggml_type_name(pair.second) << " kernels=" << family << '\n';
            }
        });
        return t.summary();
    }
    t.test("page_kernel_formats_are_prepared_independently_and_retry_after_failure", [&](testing & t) {
        const auto * pages = ggml_kv_stream_page_ops_query(backend.get());
        if (!t.assert_true(pages != nullptr)) return;
        const auto get_native = reinterpret_cast<ggml_kv_stream_partial_ops_get>(ggml_backend_reg_get_proc_address(
            ggml_backend_dev_backend_reg(dev), "ggml_backend_kv_stream_partial_ops"));
        const auto * native = get_native ? get_native() : nullptr;
        ggml_kv_stream_resume_plan plan;
        if (!native || !native->resume_plan || !native->resume_plan(backend.get(), GGML_TYPE_Q8_0,
                GGML_TYPE_Q4_0, 24, 4, 8, 8192, plan) || plan.kernel_config[0] != 2) {
            t.skip("Native resumable MMA is unavailable on this compiled device path");
            return;
        }
        failure_probe probe(SIZE_MAX, false);
        for (auto pair : {std::pair{GGML_TYPE_Q8_0, GGML_TYPE_Q4_0},
                          std::pair{GGML_TYPE_Q8_0, GGML_TYPE_Q8_0},
                          std::pair{GGML_TYPE_Q4_0, GGML_TYPE_Q4_0}}) {
            const ggml_kv_stream_attention_request request{{pair.first, pair.second, 256, 256, 4, 256, 128}, 24, 8, 8192};
            const size_t before = probe.attributes;
            probe.fail_attribute = before + 2;
            if (!t.assert_true(!pages->prepare(backend.get(), request))) return;
            if (!t.assert_equal(before + 2, probe.attributes)) return;
            probe.fail_attribute = 0;
            if (!t.assert_true(pages->prepare(backend.get(), request) && probe.attributes > before + 2)) return;
            const size_t prepared = probe.attributes;
            if (!t.assert_true(pages->prepare(backend.get(), request) && probe.attributes == prepared)) return;
            const ggml_kv_stream_attention_request first{{GGML_TYPE_Q8_0, GGML_TYPE_Q4_0, 256, 256, 4, 256, 128}, 24, 8, 8192};
            if (!t.assert_true(pages->prepare(backend.get(), first) && probe.attributes == prepared)) return;
        }
        const auto prepared = probe.attributes;
        for (int32_t type : {-1, int32_t(GGML_TYPE_COUNT), int32_t(GGML_TYPE_Q5_0)}) for (bool key : {false, true}) {
            ggml_kv_stream_attention_request request{{GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, 256, 256, 4, 256, 128}, 24, 8, 8192};
            (key ? request.shape.type_k : request.shape.type_v) = type;
            t.assert_true(!pages->prepare(backend.get(), request) && probe.attributes == prepared);
        }
    });
    if (argc>1 && !std::strcmp(argv[1],"--gemma-page-qualification"))
    t.test("head512_pages_prepare_after_head256_without_sharing_readiness", [&](testing & t) {
        const auto * pages=ggml_kv_stream_page_ops_query(backend.get());
        if (!t.assert_true(pages != nullptr)) return;
        failure_probe probe(SIZE_MAX,false);
        const ggml_kv_stream_attention_request qwen{{GGML_TYPE_Q8_0,GGML_TYPE_Q4_0,256,256,4,256,128},24,8,8192};
        if (!t.assert_true(pages->prepare(backend.get(),qwen))) return;
        const size_t before=probe.attributes;
        const ggml_kv_stream_attention_request gemma{{GGML_TYPE_Q8_0,GGML_TYPE_Q4_0,512,512,4,256,128},32,1,8192};
        probe.fail_attribute=before+2;
        if (!t.assert_true(!pages->prepare(backend.get(),gemma))) return;
        if (!t.assert_equal(before+2,probe.attributes)) return;
        if (!t.assert_true(pages->prepare(backend.get(),qwen) && probe.attributes == before+2)) return;
        probe.fail_attribute=0;
        if (!t.assert_true(pages->prepare(backend.get(),gemma) && probe.attributes > before+2)) return;
        const size_t prepared=probe.attributes;
        if (!t.assert_true(pages->prepare(backend.get(),gemma) && probe.attributes == prepared)) return;
        for (int defect=0;defect<7;++defect) {
            auto invalid=gemma;
            if (defect==0) invalid.shape.head_dim_k=256;
            if (defect==1) invalid.shape.head_dim_v=256;
            if (defect==2) invalid.query_heads=24;
            if (defect==3) invalid.shape.heads=0;
            if (defect==4) invalid.shape.page_tokens=128;
            if (defect==5) invalid.shape.type_k=GGML_TYPE_COUNT;
            if (defect==6) invalid.query_tokens=0;
            t.assert_true(!pages->prepare(backend.get(),invalid) && probe.attributes == prepared);
        }
        t.assert_true(pages->prepare(backend.get(),qwen) && probe.attributes == prepared);
        t.assert_true(pages->prepare(backend.get(),gemma) && probe.attributes == prepared);
    });
    t.test("decode_quote_prepares_vector_fallbacks_before_group_reduction", [&](testing & t) {
        const auto get_native = reinterpret_cast<ggml_kv_stream_partial_ops_get>(ggml_backend_reg_get_proc_address(
            ggml_backend_dev_backend_reg(dev), "ggml_backend_kv_stream_partial_ops"));
        const auto * native = get_native ? get_native() : nullptr;
        if (!t.assert_true(native && native->decode_workspace)) return;
        if (!native->capabilities || !native->capabilities(backend.get(), GGML_TYPE_Q8_0, GGML_TYPE_Q8_0).direct_pair ||
                !native->capabilities(backend.get(), GGML_TYPE_Q4_0, GGML_TYPE_Q4_0).direct_pair) {
            t.skip("Native Q8V8/Q4V4 attention is not compiled for this device");
            return;
        }
        using get_name = cudaError_t (*)(const char **, const void *);
        const auto name = reinterpret_cast<get_name>(dlsym(RTLD_NEXT, "cudaFuncGetName"));
        if (!name) { t.skip("CUDA runtime has no kernel-name introspection"); return; }
        failure_probe probe(SIZE_MAX, false);
        size_t bytes = 0;
        if (!t.assert_true(native->decode_workspace(backend.get(), GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, 24, 4, 8, 8192, bytes))) return;
        size_t vector_variants = 0;
        for (const auto * function : probe.attribute_functions) {
            const char * text = nullptr;
            if (name(&text, function) == cudaSuccess && text && std::strstr(text, "flash_attn_ext_vec_resume")) ++vector_variants;
        }
        if (!t.assert_equal(size_t(8), vector_variants)) return;
        probe.fail_attribute = probe.attributes + 2;
        bytes = 777;
        t.assert_true(!native->decode_workspace(backend.get(), GGML_TYPE_Q4_0, GGML_TYPE_Q4_0, 24, 4, 8, 8192, bytes));
        t.assert_equal(size_t(777), bytes);
        probe.fail_attribute = 0;
        t.assert_true(native->decode_workspace(backend.get(), GGML_TYPE_Q4_0, GGML_TYPE_Q4_0, 24, 4, 8, 8192, bytes) && bytes > 0);
    });
#endif
    t.test("group_writer_preflights_download_resources_before_admission", [&](testing & t) {
        llama_kv_stream_context_limits limits;
        GGML_ASSERT(llama_kv_stream_context_limits_make(1024, 1024, 2, limits));
        std::shared_ptr<llama_kv_stream_slot_table> table(llama_kv_stream_slot_table::create(limits));
        auto writer = std::shared_ptr<llama_kv_stream_writer>(llama_kv_stream_writer::create(
            backend.get(), device.get(), layout.bytes, shape, 256));
        GGML_ASSERT(table && writer);
        ggml_context_ptr metadata(ggml_init({16384, nullptr, true}));
        auto * source = ggml_new_tensor_2d(metadata.get(), GGML_TYPE_F32, 1024, 2);
        ggml_backend_buffer_ptr input(ggml_backend_alloc_ctx_tensors(metadata.get(), backend.get()));
        GGML_ASSERT(input);
        std::vector<float> values(2048, 1.25f);
        ggml_backend_tensor_set_async(backend.get(), source, values.data(), 0, values.size()*sizeof(float));
        ggml_backend_synchronize(backend.get());
        std::vector<llama_kv_stream_host_range> routes(1);
        routes[0].buffer.reset(ggml_backend_buffer_retain(host.get()));
        routes[0].bytes = 2*layout.k_token_bytes;
        failure_probe probe(SIZE_MAX, false);
        auto producer = llama_kv_stream_group_producer::create(table, writer, 256, 4, 2);
        t.assert_true(bool(producer));
        t.assert_equal(size_t(1), probe.streams.size());
        t.assert_equal(size_t(4), probe.events.size());
        const auto calls = probe.calls;
        auto replacement = llama_kv_stream_group_producer::create(table, writer, 256, 4, 2);
        t.assert_true(bool(replacement));
        t.assert_equal(calls, probe.calls);
        llama_kv_stream_writer_completion completion;
        t.assert_true(writer->generate_async_routed(source, false, routes,
            [](const ggml_tensor *, size_t, size_t) { return true; }, completion));
        GGML_ASSERT(completion.device && completion.host);
        t.assert_true(completion.device->synchronize() && completion.host->synchronize());
        // Only the two returned completion markers are created by the first write.
        t.assert_equal(calls + 2, probe.calls);
        t.assert_equal(size_t(1), probe.streams.size());
        completion = {};
        writer->release_completed();
        replacement.reset(); producer.reset(); writer.reset();
        t.assert_true(probe.streams.empty() && probe.events.empty());
    });
    t.test("group_writer_download_preflight_failure_is_retryable", [&](testing & t) {
        llama_kv_stream_context_limits limits;
        GGML_ASSERT(llama_kv_stream_context_limits_make(1024, 1024, 2, limits));
        std::shared_ptr<llama_kv_stream_slot_table> table(llama_kv_stream_slot_table::create(limits));
        for (size_t failure = 1; failure <= 5; ++failure) {
            auto writer = std::shared_ptr<llama_kv_stream_writer>(llama_kv_stream_writer::create(
                backend.get(), device.get(), layout.bytes, shape, 256));
            GGML_ASSERT(writer);
            {
                failure_probe probe(failure, true);
                auto producer = llama_kv_stream_group_producer::create(table, writer, 256, 4, 2);
                t.assert_true(!producer);
                t.assert_equal(failure, probe.calls);
                t.assert_equal(size_t(0), probe.invalid);
                t.assert_true(probe.streams.empty() && probe.events.empty());
                t.assert_true(probe.log.find("out of memory") != std::string::npos);
            }
            t.assert_true(bool(llama_kv_stream_group_producer::create(table, writer, 256, 4, 2)));
        }
    });
#ifdef KV_COPY_INIT_MODEL_TEST
    t.test("model_preflight_propagates_resource_oom_before_inference", [&](testing & t) {
        for (uint32_t dim : {256u,512u}) {
            fixture f(backend.get(), true, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, 513, false,
                dim==512 ? 10 : 1,dim==512 ? 4 : 2,0,dim,dim);
            const llama_kv_stream_model_config config{backend.get(), f.host->config(), f.policy.pool_bytes, 256, dim==512 ? 32u : 4u, true};
            {
                failure_probe probe(1, true, cudaErrorMemoryAllocation, true);
                uint32_t unavailable = 99;
                auto model = llama_kv_stream_model::create(config, &unavailable);
                t.assert_true(!model);
                t.assert_equal(uint32_t(0), unavailable);
                t.assert_equal(size_t(1), probe.calls);
                t.assert_equal(size_t(0), probe.invalid);
                t.assert_true(probe.log.find("preflight failed") != std::string::npos);
                t.assert_true(probe.log.find("out of memory") != std::string::npos);
                t.assert_true(probe.streams.empty() && probe.events.empty());
            }
            t.assert_true("prepared-resource failure leaves model admission retryable",bool(llama_kv_stream_model::create(config)));
        }
    });
#endif
    t.test("prepared_copy_resources_reject_invalid_capacity_before_creation", [&](testing & t) {
        failure_probe probe(1, true);
        t.assert_true(!ops->prepare(backend.get(), 0, true));
        t.assert_true(!ops->prepare(backend.get(), SIZE_MAX, true));
        t.assert_true(!ops->prepare(nullptr, 2, true));
        t.assert_equal(size_t(0), probe.calls);
        t.assert_true(probe.streams.empty() && probe.events.empty());
    });
    t.test("prepared_copy_resources_fail_before_binding_and_keep_original_error", [&](testing & t) {
        if (!t.assert_true(ops->version >= 11)) return;
        for (size_t failure = 1; failure <= 11; ++failure) {
            failure_probe probe(failure, true);
            void * prepared = ops->prepare(backend.get(), 2, true);
            t.assert_true(!prepared);
            if (prepared) ops->free_prepared(prepared);
            t.assert_equal(failure, probe.calls);
            t.assert_equal(size_t(0), probe.invalid);
            t.assert_true(probe.streams.empty() && probe.events.empty());
            t.assert_true(probe.log.find("out of memory") != std::string::npos);
        }
    });
    t.test("prepared_copy_resources_rebind_without_creation_and_serialize_feedback", [&](testing & t) {
        if (!t.assert_true(ops->version >= 11)) return;
        std::unique_ptr<void, void(*)(void*)> prepared(ops->prepare(backend.get(), 2, true), ops->free_prepared);
        GGML_ASSERT(prepared);
        std::unique_ptr<void, void(*)(void*)> first(nullptr, ops->free), next(nullptr, ops->free);
        {
            failure_probe probe(1, true);
            first.reset(ops->create_prepared(backend.get(), prepared.get(), device.get(), host.get(), shape, 1));
            next.reset(ops->create_prepared(backend.get(), prepared.get(), device.get(), host.get(), shape, 2));
            t.assert_true(first && next);
            t.assert_true(ops->measure(first.get(), true) && ops->measure(next.get(), true));
            t.assert_equal(size_t(0), probe.calls);
            // No second owner may overwrite counters whose old readback is still retained.
            t.assert_true(ops->begin(first.get()));
            t.assert_true(!ops->begin(next.get()));
            ops->drain(first.get());
            t.assert_true(!ops->begin(next.get()));
            first.reset();
            t.assert_true(ops->begin(next.get()));
            ops->drain(next.get());
            t.assert_equal(size_t(0), probe.calls);
        }
        prepared.reset();
        t.assert_true(ops->begin(next.get()));
        ops->drain(next.get());
        next.reset();
    });
    t.test("prepared_copy_resources_reject_over_capacity_without_native_creation", [&](testing & t) {
        if (!t.assert_true(ops->version >= 11)) return;
        std::unique_ptr<void, void(*)(void*)> prepared(ops->prepare(backend.get(), 1, false), ops->free_prepared);
        GGML_ASSERT(prepared);
        failure_probe probe(1, true);
        t.assert_true(!ops->create_prepared(backend.get(), prepared.get(), device.get(), host.get(), shape, 2));
        std::unique_ptr<void, void(*)(void*)> queue(ops->create_prepared(backend.get(), prepared.get(), device.get(), host.get(), shape, 1), ops->free);
        t.assert_true(bool(queue));
        t.assert_true(!ops->measure(queue.get(), true));
        t.assert_equal(size_t(0), probe.calls);
    });
    t.test("copy_queue_creation_failures_preserve_error_and_release_owned_handles", [&](testing & t) {
        for (bool poison : {false, true}) {
            if (poison && null_only) continue;
            for (size_t failure = 1; failure <= 6; ++failure) {
                failure_probe probe(failure, poison);
                void * queue = ops->create(backend.get(), device.get(), host.get(), shape, 2);
                t.assert_true(!queue);
                if (queue) ops->free(queue);
                t.assert_equal(failure, probe.calls);
                t.assert_equal(size_t(0), probe.invalid);
                t.assert_equal(size_t(0), probe.synchronizations);
                t.assert_true(probe.streams.empty() && probe.events.empty());
                t.assert_true(probe.log.find("out of memory") != std::string::npos);
                t.assert_true(probe.log.find(failure == 1 ? "cudaStreamCreateWithFlags" : "cudaEventCreateWithFlags") != std::string::npos);
                t.assert_true(cudaGetLastError() == cudaSuccess);
            }
        }
    });
    t.test("feedback_creation_failures_preserve_error_and_allow_retry", [&](testing & t) {
        std::unique_ptr<void, void(*)(void*)> queue(ops->create(backend.get(), device.get(), host.get(), shape, 2), ops->free);
        GGML_ASSERT(queue && ops->measure(queue.get(), true) && ops->measure(queue.get(), false));
        for (bool poison : {false, true}) {
            if (poison && null_only) continue;
            for (size_t failure = 1; failure <= 5; ++failure) {
                {
                    failure_probe probe(failure, poison);
                    t.assert_true(!ops->measure(queue.get(), true));
                    t.assert_equal(failure, probe.calls);
                    t.assert_equal(size_t(0), probe.invalid);
                    t.assert_true(probe.streams.empty() && probe.events.empty());
                    t.assert_true(probe.log.find("out of memory") != std::string::npos);
                    t.assert_true(probe.log.find(failure == 1 ? "cudaStreamCreateWithFlags" : failure < 4 ? "cudaEventCreateWithFlags" : "cudaEventCreate") != std::string::npos);
                    t.assert_true(cudaGetLastError() == cudaSuccess);
                }
                t.assert_true(ops->measure(queue.get(), true) && ops->measure(queue.get(), false));
            }
        }
    });
    t.test("non_memory_creation_errors_are_not_mislabeled_as_oom", [&](testing & t) {
        failure_probe probe(1, !null_only, cudaErrorInvalidValue);
        void * queue = ops->create(backend.get(), device.get(), host.get(), shape, 2);
        t.assert_true(!queue);
        if (queue) ops->free(queue);
        t.assert_true(probe.log.find("invalid argument") != std::string::npos);
        t.assert_true(probe.log.find("out of memory") == std::string::npos);
        t.assert_equal(size_t(0), probe.invalid);
    });
    return t.summary();
}
