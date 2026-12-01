#include "testing.h"
#include "ggml-cpp.h"
#include "../ggml/src/ggml-backend-operator-workspace.h"

#include <cuda_runtime_api.h>
#include <dlfcn.h>
#include <algorithm>
#include <set>

struct kernel_probe {
    static kernel_probe * active;
    size_t calls = 0, fail_at = 1, late = 0;
    bool admitted = false;
    std::set<const void *> prepared;
    kernel_probe() { GGML_ASSERT(!active); active = this; }
    ~kernel_probe() { active = nullptr; }
};
kernel_probe * kernel_probe::active = nullptr;

extern "C" cudaError_t CUDARTAPI cudaFuncSetAttribute(const void * function, cudaFuncAttribute attribute, int value) {
    static auto real = reinterpret_cast<decltype(&cudaFuncSetAttribute)>(dlsym(RTLD_NEXT, "cudaFuncSetAttribute"));
    GGML_ASSERT(real);
    auto * probe = kernel_probe::active;
    if (probe && attribute == cudaFuncAttributeMaxDynamicSharedMemorySize) {
        if (++probe->calls == probe->fail_at) return cudaErrorMemoryAllocation;
        if (probe->admitted && !probe->prepared.count(function)) ++probe->late;
    }
    const auto status = real(function, attribute, value);
    if (probe && status == cudaSuccess) probe->prepared.insert(function);
    return status;
}

int main(int argc, char ** argv) {
    ggml_type type = GGML_TYPE_IQ4_NL;
    if (argc > 2) {
        if (std::string(argv[2]) == "iq4_xs") type = GGML_TYPE_IQ4_XS;
        else if (std::string(argv[2]) == "q2_k") type = GGML_TYPE_Q2_K;
        else GGML_ASSERT(std::string(argv[2]) == "iq4_nl");
    }
    ggml_backend_load_all();
    auto * device = ggml_backend_dev_by_name("CUDA0");
    if (!device) return 77;
    ggml_backend_ptr backend(ggml_backend_dev_init(device, nullptr));
    auto * registry = ggml_backend_dev_backend_reg(device);
    auto prepare = reinterpret_cast<ggml_backend_operator_workspace_prepare_t>(
        ggml_backend_reg_get_proc_address(registry, "ggml_backend_operator_workspace_prepare"));
    auto query = reinterpret_cast<ggml_backend_operator_workspace_graph_query_t>(
        ggml_backend_reg_get_proc_address(registry, "ggml_backend_operator_workspace_graph_query"));
    using result = ggml_backend_operator_workspace_status;
    if (!prepare || !query) return 77;
    GGML_ASSERT(prepare(backend.get()) == result::success);
    testing t;
    t.test("mmq_preflight_loads_tail_kernels_and_preserves_retry_after_oom", [&](testing & t) {
        ggml_context_ptr metadata(ggml_init({1024*1024, nullptr, true}));
        auto * a = ggml_new_tensor_2d(metadata.get(), type, 256, 128);
        auto * b = ggml_new_tensor_2d(metadata.get(), GGML_TYPE_F32, 256, 256);
        auto * output = ggml_mul_mat(metadata.get(), a, b);
        auto * graph = ggml_new_graph_custom(metadata.get(), 16, false);
        ggml_build_forward_expand(graph, output);
        ggml_backend_operator_phase_workspace layout;
        kernel_probe probe;
        if (argc == 2) probe.fail_at = std::stoul(argv[1]);
        t.assert_true(query(backend.get(), graph, &layout) == result::failed);
        t.assert_equal(probe.fail_at, probe.calls);
        probe.fail_at = 0;
        if (!t.assert_true(query(backend.get(), graph, &layout) == result::success)) return;
        t.assert_true(!probe.prepared.empty());
        const auto calls = probe.calls;
        t.assert_true(query(backend.get(), graph, &layout) == result::success);
        t.assert_equal(calls, probe.calls);
        probe.admitted = true;
        for (int rows : {128, 129}) for (int columns : {16, 32, 48, 64, 80, 96, 112, 128, 144, 160, 176, 192, 208, 216, 224, 240, 248, 256}) {
            ggml_context_ptr ctx(ggml_init({1024*1024, nullptr, true}));
            auto * weight = ggml_new_tensor_2d(ctx.get(), type, 256, rows);
            auto * input = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, 256, columns);
            auto * product = ggml_mul_mat(ctx.get(), weight, input);
            auto * execution = ggml_new_graph_custom(ctx.get(), 16, false);
            ggml_build_forward_expand(execution, product);
            ggml_backend_buffer_ptr storage(ggml_backend_alloc_ctx_tensors(ctx.get(), backend.get()));
            if (!t.assert_true(bool(storage))) return;
            ggml_backend_buffer_clear(storage.get(), 0);
            if (!t.assert_true(ggml_backend_graph_compute(backend.get(), execution) == GGML_STATUS_SUCCESS)) return;
            std::vector<float> values(rows*columns, 1.0f);
            ggml_backend_tensor_get(product, values.data(), 0, values.size()*sizeof(float));
            t.assert_true(std::all_of(values.begin(), values.end(), [](float value) { return value == 0.0f; }));
        }
        t.assert_equal(size_t(0), probe.late);
    });
    return t.summary();
}
