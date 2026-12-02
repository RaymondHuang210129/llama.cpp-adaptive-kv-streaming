#include "testing.h"
#include "ggml-cpp.h"
#include "../ggml/src/ggml-backend-operator-workspace.h"

#include <cuda_runtime_api.h>
#include <dlfcn.h>
#include <algorithm>
#include <cstring>
#include <set>

struct kernel_probe {
    static kernel_probe * active;
    size_t calls = 0, fail_at = 1, late = 0;
    size_t attributes = 0, fail_attribute = 0;
    bool admitted = false;
    std::set<const void *> prepared;
    std::set<const void *> late_functions;
    kernel_probe() { GGML_ASSERT(!active); active = this; }
    ~kernel_probe() { active = nullptr; }
};
kernel_probe * kernel_probe::active = nullptr;

extern "C" cudaError_t CUDARTAPI cudaFuncGetAttributes(cudaFuncAttributes * attributes, const void * function) {
    static auto real = reinterpret_cast<decltype(&cudaFuncGetAttributes)>(dlsym(RTLD_NEXT, "cudaFuncGetAttributes"));
    GGML_ASSERT(real);
    auto * probe = kernel_probe::active;
    if (probe) {
        if (++probe->attributes == probe->fail_attribute) return cudaErrorMemoryAllocation;
        if (probe->admitted && !probe->prepared.count(function)) { ++probe->late; probe->late_functions.insert(function); }
    }
    const auto status = real(attributes, function);
    if (probe && status == cudaSuccess) probe->prepared.insert(function);
    return status;
}

extern "C" cudaError_t CUDARTAPI cudaFuncSetAttribute(const void * function, cudaFuncAttribute attribute, int value) {
    static auto real = reinterpret_cast<decltype(&cudaFuncSetAttribute)>(dlsym(RTLD_NEXT, "cudaFuncSetAttribute"));
    GGML_ASSERT(real);
    auto * probe = kernel_probe::active;
    if (probe && attribute == cudaFuncAttributeMaxDynamicSharedMemorySize) {
        if (++probe->calls == probe->fail_at) return cudaErrorMemoryAllocation;
        if (probe->admitted && !probe->prepared.count(function)) { ++probe->late; probe->late_functions.insert(function); }
    }
    const auto status = real(function, attribute, value);
    if (probe && status == cudaSuccess) probe->prepared.insert(function);
    return status;
}

int main(int argc, char ** argv) {
    const bool vector = argc > 1 && std::string(argv[1]) == "--mmvq";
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
    if (argc > 1 && std::string(argv[1]) == "--binbcast") {
        t.test("binary_quote_prepares_fused_broadcast_variants_before_admission", [&](testing & t) {
            const auto fill = [](ggml_type dtype, size_t bytes, float value) {
                std::vector<uint8_t> result(bytes);
                uint32_t bits = 0;
                if (dtype == GGML_TYPE_F32) std::memcpy(&bits, &value, sizeof(value));
                else if (dtype == GGML_TYPE_F16) bits = ggml_fp32_to_fp16(value);
                else bits = ggml_fp32_to_bf16(value).bits;
                const size_t size = ggml_type_size(dtype);
                for (size_t offset = 0; offset < bytes; offset += size) std::memcpy(result.data()+offset, &bits, size);
                return result;
            };
            kernel_probe probe;
            probe.fail_at = 0;
            for (bool multiply : {false, true}) for (auto dtype : {GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_BF16}) {
                ggml_context_ptr metadata(ggml_init({1024*1024, nullptr, true}));
                auto * a = ggml_new_tensor_2d(metadata.get(), dtype, 256, 3);
                auto * b = ggml_new_tensor_2d(metadata.get(), dtype, 256, 3);
                auto * graph = ggml_new_graph_custom(metadata.get(), 16, false);
                ggml_build_forward_expand(graph, multiply ? ggml_mul(metadata.get(), a, b) : ggml_add(metadata.get(), a, b));
                ggml_backend_operator_phase_workspace layout;
                const auto before = probe.prepared.size();
                probe.fail_attribute = probe.attributes + 2;
                if (!t.assert_true(query(backend.get(), graph, &layout) == result::failed)) return;
                probe.fail_attribute = 0;
                if (!t.assert_true(query(backend.get(), graph, &layout) == result::success)) return;
                t.assert_equal(before + 16, probe.prepared.size());
                probe.admitted = true;
                for (int count = 1; count <= 8; ++count) for (bool strided : {false, true}) {
                    ggml_context_ptr ctx(ggml_init({1024*1024, nullptr, true}));
                    auto * x = ggml_new_tensor_2d(ctx.get(), dtype, 256, 3);
                    auto * y = ggml_new_tensor_2d(ctx.get(), dtype, 256, 3);
                    if (strided) { x = ggml_transpose(ctx.get(), x); y = ggml_transpose(ctx.get(), y); }
                    auto * output = x;
                    for (int i = 0; i < count; ++i) output = multiply ? ggml_mul(ctx.get(), output, y) : ggml_add(ctx.get(), output, y);
                    auto * execution = ggml_new_graph_custom(ctx.get(), 32, false);
                    ggml_build_forward_expand(execution, output);
                    ggml_backend_buffer_ptr storage(ggml_backend_alloc_ctx_tensors(ctx.get(), backend.get()));
                    if (!t.assert_true(bool(storage))) return;
                    auto left = fill(dtype, ggml_nbytes(x), 1), right = fill(dtype, ggml_nbytes(y), multiply ? 2 : 1);
                    ggml_backend_tensor_set(x, left.data(), 0, left.size());
                    ggml_backend_tensor_set(y, right.data(), 0, right.size());
                    if (!t.assert_true(ggml_backend_graph_compute(backend.get(), execution) == GGML_STATUS_SUCCESS)) return;
                    std::vector<uint8_t> actual(ggml_nbytes(output));
                    ggml_backend_tensor_get(output, actual.data(), 0, actual.size());
                    t.assert_true(actual == fill(dtype, actual.size(), multiply ? float(1 << count) : float(1 + count)));
                }
                probe.admitted = false;
            }
            t.assert_equal(size_t(0), probe.late);
        });
        return t.summary();
    }
    if (argc > 1 && std::string(argv[1]) == "--top-k") {
        t.test("top_k_quote_prepares_radix_fallback_before_group_growth", [&](testing & t) {
            ggml_context_ptr metadata(ggml_init({1024*1024, nullptr, true}));
            auto * input = ggml_new_tensor_2d(metadata.get(), GGML_TYPE_F32, 8192, 1);
            auto * graph = ggml_new_graph_custom(metadata.get(), 16, false);
            ggml_build_forward_expand(graph, ggml_top_k(metadata.get(), input, 1));
            ggml_backend_operator_phase_workspace layout;
            kernel_probe probe;
            probe.fail_at = 0;
            probe.fail_attribute = 2;
            if (!t.assert_true(query(backend.get(), graph, &layout) == result::failed)) return;
            probe.fail_attribute = 0;
            if (!t.assert_true(query(backend.get(), graph, &layout) == result::success)) return;
            t.assert_true(probe.prepared.size() >= 5);
            using get_name = cudaError_t (*)(const char **, const void *);
            const auto name = reinterpret_cast<get_name>(dlsym(RTLD_NEXT, "cudaFuncGetName"));
            if (name) {
                size_t radix = 0;
                for (auto function : probe.prepared) {
                    const char * text = nullptr;
                    if (name(&text, function) == cudaSuccess && text && std::strstr(text, "top_k_radix")) ++radix;
                }
                t.assert_equal(size_t(5), radix);
            }
            probe.admitted = true;
            for (int columns : {8192, 131072}) for (int rows : {3, 7}) for (int k : {1, 7}) {
                ggml_context_ptr ctx(ggml_init({1024*1024, nullptr, true}));
                auto * x = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, columns, rows);
                auto * output = ggml_top_k(ctx.get(), x, k);
                auto * execution = ggml_new_graph_custom(ctx.get(), 16, false);
                ggml_build_forward_expand(execution, output);
                ggml_backend_buffer_ptr storage(ggml_backend_alloc_ctx_tensors(ctx.get(), backend.get()));
                if (!t.assert_true(bool(storage))) return;
                std::vector<float> values(size_t(columns)*rows);
                for (size_t i = 0; i < values.size(); ++i) values[i] = float(i);
                ggml_backend_tensor_set(x, values.data(), 0, values.size()*sizeof(float));
                if (!t.assert_true(ggml_backend_graph_compute(backend.get(), execution) == GGML_STATUS_SUCCESS)) return;
                std::vector<int> actual(size_t(k)*rows);
                ggml_backend_tensor_get(output, actual.data(), 0, actual.size()*sizeof(int));
                for (int row = 0; row < rows; ++row) {
                    std::sort(actual.begin()+row*k, actual.begin()+(row+1)*k);
                    for (int i = 0; i < k; ++i) t.assert_equal(columns-k+i, actual[row*k+i]);
                }
            }
            t.assert_equal(size_t(0), probe.late);
        });
        return t.summary();
    }
    if (argc > 1 && std::string(argv[1]) == "--concat") {
        t.test("concat_preflight_loads_layout_variants_and_preserves_retry_after_oom", [&](testing & t) {
            kernel_probe probe;
            probe.fail_at = 0;
            for (auto dtype : {GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_I8, GGML_TYPE_I64}) {
                ggml_context_ptr metadata(ggml_init({1024*1024, nullptr, true}));
                auto * a = ggml_new_tensor_4d(metadata.get(), dtype, 4, 3, 2, 2);
                auto * b = ggml_new_tensor_4d(metadata.get(), dtype, 4, 3, 2, 2);
                auto * graph = ggml_new_graph_custom(metadata.get(), 16, false);
                ggml_build_forward_expand(graph, ggml_concat(metadata.get(), a, b, 0));
                ggml_backend_operator_phase_workspace layout;
                const auto before = probe.prepared.size();
                probe.fail_attribute = probe.attributes + 2;
                if (!t.assert_true(query(backend.get(), graph, &layout) == result::failed)) return;
                probe.fail_attribute = 0;
                if (!t.assert_true(query(backend.get(), graph, &layout) == result::success)) return;
                t.assert_equal(before + 7, probe.prepared.size());
                const auto attributes = probe.attributes;
                t.assert_true(query(backend.get(), graph, &layout) == result::success);
                t.assert_equal(attributes, probe.attributes);
                probe.admitted = true;
                for (int dim = 0; dim < 4; ++dim) for (bool strided : {false, true}) {
                    ggml_context_ptr ctx(ggml_init({1024*1024, nullptr, true}));
                    auto * x = ggml_new_tensor_4d(ctx.get(), dtype, 4, 3, 2, 2);
                    auto * y = ggml_new_tensor_4d(ctx.get(), dtype, 4, 3, 2, 2);
                    if (strided) { x = ggml_permute(ctx.get(), x, 1, 0, 2, 3); y = ggml_permute(ctx.get(), y, 1, 0, 2, 3); }
                    auto * output = ggml_concat(ctx.get(), x, y, dim);
                    auto * execution = ggml_new_graph_custom(ctx.get(), 16, false);
                    ggml_build_forward_expand(execution, output);
                    ggml_backend_buffer_ptr storage(ggml_backend_alloc_ctx_tensors(ctx.get(), backend.get()));
                    if (!t.assert_true(bool(storage))) return;
                    std::vector<uint8_t> left(ggml_nbytes(x), 0x12), right(ggml_nbytes(y), 0x34);
                    ggml_backend_tensor_set(x, left.data(), 0, left.size());
                    ggml_backend_tensor_set(y, right.data(), 0, right.size());
                    if (!t.assert_true(ggml_backend_graph_compute(backend.get(), execution) == GGML_STATUS_SUCCESS)) return;
                    std::vector<uint8_t> actual(ggml_nbytes(output)), expected(actual.size());
                    ggml_backend_tensor_get(output, actual.data(), 0, actual.size());
                    const auto element = ggml_type_size(dtype);
                    int64_t stride = 1;
                    for (int d = 0; d < dim; ++d) stride *= output->ne[d];
                    for (size_t byte = 0; byte < expected.size(); ++byte)
                        expected[byte] = (int64_t(byte/element)/stride)%output->ne[dim] < x->ne[dim] ? 0x12 : 0x34;
                    t.assert_true(actual == expected);
                }
                probe.admitted = false;
            }
            t.assert_equal(size_t(0), probe.late);
        });
        return t.summary();
    }
    t.test(vector ? "mmvq_preflight_loads_tail_kernels_and_preserves_retry_after_oom" :
                   "mmq_preflight_loads_tail_kernels_and_preserves_retry_after_oom", [&](testing & t) {
        ggml_context_ptr metadata(ggml_init({1024*1024, nullptr, true}));
        auto * a = ggml_new_tensor_2d(metadata.get(), type, 256, 128);
        auto * b = ggml_new_tensor_2d(metadata.get(), GGML_TYPE_F32, 256, 256);
        auto * output = ggml_mul_mat(metadata.get(), a, b);
        auto * graph = ggml_new_graph_custom(metadata.get(), 16, false);
        ggml_build_forward_expand(graph, output);
        ggml_backend_operator_phase_workspace layout;
        kernel_probe probe;
        if (vector) { probe.fail_at = 0; probe.fail_attribute = 2; }
        else if (argc == 2) probe.fail_at = std::stoul(argv[1]);
        t.assert_true(query(backend.get(), graph, &layout) == result::failed);
        if (vector) t.assert_equal(probe.fail_attribute, probe.attributes);
        else t.assert_equal(probe.fail_at, probe.calls);
        probe.fail_at = 0;
        probe.fail_attribute = 0;
        if (!t.assert_true(query(backend.get(), graph, &layout) == result::success)) return;
        t.assert_true(!probe.prepared.empty());
        const auto calls = probe.calls;
        t.assert_true(query(backend.get(), graph, &layout) == result::success);
        t.assert_equal(calls, probe.calls);
        probe.admitted = true;
        const std::vector<int> widths = vector ? std::vector<int>{1, 2, 3, 4, 5, 6, 7, 8} :
            std::vector<int>{16, 32, 48, 64, 80, 96, 112, 128, 144, 160, 176, 192, 208, 216, 224, 240, 248, 256};
        for (int rows : {128, 129}) for (int columns : widths) for (bool fused : {false, true}) {
            if (fused && (!vector || columns != 1)) continue;
            ggml_context_ptr ctx(ggml_init({1024*1024, nullptr, true}));
            auto * weight = ggml_new_tensor_2d(ctx.get(), type, 256, rows);
            auto * input = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, 256, columns);
            auto * product = ggml_mul_mat(ctx.get(), weight, input);
            if (fused) product = ggml_add(ctx.get(), product, ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, rows, 1));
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
        probe.admitted = false;
        using get_name = cudaError_t (*)(const char **, const void *);
        const auto name = reinterpret_cast<get_name>(dlsym(RTLD_NEXT, "cudaFuncGetName"));
        for (const auto * function : probe.late_functions) {
            const char * text = nullptr;
            if (name && name(&text, function) == cudaSuccess) std::fprintf(stderr, "Late CUDA kernel initialization: %s\n", text);
        }
        t.assert_equal(size_t(0), probe.late);
    });
    return t.summary();
}
