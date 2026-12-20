#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "ggml.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <initializer_list>
#include <stdexcept>
#include <utility>
#include <vector>

// Fixed integer inputs make the stock and port binaries consume identical bytes.
static void fill_tensor(ggml_tensor * tensor, uint32_t seed) {
    const size_t count = ggml_nelements(tensor);
    std::vector<float> values(count);
    for (size_t i = 0; i < count; ++i) {
        values[i] = float(int((i*17+seed*13)%257)-128)/256.0f;
    }
    if (tensor->type == GGML_TYPE_F32) {
        ggml_backend_tensor_set(tensor, values.data(), 0, values.size()*sizeof(float));
    } else {
        std::vector<uint8_t> encoded(ggml_nbytes(tensor));
        ggml_quantize_chunk(tensor->type, values.data(), encoded.data(), 0,
                ggml_nrows(tensor), tensor->ne[0], nullptr);
        ggml_backend_tensor_set(tensor, encoded.data(), 0, encoded.size());
    }
}

// Exercise stock allocation and dispatch, including conversion extras beside the output.
static std::vector<float> attention_case(ggml_backend_t backend, ggml_type key, ggml_type value,
        int queries, int tokens, bool strided, int window = 0, int heads = 24, int kv_heads = 4,
        bool token_major = false, int slots = 1, int tail = 0, float scale = 1.0f/16.0f,
        bool require_encoded_swa = false, int window_hint = -1, bool noncausal = false, size_t * allocation_bytes = nullptr) {
    constexpr int dim = 256;
    ggml_context_ptr context(ggml_init({2*1024*1024, nullptr, true}));
    if (!context) throw std::runtime_error("failed to create fixture context");
    auto * q = ggml_new_tensor_3d(context.get(), GGML_TYPE_F32, dim, queries, heads);
    auto * k_base = token_major ? ggml_new_tensor_2d(context.get(), key, dim*(kv_heads+int(strided)), tokens) :
        ggml_new_tensor_3d(context.get(), key, dim, tokens*(strided ? 2 : 1), kv_heads);
    auto * v_base = token_major ? ggml_new_tensor_2d(context.get(), value, dim*(kv_heads+int(strided)), tokens) :
        ggml_new_tensor_3d(context.get(), value, dim, tokens*(strided ? 2 : 1), kv_heads);
    auto * k = token_major ? ggml_view_3d(context.get(), k_base, dim, tokens, kv_heads,
        k_base->nb[1], ggml_row_size(key, dim), 0) :
        strided ? ggml_view_3d(context.get(), k_base, dim, tokens, kv_heads, k_base->nb[1], k_base->nb[2], 0) : k_base;
    auto * v = token_major ? ggml_view_3d(context.get(), v_base, dim, tokens, kv_heads,
        v_base->nb[1], ggml_row_size(value, dim), 0) :
        strided ? ggml_view_3d(context.get(), v_base, dim, tokens, kv_heads, v_base->nb[1], v_base->nb[2], 0) : v_base;
    auto * mask = ggml_new_tensor_2d(context.get(), GGML_TYPE_F16, tokens, queries);
    auto * output = ggml_flash_attn_ext(context.get(), q, k, v, mask, scale, 0.0f, 0.0f);
    ggml_flash_attn_ext_set_n_kv_max(output, window_hint < 0 ? window : window_hint);
    ggml_set_name(output, "stock_attention_output");
    ggml_set_output(output);
    if (!ggml_backend_supports_op(backend, output)) throw std::runtime_error("required attention fixture is unsupported");
    if (allocation_bytes) *allocation_bytes = ggml_backend_buft_get_alloc_size(ggml_backend_get_default_buffer_type(backend), output);
    if (require_encoded_swa && key == GGML_TYPE_Q8_0 && value == GGML_TYPE_Q4_0) {
        const auto buft = ggml_backend_get_default_buffer_type(backend);
        const size_t allocation = ggml_backend_buft_get_alloc_size(buft, output);
        if ((allocation == ggml_nbytes(output)) != (queries <= 16)) {
            throw std::runtime_error("SWA encoded admission must remove conversion storage only for qualified query tiles");
        }
        if (queries == 4 && slots == 1 && !strided) {
            for (int variant = 0; variant < 14; ++variant) {
                auto candidate = *output, changed_k = *k, changed_v = *v;
                candidate.src[1] = &changed_k;
                candidate.src[2] = &changed_v;
                float parameter = 1.0f;
                switch (variant) {
                    case 0: changed_k.type = GGML_TYPE_Q4_0; break;
                    case 1: changed_v.type = GGML_TYPE_Q8_0; break;
                    case 2: changed_k.ne[2] = changed_v.ne[2] = 8; break;
                    case 3: changed_k.nb[1] += 16; break; // Only one plane has padding.
                    case 4: changed_k.nb[1] += 2; break;
                    case 5: changed_v.nb[2] += 2; break;
                    case 6: changed_k.view_offs = 2; break;
                    case 7: ggml_flash_attn_ext_set_n_kv_max(&candidate, 512); break;
                    case 8: candidate.src[3] = nullptr; break;
                    case 9: candidate.src[4] = q; break;
                    case 10: candidate.src[5] = mask; break;
                    case 11:
                        parameter = 1.0f/16.0f;
                        std::memcpy(candidate.op_params, &parameter, sizeof(parameter));
                        break;
                    case 12:
                        std::memcpy(reinterpret_cast<char *>(candidate.op_params)+sizeof(float), &parameter, sizeof(parameter));
                        break;
                    case 13:
                        std::memcpy(reinterpret_cast<char *>(candidate.op_params)+2*sizeof(float), &parameter, sizeof(parameter));
                        break;
                }
                if (ggml_backend_buft_get_alloc_size(buft, &candidate) <= ggml_nbytes(&candidate)) {
                    throw std::runtime_error("unsupported SWA geometry must retain native conversion storage");
                }
            }
        }
    }
    auto * graph = ggml_new_graph(context.get());
    ggml_build_forward_expand(graph, output);
    ggml_backend_buffer_ptr buffer(ggml_backend_alloc_ctx_tensors(context.get(), backend));
    if (!buffer) throw std::runtime_error("failed to allocate fixture tensors");
    using release_fn = void (*)(ggml_backend_t, const void *);
    auto * registry = ggml_backend_dev_backend_reg(ggml_backend_get_device(backend));
    auto release = reinterpret_cast<release_fn>(ggml_backend_reg_get_proc_address(registry, "ggml_backend_cuda_graph_release"));
    struct retirement {
        ggml_backend_t backend;
        const void * key;
        release_fn release;
        ~retirement() { if (release) { ggml_backend_synchronize(backend); release(backend, key); } }
    } captured{backend, ggml_graph_node(graph, 0), release};
    ggml_backend_buffer_clear(buffer.get(), 0);
    fill_tensor(q, 1);
    fill_tensor(k_base, 2);
    fill_tensor(v_base, 3);
    std::vector<ggml_fp16_t> masks(size_t(tokens)*queries);
    for (int query = 0; query < queries; ++query) {
        for (int row = 0; row < tokens; ++row) {
            const int owner = query*slots/queries;
            const int first = owner*tokens/slots, stop = (owner+1)*tokens/slots;
            const int query_first = owner*queries/slots, query_stop = (owner+1)*queries/slots;
            const int end = noncausal ? stop-1-tail : stop-(query_stop-query_first)+(query-query_first)-tail;
            masks[size_t(query)*tokens+row] = ggml_fp32_to_fp16(
                row >= first && row <= end && (!window || row > end-window) ? 0.0f : -INFINITY);
        }
    }
    ggml_backend_tensor_set(mask, masks.data(), 0, masks.size()*sizeof(ggml_fp16_t));
    std::vector<float> result(ggml_nelements(output));
    for (int repeat = 0; repeat < 2; ++repeat) {
        if (ggml_backend_graph_compute(backend, graph) != GGML_STATUS_SUCCESS) throw std::runtime_error("fixture compute failed");
        ggml_backend_synchronize(backend);
        std::vector<float> actual(result.size());
        ggml_backend_tensor_get(output, actual.data(), 0, actual.size()*sizeof(float));
        if (!std::all_of(actual.begin(), actual.end(), [](float x) { return std::isfinite(x); })) {
            throw std::runtime_error("nonfinite attention output");
        }
        if (repeat && std::memcmp(result.data(), actual.data(), result.size()*sizeof(float))) {
            throw std::runtime_error("repeated identical execution changed attention bits");
        }
        result = std::move(actual);
    }
    return result;
}

// Reuse one bounded allocation while logical positions wrap and two views share its rows.
static std::vector<float> swa_lifecycle_case(ggml_backend_t backend, int queries, int alias_queries,
        bool padded, bool noncausal, bool require_encoded) {
    constexpr int dim = 256, heads = 32, kv_heads = 16, tokens = 2048, window = 1024;
    ggml_context_ptr context(ggml_init({2*1024*1024, nullptr, true}));
    if (!context) throw std::runtime_error("failed to create SWA lifecycle context");
    auto * k_base = ggml_new_tensor_2d(context.get(), GGML_TYPE_Q8_0, dim*(kv_heads+int(padded)), tokens+2);
    auto * v_base = ggml_new_tensor_2d(context.get(), GGML_TYPE_Q4_0, dim*(kv_heads+int(padded)), tokens+2);
    auto * k = ggml_view_3d(context.get(), k_base, dim, tokens, kv_heads,
            k_base->nb[1], ggml_row_size(k_base->type, dim), k_base->nb[1]);
    auto * v = ggml_view_3d(context.get(), v_base, dim, tokens, kv_heads,
            v_base->nb[1], ggml_row_size(v_base->type, dim), v_base->nb[1]);
    ggml_tensor * outputs[2];
    ggml_tensor * masks[2];
    for (int reader = 0; reader < 2; ++reader) {
        const int count = reader ? alias_queries : queries;
        auto * q = ggml_new_tensor_3d(context.get(), GGML_TYPE_F32, dim, count, heads);
        masks[reader] = ggml_new_tensor_2d(context.get(), GGML_TYPE_F16, tokens, count);
        outputs[reader] = ggml_flash_attn_ext(context.get(), q, k, v, masks[reader], 1.0f, 0.0f, 0.0f);
        ggml_flash_attn_ext_set_n_kv_max(outputs[reader], 0);
        ggml_set_output(outputs[reader]);
        if (!ggml_backend_supports_op(backend, outputs[reader])) throw std::runtime_error("SWA lifecycle unsupported");
        if (require_encoded && count >= 3 && ggml_backend_buft_get_alloc_size(
                ggml_backend_get_default_buffer_type(backend), outputs[reader]) != ggml_nbytes(outputs[reader])) {
            throw std::runtime_error("SWA lifecycle must use direct encoded allocation");
        }
    }
    auto * graph = ggml_new_graph(context.get());
    for (auto * output : outputs) ggml_build_forward_expand(graph, output);
    ggml_backend_buffer_ptr buffer(ggml_backend_alloc_ctx_tensors(context.get(), backend));
    if (!buffer) throw std::runtime_error("failed to allocate SWA lifecycle tensors");
    using release_fn = void (*)(ggml_backend_t, const void *);
    auto * registry = ggml_backend_dev_backend_reg(ggml_backend_get_device(backend));
    auto release = reinterpret_cast<release_fn>(ggml_backend_reg_get_proc_address(registry, "ggml_backend_cuda_graph_release"));
    struct retirement {
        ggml_backend_t backend;
        const void * key;
        release_fn release;
        ~retirement() { if (release) { ggml_backend_synchronize(backend); release(backend, key); } }
    } captured{backend, ggml_graph_node(graph, 0), release};
    ggml_backend_buffer_clear(buffer.get(), 0);
    fill_tensor(outputs[0]->src[0], 11);
    fill_tensor(outputs[1]->src[0], 29);
    const auto compute = [&]() {
        if (ggml_backend_graph_compute(backend, graph) != GGML_STATUS_SUCCESS) throw std::runtime_error("SWA lifecycle compute failed");
        ggml_backend_synchronize(backend);
        std::vector<float> result;
        for (auto * output : outputs) {
            const size_t offset = result.size();
            result.resize(offset+ggml_nelements(output));
            ggml_backend_tensor_get(output, result.data()+offset, 0, ggml_nbytes(output));
        }
        if (!std::all_of(result.begin(), result.end(), [](float x) { return std::isfinite(x); })) {
            throw std::runtime_error("nonfinite SWA lifecycle output");
        }
        return result;
    };
    const auto store = [](ggml_tensor * base, const std::vector<float> & values) {
        std::vector<uint8_t> encoded(ggml_nbytes(base));
        ggml_quantize_chunk(base->type, values.data(), encoded.data(), 0, ggml_nrows(base), base->ne[0], nullptr);
        ggml_backend_tensor_set(base, encoded.data(), 0, encoded.size());
    };
    std::vector<float> snapshots;
    for (int history : {4096, 4097, 4608, 5121, 65536, 65544}) {
        std::vector<float> keys(ggml_nelements(k_base)), values(ggml_nelements(v_base));
        std::vector<int> positions(tokens);
        std::vector<bool> visible(tokens, false);
        for (int row = 0; row < tokens; ++row) {
            positions[row] = history-1-((history-1-row)%tokens);
            const size_t first = size_t(row+1)*k_base->ne[0];
            for (int lane = 0; lane < k_base->ne[0]; ++lane) {
                keys[first+lane] = float(int((uint32_t(positions[row])*31+lane*7)%509)-254)/512.0f;
                values[first+lane] = float(int((uint32_t(positions[row])*43+lane*11)%503)-251)/512.0f;
            }
        }
        for (int reader = 0; reader < 2; ++reader) {
            const int count = reader ? alias_queries : queries;
            std::vector<ggml_fp16_t> mask(size_t(tokens)*count);
            for (int query = 0; query < count; ++query) {
                // The alias reads an older committed frontier, excluding pending appended rows.
                const int end = history-1-(reader ? 37 : 0)-(noncausal ? 0 : count-1-query);
                for (int row = 0; row < tokens; ++row) {
                    const bool live = positions[row] <= end && positions[row] > end-window;
                    mask[size_t(query)*tokens+row] = ggml_fp32_to_fp16(live ? 0.0f : -INFINITY);
                    visible[row] = visible[row] || live;
                }
            }
            ggml_backend_tensor_set(masks[reader], mask.data(), 0, mask.size()*sizeof(ggml_fp16_t));
        }
        store(k_base, keys);
        store(v_base, values);
        const auto expected = compute();
        const auto repeated = compute();
        if (std::memcmp(expected.data(), repeated.data(), expected.size()*sizeof(float))) {
            throw std::runtime_error("SWA lifecycle repeat changed output bits");
        }
        for (int row = 0; row < tokens; ++row) if (!visible[row]) {
            const size_t first = size_t(row+1)*k_base->ne[0];
            std::fill(keys.begin()+first, keys.begin()+first+k_base->ne[0], 2.0f);
            std::fill(values.begin()+first, values.begin()+first+v_base->ne[0], -3.0f);
        }
        store(k_base, keys);
        store(v_base, values);
        const auto poisoned = compute();
        if (std::memcmp(expected.data(), poisoned.data(), expected.size()*sizeof(float))) {
            throw std::runtime_error("invisible wrapped or pruned rows changed SWA output");
        }
        const size_t changed = size_t((history-1)%tokens+1)*v_base->ne[0];
        std::fill(values.begin()+changed, values.begin()+changed+v_base->ne[0], 4.0f);
        store(v_base, values);
        const auto visible_change = compute();
        if (!std::memcmp(expected.data(), visible_change.data(), expected.size()*sizeof(float))) {
            throw std::runtime_error("SWA lifecycle visibility witness failed to observe a live row");
        }
        snapshots.insert(snapshots.end(), expected.begin(), expected.end());
    }
    return snapshots;
}

// Snapshot files are local test artifacts; reject incompatible or truncated records.
template<size_t dimensions>
static void snapshot_case(std::fstream & file, bool writing, const uint32_t (&shape)[dimensions], const std::vector<float> & output) {
    const size_t bytes = output.size()*sizeof(float);
    if (writing) {
        file.write(reinterpret_cast<const char *>(shape), sizeof(shape));
        file.write(reinterpret_cast<const char *>(output.data()), bytes);
        if (!file) throw std::runtime_error("failed to write fixture snapshot");
        return;
    }
    uint32_t expected_shape[dimensions];
    file.read(reinterpret_cast<char *>(expected_shape), sizeof(expected_shape));
    if (!file || std::memcmp(shape, expected_shape, sizeof(shape))) throw std::runtime_error("snapshot shape mismatch or truncation");
    std::vector<float> expected(output.size());
    file.read(reinterpret_cast<char *>(expected.data()), bytes);
    if (!file) throw std::runtime_error("truncated snapshot values");
    size_t mismatches = 0;
    double max_abs = 0.0, squared_error = 0.0, squared_reference = 0.0;
    for (size_t i = 0; i < output.size(); ++i) {
        if (!std::isfinite(expected[i])) throw std::runtime_error("nonfinite snapshot value");
        const double error = double(output[i])-expected[i];
        max_abs = std::max(max_abs, std::abs(error));
        squared_error += error*error;
        squared_reference += double(expected[i])*expected[i];
        mismatches += std::memcmp(&output[i], &expected[i], sizeof(float)) != 0;
    }
    if (mismatches) {
        std::fprintf(stderr, "snapshot drift: mismatches=%zu max_abs=%.9g relative_l2=%.9g\n",
                mismatches, max_abs, std::sqrt(squared_error/std::max(squared_reference, 1e-30)));
        throw std::runtime_error("stock attention output bits changed");
    }
}

int main(int argc, char ** argv) {
    const char * name = "CUDA0";
    const char * path = nullptr;
    bool writing = false;
    bool gemma_swa = false;
    bool require_encoded_swa = false;
    bool swa_lifecycle = false;
    bool swa_formats = false;
    int swa_hint = 1024;
    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--backend") && i+1 < argc) name = argv[++i];
        else if (!std::strcmp(argv[i], "--gemma-swa")) gemma_swa = true;
        else if (!std::strcmp(argv[i], "--gemma-swa-encoded")) gemma_swa = require_encoded_swa = true;
        else if (!std::strcmp(argv[i], "--gemma-swa-lifecycle")) swa_lifecycle = true;
        else if (!std::strcmp(argv[i], "--gemma-swa-native-formats")) swa_formats = true;
        else if (!std::strcmp(argv[i], "--swa-hint") && i+1 < argc &&
                (!std::strcmp(argv[i+1], "0") || !std::strcmp(argv[i+1], "1024"))) {
            swa_hint = !std::strcmp(argv[++i], "0") ? 0 : 1024;
        }
        else if ((!std::strcmp(argv[i], "--write") || !std::strcmp(argv[i], "--compare")) && i+1 < argc && !path) {
            writing = !std::strcmp(argv[i], "--write");
            path = argv[++i];
        } else {
            std::fprintf(stderr, "usage: %s [--backend NAME] [--gemma-swa | --gemma-swa-encoded] [--gemma-swa-lifecycle | --gemma-swa-native-formats] [--swa-hint 0|1024] [--write FILE | --compare FILE]\n", argv[0]);
            return 1;
        }
    }
    ggml_backend_load_all();
    ggml_backend_ptr backend(ggml_backend_init_by_name(name, nullptr));
    if (!backend) { std::fprintf(stderr, "backend %s is unavailable\n", name); return 77; }
    std::fstream snapshot;
    if (path) {
        snapshot.open(path, std::ios::binary | (writing ? std::ios::out | std::ios::trunc : std::ios::in));
        if (!snapshot) { std::fprintf(stderr, "cannot open snapshot %s\n", path); return 1; }
    }
    size_t cases = 0;
    try {
        if (swa_formats) {
            for (const auto & pair : {std::make_pair(GGML_TYPE_Q8_0, GGML_TYPE_Q4_0),
                    std::make_pair(GGML_TYPE_Q8_0, GGML_TYPE_Q8_0), std::make_pair(GGML_TYPE_Q4_0, GGML_TYPE_Q4_0)})
                for (bool strided : {false, true}) {
                    const auto run = [&](int queries, int tokens, int slots, int tail) {
                        size_t allocation = 0;
                        const auto output = attention_case(backend.get(), pair.first, pair.second, queries, tokens,
                                strided, 1024, 32, 16, true, slots, tail, 1.0f, require_encoded_swa, 0, false, &allocation);
                        const uint64_t native_allocation = pair.first == GGML_TYPE_Q8_0 && pair.second == GGML_TYPE_Q4_0 ? 0 : allocation;
                        const uint32_t shape[] = {0x53574630, uint32_t(pair.first), uint32_t(pair.second), uint32_t(queries),
                            uint32_t(tokens), uint32_t(strided), uint32_t(slots), uint32_t(tail), 32, 16, 0x3f800000,
                            uint32_t(native_allocation), uint32_t(native_allocation>>32)};
                        if (path) snapshot_case(snapshot, writing, shape, output);
                        std::printf("Gemma SWA formats %zu: K=%s V=%s queries=%d KV=%d slots=%d tail=%d padded=%d PASS\n",
                            ++cases, ggml_type_name(pair.first), ggml_type_name(pair.second), queries, tokens, slots, tail, int(strided));
                    };
                    for (int queries : {1, 3, 8, 12, 16, 32}) for (int tokens : {512, 4096}) run(queries, tokens, 1, 0);
                    for (int queries : {3, 12}) for (int tail : {1025, 0}) run(queries, 24576, 3, tail);
                }
            if (cases != 96) throw std::runtime_error("incomplete SWA format matrix");
        } else if (swa_lifecycle) {
            for (bool padded : {false, true}) for (bool noncausal : {false, true})
                for (int queries : {4, 8, 12, 16}) for (int alias_queries : {1, 3}) {
                    const auto output = swa_lifecycle_case(backend.get(), queries, alias_queries, padded, noncausal, require_encoded_swa);
                    const uint32_t shape[] = {0x53574c30, 256, 32, 16, 2048, 1024, uint32_t(queries), uint32_t(alias_queries), uint32_t(padded), uint32_t(noncausal), 6};
                    if (path) snapshot_case(snapshot, writing, shape, output);
                    std::printf("Gemma SWA lifecycle %zu: queries=%d alias=%d padded=%d noncausal=%d PASS\n", ++cases, queries, alias_queries, int(padded), int(noncausal));
                }
            if (cases != 32) throw std::runtime_error("incomplete SWA lifecycle matrix");
        } else if (gemma_swa) {
            const auto run = [&](int queries, int tokens, bool strided, int slots, int tail,
                    int window = 1024, bool noncausal = false) {
                const uint32_t shape[] = {256, GGML_TYPE_Q8_0, GGML_TYPE_Q4_0, uint32_t(queries), uint32_t(tokens),
                    uint32_t(strided), uint32_t(window), 32, 16, uint32_t(slots), uint32_t(tail), 0x3f800000};
                const auto output = attention_case(backend.get(), GGML_TYPE_Q8_0, GGML_TYPE_Q4_0,
                    queries, tokens, strided, window, 32, 16, true, slots, tail, 1.0f, require_encoded_swa, swa_hint, noncausal);
                if (path) {
                    if (swa_hint == 1024) snapshot_case(snapshot, writing, shape, output);
                    else {
                        uint32_t unbounded_hint_shape[13] = {noncausal ? 0x5357414eu : 0x53574130u};
                        std::memcpy(unbounded_hint_shape+1, shape, sizeof(shape));
                        snapshot_case(snapshot, writing, unbounded_hint_shape, output);
                    }
                }
                ++cases;
                std::printf("Gemma SWA %zu: queries=%d KV=%d sources=%d tail=%d token_padding=%d window=%d hint=%d noncausal=%d PASS\n",
                    cases, queries, tokens, slots, tail, int(strided), window, swa_hint, int(noncausal));
            };
            for (bool strided : {false, true}) {
                for (int queries : {1, 2, 3, 4, 7, 8, 9, 12, 15, 16, 17, 32}) run(queries, 4096, strided, 1, 0);
                for (int slots : {2, 3, 4}) for (int queries : {slots, 4*slots})
                    for (int tail : {1025, 769, 0}) run(queries, 8192*slots, strided, slots, tail);
                for (int tail : {257, 0}) run(12, 65536, strided, 3, tail);
            }
            if (!swa_hint) for (bool strided : {false, true}) for (int queries : {3, 8, 12, 16})
                for (bool noncausal : {false, true}) run(queries, 4096, strided, 1, 0, 0, noncausal);
            if (cases != (swa_hint ? 64 : 80)) throw std::runtime_error("incomplete Gemma SWA profile matrix");
        } else {
        for (bool quantized : {false, true}) for (bool strided : {false, true}) {
            for (int queries : {1, 2, 3, 4}) for (int tokens : {256, 512, 1024, 8192}) {
                const auto key = quantized ? GGML_TYPE_Q8_0 : GGML_TYPE_F16;
                const auto value = quantized ? GGML_TYPE_Q4_0 : GGML_TYPE_F16;
                const uint32_t shape[7] = {256, uint32_t(key), uint32_t(value), uint32_t(queries), uint32_t(tokens), uint32_t(strided), 0};
                const auto output = attention_case(backend.get(), key, value, queries, tokens, strided);
                if (path) snapshot_case(snapshot, writing, shape, output);
                ++cases;
                std::printf("native attention %zu: TG%d KV=%d K=%s V=%s strided=%d PASS\n",
                        cases, queries, tokens, ggml_type_name(key), ggml_type_name(value), int(strided));
            }
        }
        for (bool strided : {false, true}) for (int queries : {1, 4, 64}) {
            const uint32_t shape[7] = {256, GGML_TYPE_F16, GGML_TYPE_F16, uint32_t(queries), 4096, uint32_t(strided), 512};
            const auto output = attention_case(backend.get(), GGML_TYPE_F16, GGML_TYPE_F16, queries, 4096, strided, 512);
            if (path) snapshot_case(snapshot, writing, shape, output);
            ++cases;
            std::printf("native attention %zu: TG%d KV=4096 sparse_window=512 strided=%d PASS\n", cases, queries, int(strided));
        }
        }
        if (path && !writing && snapshot.peek() != std::char_traits<char>::eof()) throw std::runtime_error("extra snapshot records");
    } catch (const std::exception & error) {
        std::fprintf(stderr, "native attention failed after %zu cases: %s\n", cases, error.what());
        return 1;
    }
    std::printf("native attention control: %zu cases passed\n", cases);
}
