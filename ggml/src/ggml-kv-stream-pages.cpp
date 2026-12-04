#include "ggml-kv-stream-pages.h"
#include "ggml-kv-stream-page-device.h"

#include <atomic>
#include <limits>
#include <memory>
#include <new>
#include <stdexcept>
#include <vector>

struct ggml_kv_stream_page_plan {
    std::atomic<uint32_t> references{1};
    ggml_kv_stream_span_plan_t backing = nullptr;
    ggml_kv_stream_shape shape;
    std::vector<ggml_kv_stream_span> pages;
    std::vector<ggml_kv_stream_device_page> device_pages;
    std::vector<uint32_t> rows;
    size_t first = 0, native_tokens = 0, query_tokens = 0;
    uint64_t generation = 0;

    ~ggml_kv_stream_page_plan() { ggml_kv_stream_span_plan_free(backing); }
};

ggml_kv_stream_result ggml_kv_stream_page_plan_make(
        const ggml_kv_stream_shape & shape, const ggml_kv_stream_page_source * pages, size_t count,
        const uint32_t * rows, size_t row_count, size_t first, size_t native_tokens,
        size_t query_tokens, uint64_t generation, ggml_kv_stream_page_plan_t & output) {
    using status = ggml_kv_stream_status;
    if (output || !pages || !count || !rows || !row_count) return {status::invalid_span};
    if (native_tokens > INT32_MAX || count > UINT32_MAX/256 || row_count > SIZE_MAX/sizeof(uint32_t) ||
            count > SIZE_MAX/sizeof(ggml_kv_stream_span_source)) return {status::overflow};
    if (shape.page_tokens != 256 || !generation || !query_tokens || query_tokens > native_tokens ||
            first > native_tokens || row_count > native_tokens-first) return {status::invalid_shape};
    for (size_t i = 0; i < count; ++i) {
        if (!pages[i].tokens || pages[i].tokens > 256) return {status::invalid_span};
    }
    for (size_t i = 0; i < row_count; ++i) {
        const uint32_t reference = rows[i];
        if (reference == GGML_KV_STREAM_ZERO_ROW) continue;
        if ((reference >> 8) >= count || (reference & 255) >= pages[reference >> 8].tokens) return {status::invalid_span};
    }
    try {
        std::vector<ggml_kv_stream_span_source> sources;
        sources.reserve(count);
        size_t canonical_tokens = 0;
        for (size_t i = 0; i < count; ++i) {
            const auto & page = pages[i];
            if (page.tokens > SIZE_MAX-canonical_tokens) return {status::overflow};
            sources.push_back({page.k_lease, page.v_lease, canonical_tokens, page.tokens, page.k_offset, page.v_offset});
            canonical_tokens += page.tokens;
        }
        ggml_kv_stream_span_plan_t backing = nullptr;
        auto result = ggml_kv_stream_span_plan_make(shape, sources.data(), sources.size(), canonical_tokens, 1, backing);
        if (result.status != status::success) return result;
        std::unique_ptr<ggml_kv_stream_span_plan, decltype(&ggml_kv_stream_span_plan_free)> owner(backing, ggml_kv_stream_span_plan_free);
        ggml_kv_stream_span_plan_view source_view;
        if (!ggml_kv_stream_span_plan_get_view(backing, source_view)) return {status::invalid_span};
        ggml_kv_stream_layout layout;
        result = ggml_kv_stream_layout_make(shape, 1, layout);
        if (result.status != status::success) return result;
        if (layout.k_token_bytes > INT64_MAX || layout.v_token_bytes > INT64_MAX ||
                layout.k_row_bytes > INT64_MAX || layout.v_row_bytes > INT64_MAX) return {status::overflow};
        auto next = std::make_unique<ggml_kv_stream_page_plan>();
        next->shape = shape;
        next->pages.assign(source_view.spans, source_view.spans+source_view.count);
        next->device_pages.reserve(count);
        for (auto & page : next->pages) {
            const auto k_base = uintptr_t(ggml_backend_buffer_get_base(page.k_buffer));
            const auto v_base = uintptr_t(ggml_backend_buffer_get_base(page.v_buffer));
            if (!k_base || !v_base) return {status::invalid_buffer};
            if (page.k_offset > UINTPTR_MAX-k_base || page.v_offset > UINTPTR_MAX-v_base ||
                    page.tokens > (UINTPTR_MAX-k_base-page.k_offset)/layout.k_token_bytes ||
                    page.tokens > (UINTPTR_MAX-v_base-page.v_offset)/layout.v_token_bytes) return {status::overflow};
            next->device_pages.push_back({reinterpret_cast<const char *>(k_base+page.k_offset),
                reinterpret_cast<const char *>(v_base+page.v_offset),int64_t(layout.k_token_bytes),int64_t(layout.v_token_bytes),
                int64_t(layout.k_row_bytes),int64_t(layout.v_row_bytes),uint32_t(page.tokens),GGML_KV_STREAM_PAGE_VALID,generation});
            page.token_begin = 0;
        }
        next->rows.assign(rows, rows+row_count);
        next->first = first;
        next->native_tokens = native_tokens;
        next->query_tokens = query_tokens;
        next->generation = generation;
        next->backing = owner.release();
        output = next.release();
        return {};
    } catch (const std::bad_alloc &) {
        return {status::allocation_failed};
    } catch (const std::length_error &) {
        return {status::overflow};
    }
}

ggml_kv_stream_page_plan_t ggml_kv_stream_page_plan_retain(ggml_kv_stream_page_plan_t plan) {
    if (!plan) return nullptr;
    auto count = plan->references.load(std::memory_order_relaxed);
    do {
        GGML_ASSERT(count && count < std::numeric_limits<uint32_t>::max());
    } while (!plan->references.compare_exchange_weak(count, count+1, std::memory_order_relaxed, std::memory_order_relaxed));
    return plan;
}

void ggml_kv_stream_page_plan_free(ggml_kv_stream_page_plan_t plan) {
    if (!plan) return;
    const auto count = plan->references.fetch_sub(1, std::memory_order_acq_rel);
    GGML_ASSERT(count);
    if (count == 1) delete plan;
}

bool ggml_kv_stream_page_plan_get_view(
        ggml_kv_stream_page_plan_t plan, uint64_t generation, ggml_kv_stream_page_plan_view & output) {
    if (!plan || plan->generation != generation) return false;
    ggml_kv_stream_page_plan_view next;
    next.shape = plan->shape;
    next.pages = plan->pages.data();
    next.device_pages = plan->device_pages.data();
    next.count = plan->pages.size();
    next.rows = plan->rows.data();
    next.row_count = plan->rows.size();
    next.first = plan->first;
    next.native_tokens = plan->native_tokens;
    next.query_tokens = plan->query_tokens;
    next.generation = plan->generation;
    output = next;
    return true;
}

const ggml_kv_stream_page_ops * ggml_kv_stream_page_ops_query(ggml_backend_t backend) {
    if (!backend) return nullptr;
    auto * device = ggml_backend_get_device(backend);
    if (!device) return nullptr;
    auto * registry = ggml_backend_dev_backend_reg(device);
    if (!registry) return nullptr;
    const auto get = reinterpret_cast<ggml_kv_stream_page_ops_get>(
        ggml_backend_reg_get_proc_address(registry, "ggml_backend_kv_stream_page_ops"));
    const auto * ops = get ? get() : nullptr;
    return ops && ops->version == 1 && ops->prepare && ops->supports && ops->execute ? ops : nullptr;
}
