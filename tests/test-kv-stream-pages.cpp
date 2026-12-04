#include "ggml-kv-stream-pages.h"
#include "ggml-kv-stream-page-device.h"
#include "ggml-cpu.h"

#undef NDEBUG
#include <cassert>
#include <cstdio>
#include <vector>

struct storage {
    ggml_backend_memory_arena_t arena = nullptr;
    ggml_backend_memory_lease_t lease = nullptr;
    storage() {
        arena = ggml_backend_memory_arena_new(ggml_backend_cpu_buffer_type(), 32768);
        assert(arena && ggml_backend_memory_arena_begin(arena, GGML_BACKEND_MEMORY_PLAN_NONE));
        assert(ggml_backend_memory_arena_reserve(arena, 1, 32768, 16, GGML_BACKEND_MEMORY_REGION_NONE, nullptr));
        assert(ggml_backend_memory_arena_commit(arena));
        lease = ggml_backend_memory_arena_acquire(arena, 1);
        assert(lease);
    }
    ~storage() {
        ggml_backend_memory_lease_free(lease);
        ggml_backend_memory_arena_free(arena);
    }
};

int main() {
    auto * backend = ggml_backend_cpu_init();
    assert(backend && !ggml_kv_stream_page_ops_query(backend) && !ggml_kv_stream_page_ops_query(nullptr));
    ggml_backend_free(backend);
    storage buffers;
    const ggml_kv_stream_shape shape{GGML_TYPE_F16, GGML_TYPE_F16, 32, 32, 1, 256, 16};
    const uint64_t generation = ggml_backend_memory_lease_generation(buffers.lease);
    assert(generation);
    auto * buffer = ggml_backend_memory_lease_buffer(buffers.lease);
    ggml_backend_buffer_clear(buffer, 0x5a);
    std::vector<ggml_kv_stream_page_source> pages(65, {buffers.lease, buffers.lease, 256, 0, 16384});
    pages.back().tokens = 127;
    const std::vector<uint32_t> expected{64*256+126, 0, GGML_KV_STREAM_ZERO_ROW, 17*256+7, 0};
    auto rows = expected;
    ggml_kv_stream_page_plan_t plan = nullptr;
    assert(ggml_kv_stream_page_plan_make(shape, pages.data(), pages.size(), rows.data(), rows.size(),
        256, 768, 3, generation, plan).status == ggml_kv_stream_status::success);
    ggml_kv_stream_page_plan_view view;
    assert(ggml_kv_stream_page_plan_get_view(plan, generation, view));
    assert(view.count == 65 && view.first == 256 && view.native_tokens == 768 && view.query_tokens == 3);
    assert(view.row_count == rows.size() && view.pages[64].tokens == 127 && view.pages[64].token_begin == 0);
    assert(view.device_pages && view.device_pages[64].tokens == 127);
    assert(view.device_pages[64].k == ggml_backend_buffer_get_base(buffer));
    assert(view.device_pages[64].v == static_cast<const char *>(ggml_backend_buffer_get_base(buffer))+16384);
    assert(view.device_pages[64].k_token_stride == 64 && view.device_pages[64].k_head_stride == 64);
    assert(view.device_pages[64].generation == generation && view.device_pages[64].flags == GGML_KV_STREAM_PAGE_VALID);
    assert(std::vector<uint32_t>(view.rows, view.rows+view.row_count) == expected);
    rows[0] = 0;
    assert(view.rows[0] == expected[0]);
    const auto saved_view = view;
    assert(!ggml_kv_stream_page_plan_get_view(plan, generation+1, view));
    assert(view.rows == saved_view.rows && view.pages == saved_view.pages && view.first == saved_view.first);
    assert(static_cast<const unsigned char *>(ggml_backend_buffer_get_base(buffer))[0] == 0x5a);

    for (int kind = 0; kind < 13; ++kind) {
        auto bad_pages = pages;
        auto bad_rows = expected;
        size_t first = 256, total = 768, queries = 3;
        uint64_t epoch = generation;
        if (kind == 0) bad_rows[0] = 65*256;
        if (kind == 1) bad_rows[0] = 64*256+127;
        if (kind == 2) bad_pages[64].tokens = 0;
        if (kind == 3) bad_pages[64].tokens = 257;
        if (kind == 4) bad_pages[64].k_lease = nullptr;
        if (kind == 5) bad_pages[64].v_offset = 32768;
        if (kind == 6) bad_pages[64].k_offset = 1;
        if (kind == 7) first = 766;
        if (kind == 8) total = SIZE_MAX;
        if (kind == 9) queries = 0;
        if (kind == 10) queries = total+1;
        if (kind == 11) epoch = 0;
        if (kind == 12) first = SIZE_MAX;
        ggml_kv_stream_page_plan_t rejected = nullptr;
        assert(ggml_kv_stream_page_plan_make(shape, bad_pages.data(), bad_pages.size(), bad_rows.data(), bad_rows.size(),
            first, total, queries, epoch, rejected).status != ggml_kv_stream_status::success);
        assert(rejected == nullptr);
    }
    auto preserved = plan;
    assert(ggml_kv_stream_page_plan_make(shape, pages.data(), pages.size(), expected.data(), expected.size(),
        256, 768, 3, generation, preserved).status != ggml_kv_stream_status::success && preserved == plan);
    ggml_kv_stream_page_plan_t rejected = nullptr;
    assert(ggml_kv_stream_page_plan_make(shape, nullptr, 0, nullptr, 0, 0, 0, 0,
        generation, rejected).status != ggml_kv_stream_status::success && !rejected);

    auto * retained = ggml_kv_stream_page_plan_retain(plan);
    assert(retained == plan);
    ggml_backend_memory_lease_free(buffers.lease);
    buffers.lease = nullptr;
    assert(ggml_backend_memory_arena_quiesce(buffers.arena));
    assert(ggml_backend_memory_arena_lease_count(buffers.arena) == 1);
    ggml_kv_stream_page_plan_free(plan);
    assert(ggml_backend_memory_arena_lease_count(buffers.arena) == 1);
    assert(ggml_kv_stream_page_plan_get_view(retained, generation, view));
    ggml_kv_stream_page_plan_free(retained);
    assert(ggml_backend_memory_arena_lease_count(buffers.arena) == 0);
    assert(ggml_backend_memory_arena_get_state(buffers.arena) == GGML_BACKEND_MEMORY_ARENA_STATE_QUIESCENT);
    std::puts("Page plans: native row identity, bounded ranges, immutable maps, generations and retained leases passed");
}
