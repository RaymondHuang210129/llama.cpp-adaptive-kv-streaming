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
    explicit storage(size_t bytes = 32768) {
        arena = ggml_backend_memory_arena_new(ggml_backend_cpu_buffer_type(), bytes);
        assert(arena && ggml_backend_memory_arena_begin(arena, GGML_BACKEND_MEMORY_PLAN_NONE));
        assert(ggml_backend_memory_arena_reserve(arena, 1, bytes, 16, GGML_BACKEND_MEMORY_REGION_NONE, nullptr));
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
    {
        const ggml_kv_stream_shape wide{GGML_TYPE_Q8_0,GGML_TYPE_Q4_0,512,512,4,256,128};
        ggml_kv_stream_layout full,tile;
        assert(ggml_kv_stream_layout_make(wide,512,full).status == ggml_kv_stream_status::success);
        assert(ggml_kv_stream_layout_make(wide,256,tile).status == ggml_kv_stream_status::success);
        storage encoded(full.bytes);
        auto * payload=ggml_backend_memory_lease_buffer(encoded.lease);
        ggml_backend_buffer_clear(payload,0x6b);
        const ggml_kv_stream_page_source sources[]{
            {encoded.lease,encoded.lease,256,tile.k_bytes,full.v_offset+tile.v_bytes},
            {encoded.lease,encoded.lease,256,0,full.v_offset}};
        std::vector<uint32_t> native_rows(768,GGML_KV_STREAM_ZERO_ROW);
        native_rows[0]=255;native_rows[256]=255;native_rows[511]=256+17;native_rows[767]=256;
        ggml_kv_stream_page_plan_t wide_plan=nullptr;
        const auto epoch=ggml_backend_memory_lease_generation(encoded.lease);
        assert(ggml_kv_stream_page_plan_make(wide,sources,2,native_rows.data(),native_rows.size(),0,768,12,
            epoch,wide_plan).status == ggml_kv_stream_status::success);
        ggml_kv_stream_page_plan_view wide_view;
        assert(ggml_kv_stream_page_plan_get_view(wide_plan,epoch,wide_view));
        assert(wide_view.shape.head_dim_k == 512 && wide_view.shape.head_dim_v == 512 && wide_view.shape.heads == 4);
        assert(wide_view.row_count == 768 && wide_view.native_tokens == 768 && wide_view.query_tokens == 12);
        assert(std::vector<uint32_t>(wide_view.rows,wide_view.rows+wide_view.row_count) == native_rows);
        const auto * bytes=static_cast<const char *>(ggml_backend_buffer_get_base(payload));
        assert(wide_view.device_pages[0].k == bytes+tile.k_bytes);
        assert(wide_view.device_pages[0].v == bytes+full.v_offset+tile.v_bytes);
        assert(wide_view.device_pages[1].k == bytes && wide_view.device_pages[1].v == bytes+full.v_offset);
        for (size_t page=0;page<2;++page) {
            const auto & descriptor=wide_view.device_pages[page];
            assert(descriptor.k_token_stride == 2176 && descriptor.v_token_stride == 1152);
            assert(descriptor.k_head_stride == 544 && descriptor.v_head_stride == 288);
            assert(descriptor.tokens == 256 && descriptor.generation == epoch);
        }
        assert(static_cast<const unsigned char *>(ggml_backend_buffer_get_base(payload))[0] == 0x6b);
        const auto saved=wide_view;
        assert(!ggml_kv_stream_page_plan_get_view(wide_plan,epoch+1,wide_view));
        assert(wide_view.rows == saved.rows && wide_view.device_pages == saved.device_pages);
        for (size_t index:{size_t(0),size_t(256),size_t(511)}) {
            auto invalid=native_rows;invalid[index]=2*256;
            ggml_kv_stream_page_plan_t bad=nullptr;
            assert(ggml_kv_stream_page_plan_make(wide,sources,2,invalid.data(),invalid.size(),0,768,12,
                epoch,bad).status != ggml_kv_stream_status::success && !bad);
        }
        ggml_kv_stream_page_plan_free(wide_plan);
    }
    std::puts("Page plans: native row identity, bounded ranges, immutable maps, generations and retained leases passed");
}
