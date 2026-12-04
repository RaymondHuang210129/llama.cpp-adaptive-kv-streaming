#include "../src/llama-kv-stream-aggregate.h"
#include "testing.h"
#include <algorithm>
#include <array>
#include <climits>
#include <cstring>
#include "ggml-cpp.h"

static llama_kv_stream_policy_config config(uint32_t pages,uint32_t layers) {
    llama_kv_stream_policy_config c;
    c.shape={GGML_TYPE_Q8_0,GGML_TYPE_Q4_0,256,256,4,256,128};
    c.capabilities={{GGML_TYPE_Q8_0,true,true,true,true},{GGML_TYPE_Q4_0,true,true,true,true},true,true};
    c.pool_bytes=size_t(pages)*425984;c.layers=layers;return c;
}
int main() {
    testing t;
    const auto streamed=[](const llama_kv_stream_aggregate_layout & layout) {
        std::pair<size_t,size_t> result;
        for (size_t layer=0;layer<layout.owners.front().size();++layer) {
            size_t pages=0;
            for (const auto & owner:layout.owners) pages+=owner[layer].streamed_pages;
            result.first+=pages;result.second=std::max(result.second,pages);
        }
        return result;
    };
    t.test("concentrated_decode_preserves_prefetch_headroom_without_more_KV_bytes",[&](testing & t) {
        for (uint32_t active:{545u,546u}) for (size_t requests:{1u,2u,3u,4u}) {
            auto c=config(4636,16);c.initial_ring_slots=316;c.fixed_ring=true;
            llama_kv_stream_policy_state state;
            if (!t.assert_true(llama_kv_stream_policy_initialize(c,state).status==llama_kv_stream_policy_status::success)) return;
            state.decode_active_pages=active;
            std::vector<size_t> tokens(requests,8192);tokens.back()=size_t(active)*256-(requests-1)*8192;
            llama_kv_stream_aggregate_layout before,after;
            if (!t.assert_true(llama_kv_stream_aggregate_layout_make(c,state,{16},tokens,before))) return;
            const auto old=streamed(before);const auto budget=state.budget.pool_bytes;
            t.assert_true("the concentrated wave consumes almost the complete ring",old.second+2>=state.ring_slots);
            if (!t.assert_true(llama_kv_stream_aggregate_prefetch_layout(c,state,{16},tokens,after))) return;
            const auto next=streamed(after);
            t.assert_equal("placement preserves total streamed KV pages",old.first,next.first);
            t.assert_equal(budget,state.budget.pool_bytes);
            t.assert_equal(316u,state.ring_slots);t.assert_equal(270u,state.resident_pages_per_layer);
            t.assert_true("actual streamed waves retain requested overlap headroom",double(next.second)*c.overlap_ratio<=state.ring_slots);
            t.assert_true("deadline placement uses the existing uniform layout",state.spread_streaming);
            llama_kv_stream_aggregate_layout repeated;
            if (!t.assert_true(llama_kv_stream_aggregate_prefetch_layout(c,state,{16},tokens,repeated))) return;
            for (size_t owner=0;owner<after.owners.size();++owner) for (size_t layer=0;layer<16;++layer) {
                t.assert_equal(after.owners[owner][layer].offset,repeated.owners[owner][layer].offset);
                t.assert_equal(after.owners[owner][layer].capacity_pages,repeated.owners[owner][layer].capacity_pages);
            }
            llama_kv_stream_policy_decision grown;
            if (!t.assert_true(llama_kv_stream_policy_step(c,state,{size_t(active+1)*256,8,{},false},grown).status==
                    llama_kv_stream_policy_status::success)) return;
            tokens.back()+=256;
            if (!t.assert_true(llama_kv_stream_aggregate_prefetch_layout(c,grown.next,{16},tokens,repeated))) return;
            t.assert_true(grown.next.spread_streaming);
            for (size_t owner=0;owner<after.owners.size();++owner) for (size_t layer=0;layer<16;++layer) {
                t.assert_equal(after.owners[owner][layer].offset,repeated.owners[owner][layer].offset);
                t.assert_equal(after.owners[owner][layer].capacity_pages,repeated.owners[owner][layer].capacity_pages);
            }
        }
    });
    t.test("prefetch_placement_retains_safe_concentration_and_impossible_budgets",[&](testing & t) {
        for (uint32_t ring:{200u,500u}) {
            auto c=config(4636,16);c.initial_ring_slots=ring;c.fixed_ring=true;
            llama_kv_stream_policy_state state;
            if (!t.assert_true(llama_kv_stream_policy_initialize(c,state).status==llama_kv_stream_policy_status::success)) return;
            state.decode_active_pages=545;
            llama_kv_stream_aggregate_layout before,after;
            if (!t.assert_true(llama_kv_stream_aggregate_layout_make(c,state,{16},{545*256},before) &&
                    llama_kv_stream_aggregate_prefetch_layout(c,state,{16},{545*256},after))) return;
            t.assert_true(!state.spread_streaming);
            t.assert_true(streamed(before)==streamed(after));
            for (size_t layer=0;layer<16;++layer) t.assert_equal(before.owners[0][layer].offset,after.owners[0][layer].offset);
        }
    });
    t.test("resident_moves_preserve_snapshot_bytes_with_bounded_overlap_scratch",[](testing & t) {
        ggml_backend_ptr backend(ggml_backend_cpu_init());
        ggml_backend_buffer_ptr pool(ggml_backend_buft_alloc_buffer(ggml_backend_cpu_buffer_type(),512));
        ggml_backend_buffer_ptr scratch(ggml_backend_buft_alloc_buffer(ggml_backend_cpu_buffer_type(),7));
        for (auto moves:std::vector<std::vector<llama_kv_stream_resident_move>>{
                {{13,19,80},{110,120,97},{300,315,100}},
                {{19,13,80},{120,110,97},{315,300,100}},
                {{20,10,40},{80,80,20},{140,160,70}},
                {{140,160,70},{20,10,40},{80,80,20}}}) {
            auto * bytes=static_cast<uint8_t *>(ggml_backend_buffer_get_base(pool.get()));
            for (size_t i=0;i<512;++i) bytes[i]=uint8_t(i*17+3);
            const std::vector<uint8_t> before(bytes,bytes+512);auto expected=before;
            for (const auto & move:moves) std::memcpy(expected.data()+move.destination,before.data()+move.source,move.bytes);
            t.assert_true(llama_kv_stream_resident_moves_apply(backend.get(),pool.get(),scratch.get(),moves));
            t.assert_true(!std::memcmp(bytes,expected.data(),expected.size()));
        }
        auto * bytes=static_cast<uint8_t *>(ggml_backend_buffer_get_base(pool.get()));
        const std::vector<uint8_t> before(bytes,bytes+512);
        for (auto moves:std::vector<std::vector<llama_kv_stream_resident_move>>{
                {{0,1,0}},{{SIZE_MAX,0,2}},{{1,SIZE_MAX,2}},{{0,0,513}},
                {{0,40,20},{10,60,20}},{{0,40,20},{30,50,20}},{{0,80,20},{30,10,20}}}) {
            t.assert_true(!llama_kv_stream_resident_moves_apply(backend.get(),pool.get(),scratch.get(),moves));
            t.assert_true(!std::memcmp(bytes,before.data(),before.size()));
        }
        t.assert_true(!llama_kv_stream_resident_moves_apply(backend.get(),pool.get(),pool.get(),{{0,1,10}}));
        t.assert_true(!std::memcmp(bytes,before.data(),before.size()));
    });
    t.test("resident_relocation_preserves_request_and_role_slices",[](testing & t) {
        ggml_backend_ptr backend(ggml_backend_cpu_init());
        auto c=config(64,3);c.shape.head_dim_k=c.shape.head_dim_v=32;c.shape.heads=1;
        ggml_kv_stream_layout tile;
        if (!t.assert_true(ggml_kv_stream_layout_make(c.shape,256,tile).status==ggml_kv_stream_status::success)) return;
        c.pool_bytes=64*tile.bytes;
        ggml_backend_buffer_ptr pool(ggml_backend_buft_alloc_buffer(ggml_backend_cpu_buffer_type(),c.pool_bytes));
        ggml_backend_buffer_ptr scratch(ggml_backend_buft_alloc_buffer(ggml_backend_cpu_buffer_type(),tile.bytes));
        for (auto roles:{std::vector<uint32_t>{3},{2,1}}) for (size_t requests:{1u,3u,4u})
                for (size_t next_pages:{9u,11u}) for (bool reselection:{false,true}) {
            std::vector<size_t> old_tokens,new_tokens;
            for (size_t request=0;request<requests;++request) for (size_t role=0;role<roles.size();++role) {
                old_tokens.push_back((3+request*2)*256+1-role);
                new_tokens.push_back(reselection && request+1<requests ? 0 : old_tokens.back()+256);
            }
            llama_kv_stream_policy_state old,next;
            if (!t.assert_true(llama_kv_stream_policy_initialize(c,old).status==llama_kv_stream_policy_status::success)) return;
            old.resident_pages_per_layer=10;old.ring_slots=34;next=old;
            next.resident_pages_per_layer=uint32_t(next_pages);next.ring_slots=64-uint32_t(next_pages)*3;
            llama_kv_stream_aggregate_layout a,z;
            if (!t.assert_true(llama_kv_stream_aggregate_layout_make(c,old,roles,old_tokens,a) &&
                    llama_kv_stream_aggregate_layout_make(c,next,roles,new_tokens,z))) return;
            std::vector<llama_kv_stream_resident_move> moves;
            for (size_t owner=0;owner<old_tokens.size();++owner) for (size_t layer=0;layer<a.owners[owner].size();++layer) {
                const auto & from=a.owners[owner][layer];const auto & to=z.owners[owner][layer];
                const size_t retained=std::min({old_tokens[owner],new_tokens[owner],from.planes.tokens,to.planes.tokens});
                if (!retained) continue;
                moves.push_back({from.offset,to.offset,retained*from.planes.k_token_bytes});
                moves.push_back({from.offset+from.planes.v_offset,to.offset+to.planes.v_offset,retained*from.planes.v_token_bytes});
            }
            auto * bytes=static_cast<uint8_t *>(ggml_backend_buffer_get_base(pool.get()));
            for (size_t i=0;i<c.pool_bytes;++i) bytes[i]=uint8_t((i*17+3)^(i>>8)^(i>>16));
            const std::vector<uint8_t> before(bytes,bytes+c.pool_bytes);auto expected=before;
            for (const auto & move:moves) std::memcpy(expected.data()+move.destination,before.data()+move.source,move.bytes);
            if (!t.assert_true(llama_kv_stream_resident_moves_apply(backend.get(),pool.get(),scratch.get(),moves))) return;
            t.assert_true(!std::memcmp(bytes,expected.data(),expected.size()));
        }
    });
    t.test("resident_role_survives_deadline_spreading_without_more_memory",[](testing & t) {
        auto c=config(4870,17);llama_kv_stream_policy_state state;
        if (!t.assert_true(llama_kv_stream_policy_initialize(c,state).status==llama_kv_stream_policy_status::success)) return;
        state.resident_pages_per_layer=269;state.ring_slots=297;state.decode_active_pages=514;state.spread_streaming=true;
        llama_kv_stream_aggregate_layout first;
        for (auto tokens : {std::vector<size_t>{131584,131584},{65792,65792,65792,65792}}) {
            llama_kv_stream_aggregate_layout layout;
            if (!t.assert_true(llama_kv_stream_aggregate_layout_make(c,state,{16,1},tokens,layout,{1}))) return;
            t.assert_equal(514u,layout.storage.layers.back().capacity_pages);
            size_t pages=state.ring_slots,offset=layout.storage.ring.bytes;
            for (size_t layer=0;layer<layout.storage.layers.size();++layer) {
                const auto & part=layout.storage.layers[layer];pages+=part.capacity_pages;
                t.assert_equal(offset,part.offset);offset+=part.planes.bytes;
                if (layer<16) t.assert_true(state.ring_slots>=part.streamed_pages);
            }
            t.assert_equal(size_t(state.budget.pages),pages);t.assert_equal(layout.storage.conversion_offset,offset);
            for (size_t owner=1;owner<tokens.size();owner+=2) t.assert_equal(0u,layout.owners[owner][0].streamed_pages);
            if (!first.storage.layers.empty()) for (size_t layer=0;layer<17;++layer) {
                t.assert_equal(first.storage.layers[layer].capacity_pages,layout.storage.layers[layer].capacity_pages);
                t.assert_equal(first.storage.layers[layer].offset,layout.storage.layers[layer].offset);
            }
            first=std::move(layout);
        }
        t.assert_equal(269u,state.resident_pages_per_layer);t.assert_equal(297u,state.ring_slots);
    });
    t.test("infeasible_role_preference_preserves_the_generic_layout",[](testing & t) {
        auto c=config(64,17);llama_kv_stream_policy_state state;
        if (!t.assert_true(llama_kv_stream_policy_initialize(c,state).status==llama_kv_stream_policy_status::success)) return;
        state.decode_active_pages=514;state.spread_streaming=true;
        llama_kv_stream_aggregate_layout plain,preferred;
        if (!t.assert_true(llama_kv_stream_aggregate_layout_make(c,state,{16,1},{131584,131584},plain) &&
                llama_kv_stream_aggregate_layout_make(c,state,{16,1},{131584,131584},preferred,{1}))) return;
        for (size_t layer=0;layer<17;++layer) t.assert_equal(plain.storage.layers[layer].capacity_pages,preferred.storage.layers[layer].capacity_pages);
        preferred.requirements.active_tokens=73;
        t.assert_true(!llama_kv_stream_aggregate_layout_make(c,state,{16,1},{131584,131584},preferred,{2}));
        t.assert_true(!llama_kv_stream_aggregate_layout_make(c,state,{16,1},{131584,131584},preferred,{1,1}));
        t.assert_equal(size_t(73),preferred.requirements.active_tokens);
    });
    t.test("role_preferences_can_spend_the_remaining_quota_on_one_cache",[](testing & t) {
        auto c=config(39,3);llama_kv_stream_policy_state state;
        if (!t.assert_true(llama_kv_stream_policy_initialize(c,state).status==llama_kv_stream_policy_status::success)) return;
        state.resident_pages_per_layer=6;state.ring_slots=21;state.decode_active_pages=18;state.spread_streaming=true;
        llama_kv_stream_aggregate_layout layout;
        if (!t.assert_true(llama_kv_stream_aggregate_layout_make(c,state,{2,1},{4608,4608},layout,{1}))) return;
        t.assert_equal(0u,layout.storage.layers[0].capacity_pages);t.assert_equal(0u,layout.storage.layers[1].capacity_pages);
        t.assert_equal(18u,layout.storage.layers[2].capacity_pages);t.assert_equal(size_t(0),layout.owners[0][0].planes.bytes);
        t.assert_equal(layout.storage.conversion_offset,layout.storage.ring.bytes+layout.storage.layers[2].planes.bytes);
    });
    t.test("request_decomposition_is_absent_from_scalar_policy",[](testing & t) {
        auto c=config(4381,16);llama_kv_stream_policy_state initial;
        if (!t.assert_true(llama_kv_stream_policy_initialize(c,initial).status==llama_kv_stream_policy_status::success)) return;
        for (auto tokens : {std::vector<size_t>{65536,65536},{131072},{256,130816},{0,131072}}) {
            llama_kv_stream_aggregate_requirements demand;
            if (!t.assert_true(llama_kv_stream_aggregate_requirements_make({16},tokens,demand))) return;
            t.assert_equal(size_t(131072),demand.active_tokens);
            llama_kv_stream_policy_decision decision;
            if (!t.assert_true(llama_kv_stream_policy_step(c,initial,{demand.active_tokens,8,{},false},decision).status==llama_kv_stream_policy_status::success)) return;
            t.assert_equal(256u,decision.next.resident_pages_per_layer);t.assert_equal(285u,decision.next.ring_slots);
            t.assert_equal(16u,decision.next.budget.layers);
        }
    });
    t.test("role_extents_share_layer_count_and_account_for_partial_pages",[](testing & t) {
        llama_kv_stream_aggregate_requirements demand;
        if (!t.assert_true(llama_kv_stream_aggregate_requirements_make({16,1},{65537,65536,65537,65539},demand))) return;
        t.assert_equal(size_t(514*256),demand.active_tokens);
        t.assert_true(demand.owner_pages==std::vector<size_t>({257,256,257,257}));
        t.assert_true(demand.owner_first==std::vector<size_t>({0,0,257*256,256*256}));
        t.assert_true(demand.role_tokens==std::vector<size_t>({514*256,513*256}));
    });
    t.test("resident_slices_cover_scalar_planes_without_overlap",[](testing & t) {
        for (auto roles : {std::vector<uint32_t>{16},{16,1}}) for (auto tokens : {
                std::vector<size_t>{65537,65537}, {1024,98304}}) {
            std::vector<size_t> owners;
            for (auto token : tokens) for (size_t role=0;role<roles.size();++role) owners.push_back(token-role);
            const uint32_t layers=roles.size()==1 ? 16 : 17;
            auto c=config(4381,layers);llama_kv_stream_policy_state initial;llama_kv_stream_policy_decision decision;
            llama_kv_stream_aggregate_requirements demand;llama_kv_stream_aggregate_layout layout;
            if (!t.assert_true(llama_kv_stream_aggregate_requirements_make(roles,owners,demand) &&
                    llama_kv_stream_policy_initialize(c,initial).status==llama_kv_stream_policy_status::success &&
                    llama_kv_stream_policy_step(c,initial,{demand.active_tokens,8,{},false},decision).status==llama_kv_stream_policy_status::success &&
                    llama_kv_stream_aggregate_layout_make(c,decision.next,roles,owners,layout))) return;
            t.assert_equal(size_t(layers),layout.storage.layers.size());
            size_t global=0;
            for (size_t role=0;role<roles.size();++role) for (size_t layer=0;layer<roles[role];++layer,++global) {
                const auto & plane=layout.storage.layers[global];size_t pages=0;
                for (size_t request=0;request<tokens.size();++request) {
                    const auto & part=layout.owners[request*roles.size()+role][layer];
                    t.assert_equal(plane.offset+pages*plane.planes.k_token_bytes*256,part.offset);
                    t.assert_equal(plane.offset+plane.planes.v_offset+pages*plane.planes.v_token_bytes*256,part.offset+part.planes.v_offset);
                    t.assert_true(part.offset>=layout.storage.ring.bytes && part.offset+part.planes.k_bytes<=plane.offset+plane.planes.k_bytes);
                    t.assert_true(part.offset+part.planes.v_offset+part.planes.v_bytes<=plane.offset+plane.planes.v_offset+plane.planes.v_bytes);
                    pages+=part.capacity_pages;
                }
                t.assert_equal(size_t(plane.capacity_pages),pages);
            }
        }
    });
    t.test("single_owner_layout_is_the_original_serial_layout",[](testing & t) {
        auto c=config(4914,16);llama_kv_stream_policy_state initial;llama_kv_stream_policy_decision decision;
        if (!t.assert_true(llama_kv_stream_policy_initialize(c,initial).status==llama_kv_stream_policy_status::success &&
                llama_kv_stream_policy_step(c,initial,{130568,8,{},false},decision).status==llama_kv_stream_policy_status::success)) return;
        llama_kv_stream_aggregate_layout layout;
        if (!t.assert_true(llama_kv_stream_aggregate_layout_make(c,decision.next,{16},{130568},layout))) return;
        for (size_t layer=0;layer<16;++layer) {
            const auto & a=layout.storage.layers[layer];const auto & b=layout.owners[0][layer];
            t.assert_equal(a.offset,b.offset);t.assert_equal(a.capacity_pages,b.capacity_pages);
            t.assert_equal(a.planes.v_offset,b.planes.v_offset);t.assert_equal(a.planes.bytes,b.planes.bytes);
        }
    });
    t.test("malformed_extents_preserve_output",[](testing & t) {
        llama_kv_stream_aggregate_requirements demand;demand.active_tokens=73;
        t.assert_true(!llama_kv_stream_aggregate_requirements_make({}, {1},demand));
        t.assert_true(!llama_kv_stream_aggregate_requirements_make({16,0},{1,1},demand));
        t.assert_true(!llama_kv_stream_aggregate_requirements_make({16,1},{1},demand));
        t.assert_true(!llama_kv_stream_aggregate_requirements_make({16},{SIZE_MAX},demand));
        t.assert_equal(size_t(73),demand.active_tokens);
    });
    return t.summary();
}
