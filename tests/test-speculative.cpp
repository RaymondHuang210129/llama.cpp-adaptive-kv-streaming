#include "speculative.h"
#include "ngram-map.h"
#include "testing.h"

#include <algorithm>
#include <iostream>

static common_params_speculative ngram_params() {
    common_params_speculative params;
    params.types = {COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V};
    params.ngram_map_k4v.size_n = 2;
    params.ngram_map_k4v.size_m = 3;
    params.ngram_map_k4v.min_hits = 1;
    return params;
}

static void draft(common_speculative * spec, const llama_tokens & history, llama_tokens & result) {
    auto & request = common_speculative_get_draft_params(spec, 0);
    request.drafting = true;
    request.n_max = -1;
    request.pos0 = llama_pos(history.size());
    request.id_last = 20;
    request.prompt = &history;
    request.result = &result;
    common_speculative_draft(spec);
}

static llama_tokens continuation(int value, size_t length = 3) {
    llama_tokens result;
    for (size_t i = 0; i < length; ++i) result.push_back(llama_token(30 + 10*i + value));
    return result;
}

static llama_tokens history_for(const std::vector<int> & values, size_t length = 3) {
    llama_tokens result{99};
    for (auto value : values) {
        result.insert(result.end(), {10, 20});
        const auto next = continuation(value, length);
        result.insert(result.end(), next.begin(), next.end());
        result.push_back(99);
    }
    result.insert(result.end(), {98, 10});
    return result;
}

static llama_tokens lookup(common_ngram_map & map, const llama_tokens & history) {
    llama_tokens result;
    common_ngram_map_draft(map, history, 20, result);
    return result;
}

static common_params streamed_dflash_params(int predictions, uint16_t ngram) {
    common_params params;
    params.n_batch = params.n_ubatch = 256;
    params.n_parallel = 1;
    params.fit_params = false;
    params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    params.shared_device_memory_bytes = size_t(1024)*1024*1024;
    params.speculative.types = {COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH, COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V};
    params.speculative.draft.mparams.path = "matching-dflash.gguf";
    params.speculative.draft.n_max = predictions;
    params.speculative.ngram_map_k4v.size_m = ngram;
    return params;
}

int main(int argc, char ** argv) {
    ggml_time_init();
    testing t;
    if (argc == 2) t.set_filter(argv[1]);

    t.test("empty_statistics", [&](testing & t) {
        t.assert_true(common_speculative_get_stats(nullptr).empty());
        t.assert_equal(COMMON_SPECULATIVE_TYPE_NONE, common_speculative_get_last_type(nullptr, 0));
        common_params_speculative params;
        common_speculative_ptr spec(common_speculative_init(params, 1));
        t.assert_true(!spec);
    });

    t.test("ngram_source_and_acceptance_statistics", [&](testing & t) {
        auto params = ngram_params();
        common_speculative_ptr spec(common_speculative_init(params, 1));
        if (!t.assert_true(bool(spec))) return;
        const auto before = common_speculative_get_stats(spec.get());
        if (!t.assert_equal(size_t(1), before.size())) return;
        t.assert_equal(COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V, before[0].type);
        t.assert_equal(size_t(0), before[0].n_call_draft);
        t.assert_equal(COMMON_SPECULATIVE_TYPE_NONE, common_speculative_get_last_type(spec.get(), 0));
        t.assert_equal(COMMON_SPECULATIVE_TYPE_NONE, common_speculative_get_last_type(spec.get(), -1));
        t.assert_equal(COMMON_SPECULATIVE_TYPE_NONE, common_speculative_get_last_type(spec.get(), 1));

        const llama_tokens history{99, 10, 20, 30, 40, 50, 98, 10};
        common_speculative_begin(spec.get(), 0, history);
        llama_tokens result;
        draft(spec.get(), history, result);
        t.assert_true(result == llama_tokens({30, 40, 50}));
        t.assert_equal(COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V, common_speculative_get_last_type(spec.get(), 0));
        auto stats = common_speculative_get_stats(spec.get());
        t.assert_equal(size_t(1), stats[0].n_call_begin);
        t.assert_equal(size_t(1), stats[0].n_call_draft);
        t.assert_equal(size_t(1), stats[0].n_gen_drafts);
        t.assert_equal(size_t(3), stats[0].n_gen_tokens);
        t.assert_equal(size_t(0), stats[0].n_predict);
        t.assert_equal(size_t(0), before[0].n_call_draft);

        common_speculative_accept(spec.get(), 0, 2);
        stats = common_speculative_get_stats(spec.get());
        t.assert_equal(size_t(1), stats[0].n_call_accept);
        t.assert_equal(size_t(1), stats[0].n_acc_drafts);
        t.assert_equal(size_t(2), stats[0].n_acc_tokens);
        t.assert_equal(size_t(0), stats[0].n_predict);
        common_speculative_draft(spec.get());
        t.assert_equal(size_t(1), common_speculative_get_stats(spec.get())[0].n_call_draft);
    });

    t.test("empty_lookup_is_not_a_generated_draft", [&](testing & t) {
        auto params = ngram_params();
        common_speculative_ptr spec(common_speculative_init(params, 1));
        const llama_tokens history{10};
        common_speculative_begin(spec.get(), 0, history);
        llama_tokens result;
        draft(spec.get(), history, result);
        t.assert_true(result.empty());
        const auto stats = common_speculative_get_stats(spec.get());
        t.assert_equal(size_t(1), stats[0].n_call_draft);
        t.assert_equal(size_t(0), stats[0].n_gen_drafts);
        t.assert_equal(size_t(0), stats[0].n_gen_tokens);
        t.assert_equal(COMMON_SPECULATIVE_TYPE_NONE, common_speculative_get_last_type(spec.get(), 0));
    });

    t.test("empty_round_does_not_reuse_previous_source_or_acceptance_feedback", [&](testing & t) {
        auto params=ngram_params();
        common_speculative_ptr spec(common_speculative_init(params,1));
        llama_tokens history{99,10,20,30,40,50,98,10};
        common_speculative_begin(spec.get(),0,history);
        llama_tokens result;
        draft(spec.get(),history,result);
        t.assert_true(result==llama_tokens({30,40,50}));
        common_speculative_accept(spec.get(),0,1);
        history.insert(history.end(),{20,30});
        result.clear();
        auto & request=common_speculative_get_draft_params(spec.get(),0);
        request.drafting=true; request.id_last=77; request.pos0=llama_pos(history.size());
        common_speculative_draft(spec.get());
        t.assert_true(result.empty());
        t.assert_equal(COMMON_SPECULATIVE_TYPE_NONE,common_speculative_get_last_type(spec.get(),0));
        common_speculative_accept(spec.get(),0,0);
        const auto stats=common_speculative_get_stats(spec.get());
        t.assert_equal(size_t(1),stats[0].n_call_accept);
        t.assert_equal(size_t(1),stats[0].n_acc_tokens);
        t.assert_equal(size_t(1),stats[0].n_gen_drafts);
        common_speculative_draft(spec.get());
        t.assert_equal(size_t(2),common_speculative_get_stats(spec.get())[0].n_call_draft);
    });

    t.test("new_round_source_reset_preserves_another_sequence_pending_acceptance", [&](testing & t) {
        auto params=ngram_params();
        common_speculative_ptr spec(common_speculative_init(params,2));
        llama_tokens history[2]={{99,10,20,30,40,50,98,10},{99,10,20,31,41,51,98,10}};
        llama_tokens result[2];
        for (llama_seq_id seq=0;seq<2;++seq) {
            common_speculative_begin(spec.get(),seq,history[seq]);
            auto & request=common_speculative_get_draft_params(spec.get(),seq);
            request.drafting=true; request.n_max=-1; request.pos0=llama_pos(history[seq].size());
            request.id_last=20; request.prompt=&history[seq]; request.result=&result[seq];
        }
        common_speculative_draft(spec.get());
        t.assert_true(result[0]==llama_tokens({30,40,50}));
        t.assert_true(result[1]==llama_tokens({31,41,51}));
        common_speculative_accept(spec.get(),0,1);
        history[0].insert(history[0].end(),{20,30});
        result[0].clear();
        auto & request=common_speculative_get_draft_params(spec.get(),0);
        request.drafting=true; request.id_last=77; request.pos0=llama_pos(history[0].size());
        common_speculative_draft(spec.get());
        t.assert_true(result[0].empty());
        t.assert_equal(COMMON_SPECULATIVE_TYPE_NONE,common_speculative_get_last_type(spec.get(),0));
        t.assert_equal(COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V,common_speculative_get_last_type(spec.get(),1));
        common_speculative_accept(spec.get(),1,2);
        const auto stats=common_speculative_get_stats(spec.get());
        t.assert_equal(size_t(2),stats[0].n_call_accept);
        t.assert_equal(size_t(3),stats[0].n_acc_tokens);
    });

    t.test("begin_retires_previous_supplier_and_acceptance_for_replaced_history", [&](testing & t) {
        const llama_tokens initial{99,10,20,30,40,50,98,10};
        for (const auto & replacement : {initial,llama_tokens{99,10,20,31,41,51,98,10},llama_tokens{10},llama_tokens{}}) {
            auto params=ngram_params();
            common_speculative_ptr spec(common_speculative_init(params,1));
            common_speculative_begin(spec.get(),0,initial);
            llama_tokens result;
            draft(spec.get(),initial,result);
            t.assert_true(result==llama_tokens({30,40,50}));
            const auto before=common_speculative_get_stats(spec.get());
            common_speculative_begin(spec.get(),0,replacement);
            t.assert_equal("new generation has no previous supplier",COMMON_SPECULATIVE_TYPE_NONE,
                common_speculative_get_last_type(spec.get(),0));
            common_speculative_accept(spec.get(),0,0);
            t.assert_equal("reset does not charge an abandoned draft",before[0].n_call_accept,
                common_speculative_get_stats(spec.get())[0].n_call_accept);
            result.clear();
            draft(spec.get(),replacement,result);
            const llama_tokens expected=replacement.size()==initial.size() ?
                llama_tokens(replacement.begin()+3,replacement.begin()+6) : llama_tokens{};
            t.assert_true("map is rebuilt from only the replacement history",result==expected);
        }
    });

    t.test("begin_resets_only_its_sequence_and_rebuilds_acceptance_history", [&](testing & t) {
        auto params=ngram_params();
        common_speculative_ptr spec(common_speculative_init(params,2));
        const llama_tokens history[2]={{99,10,20,30,40,50,98,10},{99,10,20,31,41,51,98,10}};
        llama_tokens result[2];
        for (llama_seq_id seq=0;seq<2;++seq) {
            common_speculative_begin(spec.get(),seq,history[seq]);
            auto & request=common_speculative_get_draft_params(spec.get(),seq);
            request.drafting=true;request.n_max=-1;request.pos0=llama_pos(history[seq].size());
            request.id_last=20;request.prompt=&history[seq];request.result=&result[seq];
        }
        common_speculative_draft(spec.get());
        t.assert_true(result[0]==llama_tokens({30,40,50}) && result[1]==llama_tokens({31,41,51}));
        common_speculative_accept(spec.get(),0,0);
        common_speculative_begin(spec.get(),0,history[0]);
        t.assert_equal(COMMON_SPECULATIVE_TYPE_NONE,common_speculative_get_last_type(spec.get(),0));
        t.assert_equal(COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V,common_speculative_get_last_type(spec.get(),1));
        common_speculative_accept(spec.get(),1,2);
        t.assert_equal(size_t(2),common_speculative_get_stats(spec.get())[0].n_call_accept);
        t.assert_equal(size_t(2),common_speculative_get_stats(spec.get())[0].n_acc_tokens);
        result[0].clear();
        auto & request=common_speculative_get_draft_params(spec.get(),0);
        request.drafting=true;
        common_speculative_draft(spec.get());
        t.assert_true("a new generation does not keep prior zero-accept suppression",result[0]==llama_tokens({30,40,50}));
    });

    t.test("earlier_empty_implementation_allows_ngram", [&](testing & t) {
        auto params = ngram_params();
        params.types.push_back(COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE);
        params.ngram_simple.size_n = 32;
        params.ngram_simple.size_m = 3;
        common_speculative_ptr spec(common_speculative_init(params, 1));
        const llama_tokens history{99, 10, 20, 30, 40, 50, 98, 10};
        common_speculative_begin(spec.get(), 0, history);
        llama_tokens result;
        draft(spec.get(), history, result);
        const auto stats = common_speculative_get_stats(spec.get());
        if (!t.assert_equal(size_t(2), stats.size())) return;
        t.assert_equal(COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE, stats[0].type);
        t.assert_equal(COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V, stats[1].type);
        t.assert_equal(size_t(1), stats[0].n_call_draft);
        t.assert_equal(size_t(0), stats[0].n_gen_drafts);
        t.assert_equal(size_t(1), stats[1].n_call_draft);
        t.assert_equal(size_t(1), stats[1].n_gen_drafts);
        t.assert_equal(COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V, common_speculative_get_last_type(spec.get(), 0));
    });

    t.test("selected_implementation_stops_lower_priority_lookup", [&](testing & t) {
        auto params = ngram_params();
        params.types.push_back(COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K);
        params.ngram_map_k = params.ngram_map_k4v;
        common_speculative_ptr spec(common_speculative_init(params, 1));
        const llama_tokens history{99, 10, 20, 30, 40, 50, 98, 10};
        common_speculative_begin(spec.get(), 0, history);
        llama_tokens result;
        draft(spec.get(), history, result);
        const auto stats = common_speculative_get_stats(spec.get());
        if (!t.assert_equal(size_t(2), stats.size())) return;
        t.assert_equal(COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K, stats[0].type);
        t.assert_equal(size_t(1), stats[0].n_gen_drafts);
        t.assert_equal(COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V, stats[1].type);
        t.assert_equal(size_t(0), stats[1].n_call_draft);
        t.assert_equal(COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K, common_speculative_get_last_type(spec.get(), 0));
    });

    t.test("k4v_emits_selected_continuation_and_attributes_acceptance", [&](testing & t) {
        for (int selected = 0; selected < COMMON_NGRAM_MAX_VALUES; ++selected) {
            std::vector<int> values{0, 1, 2, 3};
            values.insert(values.end(), 12, selected);
            values.push_back((selected + 1) % COMMON_NGRAM_MAX_VALUES);
            const auto history = history_for(values);
            common_ngram_map map(2, 3, false, 1);
            common_ngram_map_begin(map, history);
            t.assert_true("selected continuation must not come from the latest different occurrence",
                    lookup(map, history) == continuation(selected));
            if (!t.assert_equal(size_t(1), map.keys.size())) return;
            t.assert_equal(uint16_t(selected), map.last_draft_value_idx);
            common_ngram_map_accept(map, 2);
            for (int slot = 0; slot < COMMON_NGRAM_MAX_VALUES; ++slot) {
                t.assert_equal(int16_t(slot == selected ? 2 : 3), map.keys[0].values[slot].n_accepted);
            }
            auto expected = continuation(selected);
            expected.resize(2);
            t.assert_true(lookup(map, history) == expected);
        }
    });

    t.test("k4v_counts_each_history_occurrence_once", [&](testing & t) {
        const auto history = history_for({0, 0});
        common_ngram_map map(2, 3, false, 1);
        common_ngram_map_begin(map, history);
        for (int repeat = 0; repeat < 4; ++repeat) {
            t.assert_true(lookup(map, history) == continuation(0));
            if (!t.assert_equal(size_t(1), map.keys.size())) return;
            t.assert_equal(uint16_t(2), map.keys[0].values[0].value_num);
        }
    });

    t.test("k4v_updates_new_occurrences_beyond_cached_match", [&](testing & t) {
        auto history = history_for({0, 0});
        common_ngram_map map(2, 3, false, 1);
        common_ngram_map_begin(map, history);
        t.assert_true(lookup(map, history) == continuation(0));
        history.insert(history.end(), {20, 31, 41, 51, 99, 10});
        t.assert_true(lookup(map, history) == continuation(0));
        if (!t.assert_equal(size_t(1), map.keys.size())) return;
        t.assert_equal(uint16_t(2), map.keys[0].values[0].value_num);
        t.assert_equal(uint16_t(1), map.keys[0].values[1].value_num);
        t.assert_true(lookup(map, history) == continuation(0));
        t.assert_equal(uint16_t(2), map.keys[0].values[0].value_num);
        t.assert_equal(uint16_t(1), map.keys[0].values[1].value_num);
    });

    t.test("k4v_new_dominant_value_keeps_its_own_acceptance_limit", [&](testing & t) {
        auto history = history_for({0, 0});
        common_ngram_map map(2, 3, false, 1);
        common_ngram_map_begin(map, history);
        t.assert_true(lookup(map, history) == continuation(0));
        common_ngram_map_accept(map, 1);
        for (int occurrence = 0; occurrence < 5; ++occurrence) {
            history.insert(history.end(), {20, 31, 41, 51, 99, 10});
            lookup(map, history);
        }
        t.assert_true(lookup(map, history) == continuation(1));
        if (!t.assert_equal(size_t(1), map.keys.size())) return;
        t.assert_equal(int16_t(1), map.keys[0].values[0].n_accepted);
        t.assert_equal(int16_t(3), map.keys[0].values[1].n_accepted);
        t.assert_equal(uint16_t(2), map.keys[0].values[0].value_num);
        t.assert_equal(uint16_t(5), map.keys[0].values[1].value_num);
    });

    t.test("k4v_frequency_boundary_and_ambiguous_abstention", [&](testing & t) {
        for (const auto & values : {std::vector<int>{0, 0, 1}, std::vector<int>{0, 1}}) {
            const auto history = history_for(values);
            common_ngram_map map(2, 3, false, 1);
            common_ngram_map_begin(map, history);
            const auto result = lookup(map, history);
            if (values.size() == 3) t.assert_true(result == continuation(0));
            else {
                t.assert_true(result.empty());
                t.assert_true(!map.last_draft_created);
            }
        }
    });

    t.test("k4v_minimum_hits_and_zero_acceptance", [&](testing & t) {
        const auto history = history_for({0, 0});
        common_ngram_map map(2, 3, false, 2);
        common_ngram_map_begin(map, history);
        t.assert_true(lookup(map, history).empty());
        t.assert_true(lookup(map, history) == continuation(0));
        if (!t.assert_equal(size_t(1), map.keys.size())) return;
        t.assert_equal(uint16_t(2), map.keys[0].key_num);
        t.assert_equal(uint16_t(2), map.keys[0].values[0].value_num);
        common_ngram_map_accept(map, 0);
        t.assert_true(lookup(map, history).empty());
        t.assert_true("an empty result is not a created draft", !map.last_draft_created);
        common_ngram_map_begin(map, history);
        t.assert_true(lookup(map, history).empty());
        t.assert_true(lookup(map, history) == continuation(0));
    });

    t.test("k4v_begin_invalidates_replaced_or_shortened_history", [&](testing & t) {
        for (bool shorter : {false, true}) {
            const auto history = history_for({0, 0});
            common_ngram_map map(2, 3, false, 1);
            common_ngram_map_begin(map, history);
            t.assert_true(lookup(map, history) == continuation(0));
            common_ngram_map_accept(map, 1);
            const auto replacement = shorter ? llama_tokens{10} : history_for({1, 1});
            common_ngram_map_begin(map, replacement);
            t.assert_true(map.keys.empty());
            t.assert_true(!map.last_draft_created);
            t.assert_equal(uint32_t(0), map.key_map_last_idx);
            t.assert_true(std::all_of(map.key_map.begin(), map.key_map.end(), [](uint32_t index) { return index == 0; }));
            t.assert_true(lookup(map, replacement) == (shorter ? llama_tokens{} : continuation(1)));
        }
    });

    t.test("ngram_collision_and_optional_hash_index", [&](testing & t) {
        const llama_tokens history{99, 70, 80, 71, 81, 91, 99, 10, 20, 30, 40, 50, 98, 10};
        for (bool indexed : {false, true}) {
            common_ngram_map map(2, 3, false, 1);
            common_ngram_map_begin(map, history);
            if (indexed) map.key_map.assign(1, 1);
            else map.key_map.clear();
            t.assert_true(lookup(map, history) == continuation(0));
        }
    });

    t.test("ngram_short_history_and_native_continuation_lengths", [&](testing & t) {
        for (uint16_t length : {1, 3, 7, 48}) {
            for (bool key_only : {false, true}) {
                common_ngram_map map(2, length, key_only, 1);
                const llama_tokens short_history(size_t(4 + length - 1), 10);
                common_ngram_map_begin(map, short_history);
                t.assert_true(lookup(map, short_history).empty());
                const auto history = history_for({0}, length);
                common_ngram_map_begin(map, history);
                t.assert_true(lookup(map, history) == continuation(0, length));
            }
        }
    });

    t.test("k4v_hit_counter_saturates_without_recounting_history", [&](testing & t) {
        const auto history = history_for({0});
        common_ngram_map map(2, 3, false, 1);
        common_ngram_map_begin(map, history);
        for (size_t i = 0; i < 16400; ++i) lookup(map, history);
        if (!t.assert_equal(size_t(1), map.keys.size())) return;
        t.assert_equal(uint16_t(16380), map.keys[0].key_num);
        t.assert_equal(uint16_t(1), map.keys[0].values[0].value_num);
    });

    t.test("k4v_value_count_saturates_and_four_value_limit_is_preserved", [&](testing & t) {
        auto values = std::vector<int>(16400, 0);
        values.insert(values.end(), {1, 2, 3, 4});
        const auto history = history_for(values);
        common_ngram_map map(2, 3, false, 1);
        common_ngram_map_begin(map, history);
        t.assert_true(lookup(map, history) == continuation(0));
        if (!t.assert_equal(size_t(1), map.keys.size())) return;
        t.assert_equal(uint16_t(16380), map.keys[0].values[0].value_num);
        for (int slot = 1; slot < COMMON_NGRAM_MAX_VALUES; ++slot) {
            t.assert_equal(uint16_t(1), map.keys[0].values[slot].value_num);
        }
        t.assert_true(lookup(map, history) == continuation(0));
        t.assert_equal(uint16_t(1), map.keys[0].values[3].value_num);
    });

    t.test("key_only_zero_acceptance_does_not_publish_an_empty_draft", [&](testing & t) {
        const auto history = history_for({0});
        common_ngram_map map(2, 3, true, 1);
        common_ngram_map_begin(map, history);
        t.assert_true(lookup(map, history) == continuation(0));
        common_ngram_map_accept(map, 0);
        t.assert_true(lookup(map, history).empty());
        t.assert_true(!map.last_draft_created);
    });

    t.test("ngram_configuration_rejects_unrepresentable_lengths", [&](testing & t) {
        for (const auto & dimensions : {std::vector<uint16_t>{0, 3, 1}, {2, 0, 1}, {2, 32768, 1}, {2, 3, 0}}) {
            bool rejected = false;
            try {
                common_ngram_map map(dimensions[0], dimensions[1], false, dimensions[2]);
            } catch (const std::invalid_argument &) {
                rejected = true;
            }
            t.assert_true(rejected);
        }
    });

    t.test("bounded_k4v_history_excludes_prefix_and_keeps_first_occurrence", [&](testing & t) {
        for (size_t prefix : {0u,1u,17u,1024u}) {
            llama_tokens tokens(prefix,77);
            const llama_tokens suffix{10,20,30,40,50,98,10};tokens.insert(tokens.end(),suffix.begin(),suffix.end());
            common_ngram_map map(2,3,false,1);common_ngram_map_begin(map,tokens,prefix);
            t.assert_true(lookup(map,tokens)==llama_tokens({30,40,50}));
            const auto occurrences=map.keys[0].values[0].value_num;
            t.assert_true(lookup(map,tokens)==llama_tokens({30,40,50}));
            t.assert_equal(occurrences,map.keys[0].values[0].value_num);
            for (const auto & key : map.keys) {
                t.assert_true(key.key_idx>=prefix && key.stat_idx>=prefix);
                for (const auto & v:key.values) if (v.value_num) t.assert_true(v.value_idx>=prefix);
            }
            tokens.insert(tokens.end(),{20,30,40,50,98,10});
            t.assert_true(lookup(map,tokens)==llama_tokens({30,40,50}));
            common_ngram_map_accept(map,0);t.assert_true(lookup(map,tokens).empty());
            bool rejected=false;try { common_ngram_map_begin(map,tokens,SIZE_MAX); } catch (const std::invalid_argument &) { rejected=true; }
            t.assert_true(rejected);t.assert_true(lookup(map,tokens).empty());
            common_ngram_map_begin(map,tokens,tokens.size());t.assert_true(lookup(map,tokens).empty());
        }
        const auto prefix=history_for({1,1,1});auto tokens=prefix;const auto suffix=history_for({0,0});
        tokens.insert(tokens.end(),suffix.begin(),suffix.end());common_ngram_map map(2,3,false,1);
        common_ngram_map_begin(map,tokens,prefix.size());t.assert_true(lookup(map,tokens)==continuation(0));
        tokens.resize(prefix.size()-1);llama_tokens output{123};bool rejected=false;
        try { common_ngram_map_draft(map,tokens,20,output); } catch (const std::invalid_argument &) { rejected=true; }
        t.assert_true(rejected && output==llama_tokens({123}));
    });
    t.test("bounded_k4v_history_preserves_key_length_and_optional_hash_contracts", [&](testing & t) {
        for (uint16_t n : {uint16_t(1),uint16_t(2),uint16_t(1024)}) for (uint16_t m : {uint16_t(1),uint16_t(7)}) for (bool hashed : {false,true}) {
            llama_tokens key;for (uint16_t k=0;k<n;++k) key.push_back(100+k);
            llama_tokens history=key;const auto value=continuation(0,m);history.insert(history.end(),value.begin(),value.end());
            history.push_back(9999);history.insert(history.end(),key.begin(),key.end()-1);
            common_ngram_map map(n,m,false,1);if (!hashed) map.key_map.clear();common_ngram_map_begin(map,history,size_t(0));
            llama_tokens result;common_ngram_map_draft(map,history,key.back(),result);t.assert_true(result==value);
        }
        common_ngram_map keys(2,3,true,1);const auto tokens=history_for({0});bool rejected=false;
        try { common_ngram_map_begin(keys,tokens,0); } catch (const std::invalid_argument &) { rejected=true; }
        t.assert_true(rejected);
    });
    t.test("bounded_ngram_generation_preserves_append_and_resets_replacement", [&](testing & t) {
        auto params=ngram_params();common_speculative_ptr spec(common_speculative_init(params,1));
        auto tokens=history_for({1,1});const size_t begin=tokens.size();const auto suffix=history_for({0,0});tokens.insert(tokens.end(),suffix.begin(),suffix.end());
        common_speculative_ngram_context context{begin,1};
        common_speculative_begin(spec.get(),0,tokens,context);
        llama_tokens result;draft(spec.get(),tokens,result);t.assert_true(result==continuation(0));
        common_speculative_accept(spec.get(),0,0);result.clear();tokens.insert(tokens.end(),{20,30,40,50,98,10});
        draft(spec.get(),tokens,result);t.assert_true(result.empty());
        context.generation=2;common_speculative_get_draft_params(spec.get(),0).ngram_context=context;
        result.clear();draft(spec.get(),tokens,result);t.assert_true(result==continuation(0));
        t.assert_equal(size_t(1),common_speculative_get_stats(spec.get())[0].n_call_begin);
        bool rejected=false;try { common_speculative_begin(spec.get(),0,tokens,{1,0}); } catch (const std::invalid_argument &) { rejected=true; }
        t.assert_true(rejected);t.assert_equal(COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V,common_speculative_get_last_type(spec.get(),0));
        common_speculative_begin(spec.get(),0,tokens,context);
        t.assert_equal(COMMON_SPECULATIVE_TYPE_NONE,common_speculative_get_last_type(spec.get(),0));
        auto & request=common_speculative_get_draft_params(spec.get(),0);request.ngram_context={};result.clear();rejected=false;
        try { draft(spec.get(),tokens,result); } catch (const std::invalid_argument &) { rejected=true; }
        t.assert_true(rejected && result.empty());request.ngram_context=context;
        result.clear();draft(spec.get(),tokens,result);t.assert_true(result==continuation(0));
        auto replacement=history_for({1,1});context={0,3};common_speculative_begin(spec.get(),0,replacement,context);
        result.clear();draft(spec.get(),replacement,result);t.assert_true(result==continuation(1));
        common_speculative_begin(spec.get(),0,replacement);
        t.assert_equal(uint64_t(0),common_speculative_get_draft_params(spec.get(),0).ngram_context.generation);
        result.clear();draft(spec.get(),replacement,result);t.assert_true(result==continuation(1));
    });
    t.test("bounded_ngram_generation_is_per_sequence_and_rejects_bad_ranges", [&](testing & t) {
        auto params=ngram_params();common_speculative_ptr spec(common_speculative_init(params,2));
        llama_tokens h[2]={history_for({0}),history_for({1})},result[2];
        for (int seq=0;seq<2;++seq) {
            common_speculative_begin(spec.get(),seq,h[seq],{0,uint64_t(seq+1)});
            auto & r=common_speculative_get_draft_params(spec.get(),seq);r.drafting=true;r.n_max=-1;r.pos0=100;r.id_last=20;r.prompt=&h[seq];r.result=&result[seq];
        }
        common_speculative_draft(spec.get());t.assert_true(result[0]==continuation(0) && result[1]==continuation(1));
        common_speculative_begin(spec.get(),0,h[0],{0,3});
        t.assert_equal(COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V,common_speculative_get_last_type(spec.get(),1));
        common_speculative_accept(spec.get(),1,1);
        bool rejected=false;try { common_speculative_begin(spec.get(),0,h[0],{SIZE_MAX,4}); } catch (const std::invalid_argument &) { rejected=true; }
        t.assert_true(rejected);
    });
    t.test("replay_boundary_keeps_logical_proposal_feedback_separate",[&](testing & t) {
        auto params=ngram_params();common_speculative_ptr spec(common_speculative_init(params,1));
        const auto history=history_for({0,0});llama_tokens result;
        common_speculative_begin(spec.get(),0,history);draft(spec.get(),history,result);
        t.assert_true(result==continuation(0));
        common_speculative_accept(spec.get(),0,2,1);
        t.assert_equal(size_t(1),common_speculative_get_stats(spec.get())[0].n_acc_tokens);
        result.clear();draft(spec.get(),history,result);t.assert_true(result==continuation(0,1));
        common_speculative_begin(spec.get(),0,history);result.clear();draft(spec.get(),history,result);
        const auto before=common_speculative_get_stats(spec.get())[0];
        bool rejected=false;try { common_speculative_accept(spec.get(),0,1,2); } catch (const std::invalid_argument &) { rejected=true; }
        t.assert_true(rejected);t.assert_equal(before.n_call_accept,common_speculative_get_stats(spec.get())[0].n_call_accept);
        common_speculative_accept(spec.get(),0,1,0);
        const auto after=common_speculative_get_stats(spec.get())[0];
        t.assert_equal(before.n_acc_tokens,after.n_acc_tokens);t.assert_equal(before.n_call_accept+1,after.n_call_accept);
        result.clear();draft(spec.get(),history,result);t.assert_true(result.empty());
        common_speculative_begin(spec.get(),0,history);result.clear();draft(spec.get(),history,result);
        common_speculative_accept(spec.get(),0,2);result.clear();draft(spec.get(),history,result);
        t.assert_true(result==continuation(0,2));
    });
    t.test("streamed_dflash_rollback_covers_both_independent_proposal_limits", [&](testing & t) {
        for (int predictions = 1; predictions <= 7; ++predictions) {
            for (uint16_t ngram = 1; ngram <= 7; ++ngram) {
                const auto params = streamed_dflash_params(predictions, ngram);
                const auto depth = uint32_t(std::max(predictions, int(ngram)));
                const auto target = common_context_params_to_llama(params);
                t.assert_equal(depth, target.n_rs_seq);
                t.assert_equal(predictions, params.speculative.draft.n_max);
                const auto limits = common_speculative_get_output_limits(params.n_batch, 1,
                        common_speculative_n_max(&params.speculative));
                t.assert_equal(int32_t(depth + 1), limits.total);
                t.assert_equal(int32_t(depth + 1), limits.per_seq);
                t.assert_true("qualified DFlash and K4V limits admit the shared path",
                        common_streamed_dflash_config_error(params) == nullptr);
            }
        }
    });

    t.test("dflash_image_admission_scopes_mixed_widths_and_preserves_pure_configuration",[&](testing & t) {
        for (int depth : {1,3,7}) {
            auto p=streamed_dflash_params(depth,7);
            p.mmproj.path="projector.gguf";
            t.assert_true(!common_streamed_dflash_config_error(p));
            t.assert_equal(uint32_t(7),common_context_params_to_llama(p).n_rs_seq);
            p.speculative.ngram_map_k4v.size_m=8;
            t.assert_true("mixed images still reject unsupported K4V widths",common_streamed_dflash_config_error(p)!=nullptr);
            p.speculative.types={COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH};
            t.assert_true("pure DFlash can measure image graphs before child capture",!common_streamed_dflash_config_error(p));
            t.assert_equal(uint32_t(depth),common_context_params_to_llama(p).n_rs_seq);
        }
    });

    t.test("mixed_streaming_admission_preserves_other_source_and_configuration_guards", [&](testing & t) {
        for (int type=0;type<COMMON_SPECULATIVE_TYPE_COUNT;++type) {
            if (type==COMMON_SPECULATIVE_TYPE_NONE || type==COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH ||
                    type==COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V) continue;
            auto params=streamed_dflash_params(3,7);
            params.speculative.types.push_back(common_speculative_type(type));
            t.assert_true(common_streamed_dflash_config_error(params)!=nullptr);
        }
        for (int change=0;change<8;++change) {
            auto params=streamed_dflash_params(3,7);
            switch (change) {
                case 0: params.n_parallel=int32_t(llama_max_parallel_sequences()+1); break;
                case 1: params.kv_stream_auxiliary_layers=1; break;
                case 2: params.fit_params=true; break;
                case 3: params.mmproj.path="vision.gguf"; params.speculative.ngram_map_k4v.size_m=8; break;
                case 4: params.n_ubatch=7; break;
                case 5: params.speculative.draft.cache_type_k_explicit=true; break;
                case 6: params.speculative.draft.cache_type_v_explicit=true; break;
                case 7: params.flash_attn_type=LLAMA_FLASH_ATTN_TYPE_DISABLED; break;
            }
            t.assert_true(common_streamed_dflash_config_error(params)!=nullptr);
        }
        auto params=streamed_dflash_params(3,48);
        const auto * error=common_streamed_dflash_config_error(params);
        t.assert_true("default 48-token K4V continuation needs an actionable rejection",
                error && std::string(error).find("size-m")!=std::string::npos);
    });

    t.test("streamed_dflash_workload_rejects_invalid_limits_before_context_creation", [&](testing & t) {
        const char * causes[] = {"1-7", "1-7", "size-m", "size-m", "size-m", "lookup", "lookup",
                "microbatch", "microbatch", "positive batch", "positive batch", "proposal sources"};
        for (int change = 0; change < 12; ++change) {
            auto params = streamed_dflash_params(3, 7);
            switch (change) {
                case 0: params.speculative.draft.n_max = 0; break;
                case 1: params.speculative.draft.n_max = 8; break;
                case 2: params.speculative.ngram_map_k4v.size_m = 0; break;
                case 3: params.speculative.ngram_map_k4v.size_m = 8; break;
                case 4: params.speculative.ngram_map_k4v.size_m = 48; break;
                case 5: params.speculative.ngram_map_k4v.size_n = 0; break;
                case 6: params.speculative.ngram_map_k4v.min_hits = 0; break;
                case 7: params.n_ubatch = 7; break;
                case 8: params.n_batch = 7; break;
                case 9: params.n_ubatch = -1; break;
                case 10: params.n_batch = 0; break;
                case 11: params.speculative.types.push_back(COMMON_SPECULATIVE_TYPE_DRAFT_MTP); break;
            }
            bool rejected = false;
            try {
                common_context_params_to_llama(params);
            } catch (const std::invalid_argument & error) {
                rejected = std::string(error.what()).find(causes[change]) != std::string::npos;
            }
            t.assert_true(rejected);
        }
    });

    t.test("streamed_workload_resolution_preserves_native_and_single_drafter_limits", [&](testing & t) {
        auto params = streamed_dflash_params(3, 7);
        params.shared_device_memory_bytes = 0;
        t.assert_equal(uint32_t(3), common_context_params_to_llama(params).n_rs_seq);
        params.shared_device_memory_bytes = size_t(1024)*1024*1024;
        params.speculative.types = {COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH};
        t.assert_equal(uint32_t(3), common_context_params_to_llama(params).n_rs_seq);
        params.speculative.types = {COMMON_SPECULATIVE_TYPE_DRAFT_MTP};
        t.assert_equal(uint32_t(3), common_context_params_to_llama(params).n_rs_seq);
        params.speculative.types = {COMMON_SPECULATIVE_TYPE_NONE};
        t.assert_equal(uint32_t(0), common_context_params_to_llama(params).n_rs_seq);
        params = streamed_dflash_params(3, 7);
        params.n_batch = 8;
        params.n_ubatch = 0;
        t.assert_equal(uint32_t(7), common_context_params_to_llama(params).n_rs_seq);
        params.speculative.types = {COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V,
                COMMON_SPECULATIVE_TYPE_NONE, COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH,
                COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V};
        t.assert_equal(uint32_t(7), common_context_params_to_llama(params).n_rs_seq);
    });

    t.test("streamed_dflash_model_presence_is_deferred_until_artifact_resolution", [&](testing & t) {
        auto params = streamed_dflash_params(3, 7);
        params.speculative.types = {COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH};
        params.speculative.draft.mparams = {};
        // The server checks the resolved sidecar before loading target weights.
        t.assert_true(common_streamed_dflash_config_error(params) == nullptr);
    });

    t.test("shared_draft_verification_validation_survives_removed_target_arena_flags", [&](testing & t) {
        const auto target = streamed_dflash_params(3, 7);
        auto params = common_base_params_to_speculative(target);
        t.assert_equal(size_t(0), params.shared_device_memory_bytes);
        t.assert_equal(size_t(0), params.kv_stream_pool_bytes);
        uint32_t depth = 0;
        t.assert_true(common_streamed_dflash_verification_error(params, depth) == nullptr);
        t.assert_equal(uint32_t(7), depth);
        t.assert_equal(3, params.speculative.draft.n_max);
        params.speculative.ngram_map_k4v.size_m = 48;
        t.assert_true(common_streamed_dflash_verification_error(params, depth) != nullptr);
    });

    t.test("N_slot_speculative_admission_preserves_mode_and_per_sequence_depth",[&](testing & t) {
        for (int slots : {3, 4, 8}) {
            auto params = streamed_dflash_params(3, 7);
            params.n_parallel = slots; params.kv_unified = true;
            t.assert_true("N-slot DFlash/K4V reaches loaded-model admission", !common_streamed_dflash_config_error(params));
            t.assert_equal(uint32_t(slots), common_context_params_to_llama(params).n_seq_max);
            t.assert_equal(uint32_t(7), common_context_params_to_llama(params).n_rs_seq);
            params.speculative.types = {COMMON_SPECULATIVE_TYPE_DRAFT_MTP};
            params.speculative.draft.n_max = 3;
            params.speculative.draft.mparams.path = "matching-gemma-assistant.gguf";
            bool accepted = false;
            try { accepted = common_kv_stream_verify_max(params, true) == 4; }
            catch (const std::invalid_argument &) {}
            t.assert_true("N slots do not change the per-sequence MTP verification depth", accepted);
        }
    });
    t.test("two_slot_dflash_admission_inherits_types_and_keeps_independent_widths",[&](testing & t) {
        for (int maximum=1;maximum<=7;++maximum) for (uint16_t copied=1;copied<=7;++copied) {
            auto params=streamed_dflash_params(maximum,copied);params.n_parallel=2;params.kv_unified=true;
            t.assert_true("two-slot DFlash/K4V has a bounded joint profile",!common_streamed_dflash_config_error(params));
            t.assert_equal(uint32_t(std::max(maximum,int(copied))),common_context_params_to_llama(params).n_rs_seq);
            auto bad=params;bad.kv_unified=false;t.assert_true(common_streamed_dflash_config_error(bad)!=nullptr);
            bad=params;bad.mmproj.path="matching-projector.gguf";t.assert_true(common_streamed_dflash_config_error(bad)==nullptr);
        }
    });
    t.test("seven_token_copy_keys_keep_distinct_values_for_two_histories",[&](testing & t) {
        auto params=ngram_params();params.ngram_map_k4v.size_m=7;
        common_speculative_ptr spec(common_speculative_init(params,2));
        std::array<llama_tokens,2> histories,results;
        for (llama_seq_id slot=0;slot<2;++slot) {
            histories[slot]={99,10,20};
            for (int32_t i=0;i<7;++i) histories[slot].push_back(30+slot*10+i);
            histories[slot].insert(histories[slot].end(),{98,10});
            common_speculative_begin(spec.get(),slot,histories[slot],{0,1});
            auto & request=common_speculative_get_draft_params(spec.get(),slot);
            request.drafting=true;request.n_max=7;request.pos0=llama_pos(histories[slot].size());request.id_last=20;
            request.prompt=&histories[slot];request.result=&results[slot];
        }
        common_speculative_draft(spec.get());
        for (llama_seq_id slot=0;slot<2;++slot) {
            llama_tokens expected;for (int32_t i=0;i<7;++i) expected.push_back(30+slot*10+i);
            t.assert_true(results[slot]==expected);
            t.assert_equal(COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V,common_speculative_get_last_type(spec.get(),slot));
        }
        t.assert_equal(size_t(0),common_speculative_get_stats(spec.get())[0].n_predict);
    });
    t.test("one_active_dflash_keeps_the_serial_block_with_spare_slots",[&](testing & t) {
        for (int32_t limit:{-1,0,1,2,3,4,5,6,7})
            t.assert_equal(int32_t(7),common_speculative_dflash_draft_limit(7,limit,1));
        for (uint32_t active:{2u,3u,4u}) for (int32_t limit:{-1,0,1,2,3,4,5,6,7})
            t.assert_equal(limit<0 ? int32_t(7) : limit,common_speculative_dflash_draft_limit(7,limit,active));
        t.assert_equal(int32_t(0),common_speculative_dflash_draft_limit(7,5,0));
        t.assert_equal(int32_t(0),common_speculative_dflash_draft_limit(0,5,1));
    });
    t.test("draft_blocks_keep_equal_widths_and_never_split_a_sequence",[&](testing & t) {
        std::vector<std::vector<llama_seq_id>> groups;
        t.assert_true(common_speculative_partition_draft_blocks({8,8},16,groups));
        t.assert_true(groups==std::vector<std::vector<llama_seq_id>>{{0,1}});
        t.assert_true(common_speculative_partition_draft_blocks({2,8,2,0,8},16,groups));
        t.assert_true(groups==std::vector<std::vector<llama_seq_id>>{{0,2},{1,4}});
        t.assert_true(common_speculative_partition_draft_blocks({8,8,8},16,groups));
        t.assert_true(groups==std::vector<std::vector<llama_seq_id>>{{0,1},{2}});
        t.assert_true(common_speculative_partition_draft_blocks({2,8,2},8,groups));
        t.assert_true(groups==std::vector<std::vector<llama_seq_id>>{{0,2},{1}});
        const auto saved=groups;
        t.assert_true(!common_speculative_partition_draft_blocks({2,9},8,groups) && groups==saved);
        t.assert_true(!common_speculative_partition_draft_blocks({2},0,groups) && groups==saved);
        t.assert_true(common_speculative_partition_draft_blocks({0,0},8,groups) && groups.empty());
        for (uint32_t capacity=1;capacity<=32;++capacity) for (size_t count=1;count<=16;++count) {
            std::vector<uint32_t> widths(count);
            for (size_t i=0;i<count;++i) widths[i]=uint32_t((i*7+count)%(capacity+1));
            if (!t.assert_true(common_speculative_partition_draft_blocks(widths,capacity,groups))) return;
            std::vector<bool> seen(count,false);
            for (const auto & group : groups) {
                if (!t.assert_true(!group.empty())) return;
                uint32_t rows=0;llama_seq_id previous=-1;
                for (auto slot : group) {
                    if (!t.assert_true(slot>previous && size_t(slot)<count && !seen[slot] && widths[slot] &&
                            widths[slot]==widths[group.front()])) return;
                    previous=slot;seen[slot]=true;rows+=widths[slot];
                }
                if (!t.assert_true(rows<=capacity)) return;
            }
            for (size_t i=0;i<count;++i) t.assert_true(seen[i]==bool(widths[i]));
        }
    });
    return t.summary();
}
