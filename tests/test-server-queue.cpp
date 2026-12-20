#include "../tools/server/server-queue.h"
#include "../tools/server/server-context.h"
#include "../src/llama-context.h"
#include "../src/llama-kv-stream-selection.h"
#include "testing.h"

#include <algorithm>
#include <chrono>
#include <future>
#include <limits>
#include <memory>
#include <thread>
#include <vector>

static std::vector<int64_t> tail_checkpoints(server_prompt & prompt, int task, int64_t total,
        int64_t first, int64_t quota, int64_t microbatch, size_t limit = 32) {
    std::vector<int64_t> saved;
    for (int64_t before = first; before < total;) {
        auto after = before + std::min(quota, total - before);
        if (before < total - 4 && after > total - 4) after = total - 4;
        if (limit && before > 0 && prompt.needs_tail_checkpoint(task, total, before, after, microbatch)) {
            common_prompt_checkpoint checkpoint;
            checkpoint.id_task = task;
            checkpoint.n_tokens = before;
            while (prompt.checkpoints.size() >= limit) prompt.checkpoints.pop_front();
            prompt.checkpoints.push_back(std::move(checkpoint));
            prompt.tail_checkpoint_task = task;
            saved.push_back(before);
        }
        before = after;
    }
    return saved;
}

using checkpoint_metadata = std::pair<int64_t, int>;

static std::vector<checkpoint_metadata> legacy_retention(std::vector<checkpoint_metadata> saved,
        int task, int64_t frontier, size_t capacity, int64_t min_step) {
    int64_t last = -1;
    for (size_t i = 0; saved.size() + 1 >= capacity && i < saved.size();) {
        if (saved[i].second != task && last >= 0 && saved[i].first <= last + min_step) {
            saved.erase(saved.begin() + i);
        } else {
            last = saved[i++].first;
        }
    }
    while (saved.size() >= capacity) saved.erase(saved.begin());
    saved.erase(std::remove_if(saved.begin(), saved.end(), [&](const checkpoint_metadata & item) {
        return item.first == frontier;
    }), saved.end());
    return saved;
}

static common_prompt_checkpoint checkpoint_record(int task, int64_t frontier) {
    common_prompt_checkpoint record;
    record.id_task = task;
    record.n_tokens = frontier;
    record.pos_min = record.pos_max = 0;
    return record;
}

static std::shared_ptr<llama_context_group_checkpoint> checkpoint_payload(size_t & live) {
    auto * state = new llama_context_group_checkpoint;
    state->target.bounded.assign(64, 0xa5);
    ++live;
    return {state, [&live](llama_context_group_checkpoint * value) { --live; delete value; }};
}

static std::vector<std::pair<int64_t, int64_t>> checkpoint_batch_trace(server_prompt & prompt, bool reference,
        int task, int64_t total, int64_t first, int64_t quota, int64_t step,
        const std::vector<int64_t> & users, bool enabled = true, bool image = false,
        int64_t stop_after = std::numeric_limits<int64_t>::max(), const std::vector<int64_t> & quotas = {},
        size_t capacity = 32) {
    std::vector<std::pair<int64_t, int64_t>> batches;
    enabled = enabled && capacity > 0;
    const auto last_user = users.empty() ? int64_t(-1) : users.back();
    const auto frontier = [&] {
        return reference ? (prompt.checkpoints.empty() ? int64_t(-1) : prompt.checkpoints.back().n_tokens) :
            prompt.checkpoint_frontier_for_batching();
    };
    for (int64_t before = first; before < total;) {
        auto after = before;
        const auto available = quotas.empty() ? quota : quotas[batches.size() % quotas.size()];
        while (after < total && after - before < available) {
            ++after;
            const auto last = frontier();
            if (enabled && std::binary_search(users.begin(), users.end(), after) &&
                    (after == last_user || last < 0 || (after > last && after - last > step))) break;
            if (enabled && (total - after == 256 || total - after == 4)) break;
        }
        const bool user = std::binary_search(users.begin(), users.end(), before);
        const bool legacy_tail = total - after < 256;
        const bool tail = reference ? legacy_tail : prompt.needs_tail_checkpoint(task, total, before, after, 256);
        const auto last = prompt.checkpoints.empty() ? int64_t(-1) : prompt.checkpoints.back().n_tokens;
        const auto scheduled = frontier();
        const bool valid = enabled && !image && before > 0;
        const bool actual = valid && (after == total || user || tail) &&
            (last < 0 || before == last_user || tail || (before > last && before - last > step));
        const bool planned = valid && (after == total || user || legacy_tail) &&
            (scheduled < 0 || before == last_user || legacy_tail ||
                (before > scheduled && before - scheduled > step));
        if (actual) {
            while (prompt.checkpoints.size() >= capacity) prompt.checkpoints.pop_front();
            prompt.checkpoints.push_back(checkpoint_record(task, before));
            if (tail) prompt.tail_checkpoint_task = task;
            if (planned) prompt.note_checkpoint_for_batching(before);
        } else if (planned && !reference) {
            prompt.note_checkpoint_for_batching(before);
        }
        batches.emplace_back(before, after);
        before = after;
        if (after >= stop_after) break;
    }
    return batches;
}

static server_task_result_ptr result(int id) {
    struct response : server_task_result {
        json to_json() override { return json{{"id",id}}; }
    };
    auto value=std::make_unique<response>();value->id=id;return value;
}

int main() {
    testing t;
    t.test("prefill_rejections_do_not_cross_shape_budget_or_request_changes", [](testing & t) {
        server_stream_admission_cache cache;
        auto batch = llama_batch_init(8, 0, 1);
        batch.n_tokens = 8;
        auto * tokens = batch.token;
        for (int i = 0; i < batch.n_tokens; ++i) {
            batch.token[i] = i; batch.pos[i] = i; batch.n_seq_id[i] = 1;
            batch.seq_id[i][0] = i / 4; batch.logits[i] = false;
        }
        size_t required = 99;
        cache.remember(batch, 100, 120);
        t.assert_true(cache.rejected(batch, 100, required) && required == 120);
        for (int mode = 0; mode < 6; ++mode) {
            if (mode == 0) batch.n_tokens = 7;
            if (mode == 1) batch.logits[0] = true;
            if (mode == 2) batch.seq_id[4][0] = 3;
            if (mode == 3) batch.n_seq_id[0] = 2;
            if (mode == 4) batch.token = nullptr;
            required = 99;
            t.assert_true(!cache.rejected(batch, mode == 5 ? 101 : 100, required) && required == 99);
            batch.n_tokens = 8; batch.logits[0] = false; batch.seq_id[4][0] = 1; batch.n_seq_id[0] = 1;
            batch.token = tokens;
        }
        cache.clear();
        t.assert_true(!cache.rejected(batch, 100, required));
        cache.remember(batch, 100, 100);
        t.assert_true(!cache.rejected(batch, 100, required));
        for (size_t capacity = 0; capacity < 65; ++capacity) cache.remember(batch, capacity, capacity + 1);
        t.assert_true(!cache.rejected(batch, 0, required));
        t.assert_true(cache.rejected(batch, 64, required) && required == 65);
        llama_batch_free(batch);
    });
    t.test("prefill_rejections_are_measured_once_as_histories_grow", [](testing & t) {
        struct state {
            server_stream_admission_cache cache;
            size_t measurements = 0;
        } state;
        const auto admit = [](const llama_kv_stream_selection & selected, void * data) {
            auto & state = *static_cast<struct state *>(data);
            if (selected.slots.size() == 1) return true;
            auto batch = llama_batch_init(256, 0, 1);
            batch.n_tokens = 256;
            for (int i = 0; i < batch.n_tokens; ++i) {
                batch.token[i] = llama_token(selected.slots.front().history_tokens + i);
                batch.pos[i] = llama_pos(selected.slots.front().history_tokens + i % 128);
                batch.n_seq_id[i] = 1;
                batch.seq_id[i][0] = llama_seq_id(selected.slots[size_t(i) / 128].id);
                batch.logits[i] = false;
            }
            size_t required = 0;
            if (!state.cache.rejected(batch, 1016, required)) {
                ++state.measurements;
                required = 1064;
                state.cache.remember(batch, 1016, required);
            }
            llama_batch_free(batch);
            return required <= 1016;
        };
        for (uint64_t step = 0; step < 16; ++step) {
            std::vector<llama_kv_stream_selection_slot> slots;
            for (uint32_t id = 0; id < 4; ++id) slots.push_back({id, step * 256 + id, 4096});
            llama_kv_stream_selection selected, reference;
            const auto reject_pairs = [](const llama_kv_stream_selection & group, void *) { return group.slots.size() == 1; };
            t.assert_true(llama_kv_stream_select({65536, 4, 2}, slots, selected, admit, &state) == llama_kv_stream_selection_status::success);
            t.assert_true(llama_kv_stream_select({65536, 4, 2}, slots, reference, reject_pairs) == llama_kv_stream_selection_status::success);
            t.assert_equal(reference.slots.front().id, selected.slots.front().id);
        }
        t.assert_equal(size_t(6), state.measurements);
    });
    t.test("checkpoint_cohort_failure_preserves_all_old_recovery_records", [](testing & t) {
        for (size_t slots : {1, 2, 4, 9}) for (size_t capacity : {1, 4}) {
            for (size_t fail = 0; fail < slots; ++fail) for (bool allocation_failure : {false, true}) {
                size_t live = 0;
                std::vector<server_prompt> prompts(slots);
                std::vector<std::weak_ptr<llama_context_group_checkpoint>> latest;
                std::vector<server_checkpoint_request> requests;
                const size_t old_count = capacity == 1 ? 1 : 2;
                for (size_t i = 0; i < slots; ++i) {
                    auto & prompt = prompts[i];
                    for (size_t j = 0; j < old_count; ++j) {
                        auto record = checkpoint_record(9, j + 40);
                        record.streamed = checkpoint_payload(live);
                        prompt.checkpoints.push_back(std::move(record));
                    }
                    latest.emplace_back(prompt.checkpoints.back().streamed);
                    prompt.tail_checkpoint_task = 9;
                    prompt.note_checkpoint_for_batching(40);
                    prompt.trim_checkpoints(11, 100 + i, capacity, 0, true);
                    requests.push_back({&prompt, 11, int64_t(100 + i), true, true});
                }
                bool failed = false;
                try {
                    server_prompt_publish_checkpoints(requests, capacity, 0, [&](size_t i, common_prompt_checkpoint & record) {
                        record.streamed = checkpoint_payload(live);
                        if (i == fail) {
                            if (allocation_failure) throw std::bad_alloc();
                            throw std::runtime_error("checkpoint preparation failed");
                        }
                    });
                } catch (const std::exception &) {
                    failed = true;
                }
                t.assert_true(failed);
                for (size_t i = 0; i < slots; ++i) {
                    t.assert_equal(old_count, prompts[i].checkpoints.size());
                    t.assert_true("failed cohort keeps its latest recovery payload", !latest[i].expired());
                    t.assert_equal(9, prompts[i].tail_checkpoint_task);
                    t.assert_equal(int64_t(40), prompts[i].checkpoint_frontier_for_batching());
                }
                t.assert_equal("failed staging releases every unpublished payload", slots * old_count, live);
                server_prompt_publish_checkpoints(requests, capacity, 0, [&](size_t, common_prompt_checkpoint & record) {
                    record.streamed = checkpoint_payload(live);
                });
                for (size_t i = 0; i < slots; ++i) {
                    t.assert_equal(capacity == 1 ? size_t(1) : old_count + 1, prompts[i].checkpoints.size());
                    t.assert_equal(int64_t(100 + i), prompts[i].checkpoints.back().n_tokens);
                    t.assert_equal(11, prompts[i].tail_checkpoint_task);
                    t.assert_equal(int64_t(100 + i), prompts[i].checkpoint_frontier_for_batching());
                }
            }
        }
    });
    t.test("checkpoint_cohort_rejects_invalid_requests_before_publication", [](testing & t) {
        for (int mode = 0; mode < 8; ++mode) {
            server_prompt prompt;
            prompt.checkpoints.push_back(checkpoint_record(9, 40));
            std::vector<server_checkpoint_request> requests{{&prompt, 11, 100, true, true}};
            size_t capacity = 4;
            int64_t step = 0;
            if (mode == 0) requests.front().prompt = nullptr;
            if (mode == 1) requests.push_back(requests.front());
            if (mode == 2) requests.front().task = -1;
            if (mode == 3) requests.front().frontier = -1;
            if (mode == 4) capacity = 0;
            if (mode == 5) step = -1;
            bool failed = false, called = false;
            try {
                server_prompt_publish_checkpoints(requests, capacity, step, [&](size_t, common_prompt_checkpoint & record) {
                    called = true;
                    if (mode == 6) record.n_tokens = 101;
                    if (mode == 7) record.id_task = 12;
                });
            } catch (const std::exception &) {
                failed = true;
            }
            t.assert_true(failed);
            t.assert_equal(mode >= 6, called);
            t.assert_equal(size_t(1), prompt.checkpoints.size());
            t.assert_equal(int64_t(40), prompt.checkpoints.back().n_tokens);
            t.assert_equal(-1, prompt.tail_checkpoint_task);
        }
    });
    t.test("checkpoint_cohort_is_not_published_during_preparation", [](testing & t) {
        std::vector<server_prompt> prompts(4);
        std::vector<server_checkpoint_request> requests;
        for (auto & prompt : prompts) {
            prompt.checkpoints.push_back(checkpoint_record(9, 40));
            requests.push_back({&prompt, 11, 100, true, true});
        }
        server_prompt_publish_checkpoints(requests, 4, 0, [&](size_t, common_prompt_checkpoint & record) {
            record.data_spec = {1, 2, 3};
            for (const auto & prompt : prompts) {
                t.assert_equal(size_t(1), prompt.checkpoints.size());
                t.assert_equal(int64_t(40), prompt.checkpoints.back().n_tokens);
                t.assert_equal(-1, prompt.tail_checkpoint_task);
            }
        });
        for (const auto & prompt : prompts) {
            t.assert_equal(size_t(2), prompt.checkpoints.size());
            t.assert_equal(int64_t(100), prompt.checkpoints.back().n_tokens);
            t.assert_true(prompt.checkpoints.back().data_spec == std::vector<uint8_t>({1, 2, 3}));
            t.assert_equal(11, prompt.tail_checkpoint_task);
            t.assert_equal(int64_t(100), prompt.checkpoint_frontier_for_batching());
        }
    });
    t.test("checkpoint_cohort_failure_after_early_retirement_keeps_latest_recovery", [](testing & t) {
        for (size_t slots : {2, 4, 9}) {
            size_t live = 0;
            std::vector<server_prompt> prompts(slots);
            std::vector<std::weak_ptr<llama_context_group_checkpoint>> latest;
            std::vector<server_checkpoint_request> requests;
            for (auto & prompt : prompts) {
                for (int i = 0; i < 31; ++i) {
                    auto record = checkpoint_record(9, 1 + 4 * i);
                    record.streamed = checkpoint_payload(live);
                    prompt.checkpoints.push_back(std::move(record));
                }
                latest.emplace_back(prompt.checkpoints.back().streamed);
                t.assert_equal(size_t(1), prompt.trim_checkpoints(11, 8192, 32, 8192, true));
                requests.push_back({&prompt, 11, 8192, true, true});
            }
            bool failed = false;
            try {
                server_prompt_publish_checkpoints(requests, 32, 8192, [&](size_t i, common_prompt_checkpoint & record) {
                    record.streamed = checkpoint_payload(live);
                    if (i + 1 == slots) throw std::bad_alloc();
                });
            } catch (const std::bad_alloc &) {
                failed = true;
            }
            t.assert_true(failed);
            t.assert_equal(slots * 30, live);
            for (size_t i = 0; i < slots; ++i) {
                t.assert_equal(size_t(30), prompts[i].checkpoints.size());
                t.assert_true(!latest[i].expired());
                t.assert_equal(int64_t(121), prompts[i].checkpoints.back().n_tokens);
                t.assert_equal(-1, prompts[i].tail_checkpoint_task);
            }
        }
    });
    t.test("checkpoint_cohort_success_keeps_the_native_retention_policy", [](testing & t) {
        for (size_t capacity : {1, 2, 4, 32}) for (int64_t frontier : {20, 100}) {
            server_prompt prompt;
            prompt.checkpoints.push_back(checkpoint_record(9, 20));
            prompt.checkpoints.push_back(checkpoint_record(9, 40));
            auto expected = legacy_retention({{20, 9}, {40, 9}}, 11, frontier, capacity, 64);
            expected.emplace_back(frontier, 11);
            prompt.trim_checkpoints(11, frontier, capacity, 64, true);
            std::vector<server_checkpoint_request> requests{{&prompt, 11, frontier, false, false}};
            server_prompt_publish_checkpoints(requests, capacity, 64, [](size_t, common_prompt_checkpoint & record) {
                record.data_spec = {7};
            });
            std::vector<checkpoint_metadata> actual;
            for (const auto & item : prompt.checkpoints) actual.emplace_back(item.n_tokens, item.id_task);
            t.assert_true(expected == actual);
            t.assert_equal(-1, prompt.tail_checkpoint_task);
            t.assert_equal(int64_t(frontier), prompt.checkpoint_frontier_for_batching());
        }
    });
    t.test("checkpoint_payload_retention_does_not_change_native_user_boundary_batches", [](testing & t) {
        server_prompt parent, candidate;
        const std::vector<int64_t> users{8010, 8060, 8120};
        const auto expected = checkpoint_batch_trace(parent, true, 10, 8192, 0, 64, 64, users);
        const auto actual = checkpoint_batch_trace(candidate, false, 10, 8192, 0, 64, 64, users);
        t.assert_true("the native batch crosses 8060 after starting at 8010",
            expected.at(126) == std::make_pair(int64_t(8010), int64_t(8074)));
        t.assert_true("suppressing a payload cannot move the next user-message batch cut", expected == actual);
        t.assert_true(candidate.checkpoints.size() < parent.checkpoints.size());
        t.assert_true("the last user message still has a real checkpoint",
            std::any_of(candidate.checkpoints.begin(), candidate.checkpoints.end(), [](const common_prompt_checkpoint & item) {
                return item.n_tokens == 8120;
            }));
    });
    t.test("checkpoint_batch_geometry_matches_native_spacing_and_cache_controls", [](testing & t) {
        const std::vector<int64_t> users{8010, 8060, 8120};
        for (int64_t quota : {1, 2, 3, 28, 64, 85, 128, 256}) for (int64_t step : {0, 1, 32, 64, 256, 8192}) {
            for (int64_t first : {0, 7935, 8000}) for (int mode : {0, 1, 2}) {
                server_prompt parent, candidate;
                if (first) {
                    parent.checkpoints.push_back(checkpoint_record(9, first));
                    candidate.checkpoints.push_back(checkpoint_record(9, first));
                }
                const bool enabled = mode != 1, image = mode == 2;
                const auto expected = checkpoint_batch_trace(parent, true, 10, 8192, first, quota, step, users, enabled, image);
                const auto actual = checkpoint_batch_trace(candidate, false, 10, 8192, first, quota, step, users, enabled, image);
                t.assert_true(expected == actual);
            }
        }
    });
    t.test("checkpoint_batch_frontier_survives_partial_requests_and_cloning", [](testing & t) {
        server_prompt parent, candidate;
        const std::vector<int64_t> users{8010, 8060, 8120};
        const auto first = checkpoint_batch_trace(parent, true, 10, 8192, 0, 64, 64, users, true, false, 8100);
        const auto actual = checkpoint_batch_trace(candidate, false, 10, 8192, 0, 64, 64, users, true, false, 8100);
        t.assert_true(first == actual);
        auto clone = candidate.clone();
        t.assert_equal(parent.checkpoints.back().n_tokens, clone.checkpoint_frontier_for_batching());
        const auto expected = checkpoint_batch_trace(parent, true, 11, 20000, first.back().second, 64, 8192, {16240, 19900});
        const auto continued = checkpoint_batch_trace(candidate, false, 11, 20000, actual.back().second, 64, 8192, {16240, 19900});
        t.assert_true("a cancelled task's unmaterialized tail frontier still preserves later native batch cuts", expected == continued);
        candidate.clear();
        t.assert_equal(int64_t(-1), candidate.checkpoint_frontier_for_batching());
    });
    t.test("checkpoint_native_boundaries_survive_limits_short_prompts_and_retries", [](testing & t) {
        for (size_t capacity : {0, 1, 2, 8, 32}) for (int64_t total : {5, 63, 255, 256, 257, 1025, 8192}) {
            for (int64_t quota : {3, 28, 64, 85}) for (int64_t step : {0, 64, 8192}) {
                for (bool image : {false, true}) {
                    server_prompt parent, candidate;
                    const std::vector<int64_t> users{total - 4, total - 1};
                    const auto expected = checkpoint_batch_trace(parent, true, 10, total, 0, quota, step,
                        users, true, image, std::numeric_limits<int64_t>::max(), {}, capacity);
                    const auto actual = checkpoint_batch_trace(candidate, false, 10, total, 0, quota, step,
                        users, true, image, std::numeric_limits<int64_t>::max(), {}, capacity);
                    t.assert_true("short, disabled and image-boundary batches preserve native cuts", expected == actual);
                    t.assert_true(candidate.checkpoints.size() <= capacity);
                    if (!capacity || image) t.assert_true(candidate.checkpoints.empty());
                    auto retry = candidate.clone();
                    const auto first = total - 3;
                    const auto rewind = [&](server_prompt & prompt) {
                        prompt.checkpoints.remove_if([&](const common_prompt_checkpoint & point) {
                            return point.n_tokens > first;
                        });
                        prompt.rewind_checkpoint_frontier(first);
                    };
                    rewind(parent);
                    rewind(retry);
                    const auto native = checkpoint_batch_trace(parent, true, 11, total + 19, first, quota, step,
                        {total + 1, total + 14}, true, false, std::numeric_limits<int64_t>::max(), {}, capacity);
                    const auto repeated = checkpoint_batch_trace(retry, false, 11, total + 19, first, quota, step,
                        {total + 1, total + 14}, true, false, std::numeric_limits<int64_t>::max(), {}, capacity);
                    t.assert_true("cached retry and rewind retain the native user-message boundaries", native == repeated);
                    t.assert_true(retry.checkpoints.size() <= capacity);
                }
            }
        }
    });
    t.test("checkpoint_tail_and_user_boundaries_survive_changing_prefill_cohorts", [](testing & t) {
        const std::vector<std::vector<int64_t>> quotas{
            {256, 128, 85, 64, 28, 64, 256},
            {28, 64, 85, 128, 256},
            {64, 1, 256, 3, 85, 128, 2},
        };
        for (int64_t total : {4096, 8192, 12672}) for (bool cached : {false, true}) {
            for (int64_t step : {0, 64, 8192}) for (const auto & schedule : quotas) {
                for (bool messages : {false, true}) {
                    server_prompt parent, candidate;
                    const int64_t first = cached ? total - 257 : 0;
                    if (cached) {
                        parent.checkpoints.push_back(checkpoint_record(9, first));
                        candidate.checkpoints.push_back(checkpoint_record(9, first));
                    }
                    const std::vector<int64_t> users = messages ?
                        std::vector<int64_t>{total - 182, total - 132, total - 72} : std::vector<int64_t>{};
                    const auto expected = checkpoint_batch_trace(parent, true, 10, total, first, 256, step,
                        users, true, false, std::numeric_limits<int64_t>::max(), schedule);
                    const auto actual = checkpoint_batch_trace(candidate, false, 10, total, first, 256, step,
                        users, true, false, std::numeric_limits<int64_t>::max(), schedule);
                    t.assert_true("joining or retiring slots preserves the native forward batch cuts", expected == actual);
                    if (!messages) {
                        t.assert_equal(size_t(cached ? 3 : 2), candidate.checkpoints.size());
                    } else {
                        t.assert_true("the last user message keeps its recovery checkpoint",
                            std::any_of(candidate.checkpoints.begin(), candidate.checkpoints.end(), [&](const common_prompt_checkpoint & point) {
                                return point.n_tokens == users.back();
                            }));
                    }
                }
            }
        }
    });
    t.test("checkpoint_batch_frontier_is_metadata_not_a_restore_point", [](testing & t) {
        server_prompt prompt;
        for (int i = 0; i < 128; ++i) prompt.tokens.push_back(i);
        prompt.checkpoints.push_back(checkpoint_record(1, 20));
        prompt.note_checkpoint_for_batching(96);
        t.assert_equal(int64_t(96), prompt.checkpoint_frontier_for_batching());
        t.assert_equal(int64_t(20), prompt.checkpoints.back().n_tokens);
        prompt.speculative_state = {7};
        server_prompt_cache cache(1, 0);
        auto * saved = cache.alloc(prompt, 16, 0);
        if (t.assert_true(saved != nullptr)) {
            t.assert_equal(int64_t(96), saved->prompt.checkpoint_frontier_for_batching());
            t.assert_true(saved->prompt.speculative_state.empty());
        }
        prompt.note_checkpoint_for_batching(-1);
        t.assert_equal(int64_t(20), prompt.checkpoint_frontier_for_batching());
    });
    t.test("checkpoint_batch_frontier_rewinds_even_if_no_retained_snapshot_is_erased", [](testing & t) {
        server_prompt parent, candidate;
        const std::vector<int64_t> users{8010, 8060, 8120};
        checkpoint_batch_trace(parent, true, 10, 8192, 0, 64, 64, users, true, false, 8100);
        checkpoint_batch_trace(candidate, false, 10, 8192, 0, 64, 64, users, true, false, 8100);
        const int64_t retained = 8020;
        const auto prune = [&](server_prompt & prompt) {
            prompt.checkpoints.remove_if([&](const common_prompt_checkpoint & point) {
                return point.n_tokens > retained;
            });
            prompt.rewind_checkpoint_frontier(retained);
        };
        const auto count = candidate.checkpoints.size();
        prune(parent);
        prune(candidate);
        t.assert_equal(count, candidate.checkpoints.size());
        t.assert_equal(parent.checkpoints.back().n_tokens, candidate.checkpoint_frontier_for_batching());
        const auto expected = checkpoint_batch_trace(parent, true, 11, 9000, retained, 64, 64, {8090, 8990});
        const auto actual = checkpoint_batch_trace(candidate, false, 11, 9000, retained, 64, 64, {8090, 8990});
        t.assert_true("a removed virtual frontier must not suppress a later native user-message cut", expected == actual);
        candidate.note_checkpoint_for_batching(8950);
        candidate.rewind_checkpoint_frontier(8950);
        t.assert_equal(int64_t(8950), candidate.checkpoint_frontier_for_batching());
    });
    t.test("checkpoint_retirement_releases_eligible_payload_before_export", [](testing & t) {
        size_t live = 0;
        server_prompt prompt;
        std::vector<std::weak_ptr<llama_context_group_checkpoint>> original;
        for (int i = 0; i < 31; ++i) {
            auto record = checkpoint_record(10, 1 + 4 * i);
            record.streamed = checkpoint_payload(live);
            original.push_back(record.streamed);
            prompt.checkpoints.push_back(std::move(record));
        }
        t.assert_equal(size_t(1), prompt.trim_checkpoints(11, 8192, 32, 8192, true));
        t.assert_true("the eligible old payload is destroyed before allocating its replacement", original[1].expired());
        t.assert_true(!original.back().expired());
        auto pending = checkpoint_payload(live);
        t.assert_true("replacement export does not overlap all 31 old payloads", live <= 31);
        pending.reset();
        t.assert_true("failed export keeps the latest recovery checkpoint", !original.back().expired());
        t.assert_equal(int64_t(121), prompt.checkpoints.back().n_tokens);
        t.assert_equal(-1, prompt.tail_checkpoint_task);
    });
    t.test("checkpoint_retirement_protects_a_single_recovery_and_duplicate_frontier", [](testing & t) {
        size_t live = 0;
        server_prompt prompt;
        auto record = checkpoint_record(10, 100);
        record.streamed = checkpoint_payload(live);
        std::weak_ptr<llama_context_group_checkpoint> original = record.streamed;
        prompt.checkpoints.push_back(std::move(record));
        t.assert_equal(size_t(0), prompt.trim_checkpoints(11, 200, 1, 8192, true));
        t.assert_true(!original.expired());
        auto replacement = checkpoint_payload(live);
        t.assert_equal(size_t(2), live);
        t.assert_equal(size_t(1), prompt.trim_checkpoints(11, 200, 1, 8192));
        t.assert_true(original.expired());
        prompt.checkpoints.push_back(checkpoint_record(11, 200));
        prompt.checkpoints.back().streamed = std::move(replacement);
        t.assert_equal(size_t(1), live);

        server_prompt duplicate;
        duplicate.checkpoints.push_back(checkpoint_record(0, 10));
        duplicate.checkpoints.push_back(checkpoint_record(0, 11));
        t.assert_equal(size_t(0), duplicate.trim_checkpoints(1, 10, 2, 1, true));
        duplicate.trim_checkpoints(1, 10, 2, 1);
        t.assert_true("staging does not change the frozen duplicate/coalescing policy", duplicate.checkpoints.empty());
    });
    t.test("checkpoint_retirement_matches_the_frozen_parent_policy", [](testing & t) {
        for (size_t n = 1; n <= 6; ++n) for (size_t mask = 0; mask < (size_t(1) << n); ++mask) {
            for (int pattern = 0; pattern < 4; ++pattern) {
                std::vector<checkpoint_metadata> saved;
                for (size_t i = 0; i < n; ++i) {
                    const auto position = pattern == 0 ? i : pattern == 1 ? i / 2 : pattern == 2 ? 10 * i : n - i - 1;
                    saved.emplace_back(int64_t(position), int((mask >> i) & 1));
                }
                for (size_t capacity = 1; capacity <= 6; ++capacity) for (int64_t step : {0, 1, 10}) {
                    for (int64_t frontier : {int64_t(0), int64_t(n / 2), int64_t(n), int64_t(100)}) {
                        server_prompt prompt;
                        for (const auto & item : saved) prompt.checkpoints.push_back(checkpoint_record(item.second, item.first));
                        const auto expected = legacy_retention(saved, 1, frontier, capacity, step);
                        prompt.trim_checkpoints(1, frontier, capacity, step, true);
                        prompt.trim_checkpoints(1, frontier, capacity, step);
                        std::vector<checkpoint_metadata> actual;
                        for (const auto & item : prompt.checkpoints) actual.emplace_back(item.n_tokens, item.id_task);
                        t.assert_true(expected == actual);
                    }
                }
            }
        }
    });
    t.test("prompt_tail_checkpoints_do_not_multiply_with_the_cohort", [](testing & t) {
        for (int slots : {1, 2, 3, 4, 9}) {
            server_prompt prompt;
            const auto saved = tail_checkpoints(prompt, 10, 8192, 0, 256 / slots, 256);
            t.assert_equal(size_t(2), saved.size());
            if (saved.size() == 2) {
                t.assert_true(saved.front() < saved.back());
                t.assert_equal(int64_t(8188), saved.back());
            }
        }
        server_prompt prompt;
        const auto saved = tail_checkpoints(prompt, 10, 8192, 0, 64, 256);
        t.assert_true("the recorded four-slot trajectory retains only its two tail frontiers",
            saved == std::vector<int64_t>({7936, 8188}));
    });
    t.test("prompt_tail_checkpoint_limits_and_cached_suffixes", [](testing & t) {
        for (size_t limit : {0, 1, 2, 32}) {
            server_prompt prompt;
            const auto first = tail_checkpoints(prompt, 10, 8192, 0, 64, 256, limit);
            t.assert_equal(limit ? size_t(2) : size_t(0), first.size());
            t.assert_equal(std::min(limit, size_t(2)), prompt.checkpoints.size());
            const auto next = tail_checkpoints(prompt, 11, 16384, 8187, 64, 256, limit);
            t.assert_equal(limit ? size_t(2) : size_t(0), next.size());
            t.assert_equal(std::min(limit, size_t(4)), prompt.checkpoints.size());
        }
    });
    t.test("prompt_tail_checkpoints_handle_short_odd_and_asymmetric_inputs", [](testing & t) {
        for (int64_t quota : {1, 2, 3, 28, 64, 85, 128, 256}) {
            for (int64_t total : {1, 2, 3, 4, 5, 63, 255, 256, 257, 1025, 8191, 8192}) {
                server_prompt prompt;
                const auto saved = tail_checkpoints(prompt, 10, total, 0, quota, 256);
                t.assert_true("a shorter batch does not add tail opportunities", saved.size() <= 2);
                t.assert_true(std::adjacent_find(saved.begin(), saved.end()) == saved.end());
                for (auto frontier : saved) t.assert_true(frontier > 0 && frontier < total);
            }
        }
    });
    t.test("prompt_tail_checkpoint_state_is_request_local_and_read_only", [](testing & t) {
        server_prompt prompt;
        common_prompt_checkpoint user;
        user.id_task = 10;
        user.n_tokens = 7900;
        prompt.checkpoints.push_back(std::move(user));
        t.assert_true(prompt.needs_tail_checkpoint(10, 8192, 7936, 8000, 256));
        t.assert_equal(-1, prompt.tail_checkpoint_task);
        t.assert_true(prompt.needs_tail_checkpoint(10, 8192, 7936, 8000, 256));
        prompt.tail_checkpoint_task = 10;
        t.assert_true(!prompt.needs_tail_checkpoint(10, 8192, 8000, 8064, 256));
        t.assert_true(prompt.needs_tail_checkpoint(11, 8192, 8000, 8064, 256));
        t.assert_true(prompt.needs_tail_checkpoint(10, 8192, 8188, 8192, 256));
        auto clone = prompt.clone();
        t.assert_equal(-1, clone.tail_checkpoint_task);
        t.assert_equal(size_t(1), clone.checkpoints.size());
        prompt.clear();
        t.assert_equal(-1, prompt.tail_checkpoint_task);
        t.assert_true(prompt.checkpoints.empty());
    });
    t.test("prompt_tail_checkpoint_rejects_invalid_progress_without_mutation", [](testing & t) {
        server_prompt prompt;
        for (const auto & progress : std::vector<std::vector<int64_t>>{
                {0, 0, 0, 256}, {8, -1, 1, 256}, {8, 4, 4, 256}, {8, 5, 4, 256},
                {8, 4, 9, 256}, {8, 4, 8, 0}, {8, 4, 8, -1}}) {
            t.assert_true(!prompt.needs_tail_checkpoint(10, progress[0], progress[1], progress[2], progress[3]));
        }
        t.assert_true(!prompt.needs_tail_checkpoint(-1, 8, 4, 8, 256));
        const auto maximum = std::numeric_limits<int64_t>::max();
        t.assert_true(prompt.needs_tail_checkpoint(10, maximum, maximum - 4, maximum, 256));
        t.assert_equal(-1, prompt.tail_checkpoint_task);
    });
    t.test("selection_can_observe_a_declined_mutation_without_consuming_it",[](testing & t) {
        server_queue queue;
        std::promise<void> initial_read,after_cancel;
        auto first=initial_read.get_future(),second=after_cancel.get_future();
        bool clean_before=false,mutation_after=false,stopped=false;
        size_t cancellations=0,reads=0;
        queue.on_new_task([&](server_task && task,bool yielding) {
            if (yielding && task.type==SERVER_TASK_TYPE_SLOT_GET) {
                if (++reads==1) initial_read.set_value();else after_cancel.set_value();
                return true;
            }
            if (yielding) return false;
            if (task.type==SERVER_TASK_TYPE_CANCEL) {++cancellations;queue.terminate();}
            return true;
        });
        const auto post=[&](server_task_type type) {
            server_task task(type);task.id=queue.get_new_id();queue.post(std::move(task));
        };
        queue.on_update_slots([&] {
            queue.yield_to_queue([&] {
                post(SERVER_TASK_TYPE_NEXT_RESPONSE);post(SERVER_TASK_TYPE_SLOT_GET);
                first.wait();clean_before=!queue.has_pending_mutation();
                post(SERVER_TASK_TYPE_CANCEL);post(SERVER_TASK_TYPE_SLOT_GET);
                second.wait();mutation_after=queue.has_pending_mutation();
            });
        });
        post(SERVER_TASK_TYPE_NEXT_RESPONSE);
        queue.start_loop();stopped=queue.has_pending_mutation();
        t.assert_true(clean_before && mutation_after && stopped);
        t.assert_equal(size_t(2),reads);t.assert_equal(size_t(1),cancellations);
    });
    t.test("responses_keep_their_request_identity",[](testing & t) {
        server_response queue;
        queue.add_waiting_task_ids({1,2});
        queue.send(result(2));queue.send(result(1));
        auto own=queue.recv_with_timeout({1},0);
        if (!t.assert_true(own!=nullptr)) return;
        t.assert_equal(1,own->id);
        t.assert_true(queue.recv_with_timeout({1},0)==nullptr);
        auto peer=queue.recv_with_timeout({2},0);
        if (!t.assert_true(peer!=nullptr)) return;
        t.assert_equal(2,peer->id);
    });
    t.test("unrelated_responses_cannot_extend_a_polling_deadline",[](testing & t) {
        server_response queue;queue.add_waiting_task_ids({1,2});
        std::promise<void> started;auto ready=started.get_future();
        auto receiver=std::async(std::launch::async,[&] {
            const auto first=std::chrono::steady_clock::now();started.set_value();
            auto own=queue.recv_with_timeout({1},1);
            return std::make_pair(own==nullptr,std::chrono::steady_clock::now()-first);
        });
        ready.wait();
        const auto guard=std::chrono::steady_clock::now()+std::chrono::seconds(3);
        size_t sent=0;
        while (receiver.wait_for(std::chrono::milliseconds(0))!=std::future_status::ready &&
                std::chrono::steady_clock::now()<guard) {
            queue.send(result(2));++sent;
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        const bool expired_while_peer_active=receiver.wait_for(std::chrono::milliseconds(0))==std::future_status::ready;
        const auto received=receiver.get();
        t.assert_true(sent>=2);
        t.assert_true(received.first);
        t.assert_true(received.second>=std::chrono::milliseconds(700));
        t.assert_true("another request's traffic cannot postpone heartbeat/disconnect polling",expired_while_peer_active);
    });
    t.test("an_own_response_before_the_deadline_is_not_lost",[](testing & t) {
        server_response queue;queue.add_waiting_task_ids({1,2});
        auto producer=std::async(std::launch::async,[&] {
            for (int i=0;i<5;++i) {
                queue.send(result(2));std::this_thread::sleep_for(std::chrono::milliseconds(10));
            }
            queue.send(result(1));
        });
        auto own=queue.recv_with_timeout({1},1);producer.get();
        if (!t.assert_true(own!=nullptr)) return;
        t.assert_equal(1,own->id);
        for (int i=0;i<5;++i) {
            auto peer=queue.recv_with_timeout({2},0);
            if (!t.assert_true(peer!=nullptr)) return;
            t.assert_equal(2,peer->id);
        }
        t.assert_true(queue.recv_with_timeout({2},0)==nullptr);
    });
    return t.summary();
}
