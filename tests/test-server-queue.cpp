#include "../tools/server/server-queue.h"
#include "../src/llama-context.h"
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

static server_task_result_ptr result(int id) {
    struct response : server_task_result {
        json to_json() override { return json{{"id",id}}; }
    };
    auto value=std::make_unique<response>();value->id=id;return value;
}

int main() {
    testing t;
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
