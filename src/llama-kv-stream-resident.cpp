#include "llama-kv-stream-resident.h"
#include "llama-kv-stream-aggregate.h"
#include "llama-kv-stream-layer-lease.h"
#include "ggml-cpp.h"
#include "llama-kv-stream-writer.h"
#include "../ggml/src/ggml-kv-stream-device.h"
#include "../ggml/src/ggml-kv-stream-page-device.h"
#include "../ggml/src/ggml-kv-stream-copy.h"
#include "../ggml/src/ggml-kv-stream-registered-copy.h"
#include "llama-kv-stream-prefetch.h"
#include "llama-kv-stream-feedback.h"
#include "../ggml/src/ggml-cuda-graph.h"
#include "../ggml/src/ggml-backend-execution.h"
#include "llama-impl.h"
#include "llama-hparams.h"
#include "llama-cparams.h"

#include <cmath>
#include <cinttypes>
#include <chrono>
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <unordered_set>
#include <utility>

// Binding recreation must not make a new counter history look like an earlier runtime's history.
static std::atomic<uint64_t> next_feedback_epoch{1};
using resident_lease_ptr = std::unique_ptr<ggml_backend_memory_lease,decltype(&ggml_backend_memory_lease_free)>;
using resident_span_plan_ptr = std::unique_ptr<ggml_kv_stream_span_plan,decltype(&ggml_kv_stream_span_plan_free)>;
using resident_page_plan_ptr = std::unique_ptr<ggml_kv_stream_page_plan,decltype(&ggml_kv_stream_page_plan_free)>;
struct pending_resident_write;

struct llama_kv_stream_resident::implementation {
    llama_kv_stream_binding_view binding;
    std::shared_ptr<llama_kv_stream_content> content;
    ggml_backend_t backend = nullptr;
    resident_lease_ptr pool_lease{nullptr,ggml_backend_memory_lease_free};
    ggml_context_ptr context;
    llama_kv_stream_policy_layout layout;
    std::vector<uint32_t> physical_layers;
    std::vector<std::pair<ggml_tensor *, ggml_tensor *>> roots;
    ggml_tensor * stage[2] = {};
    ggml_kv_stream_layout page, conversion;
    ggml_tensor * converted[2] = {};
    bool fallback = false;
    bool native_graph_attention = false;
    bool resumed_decode = false;
    size_t prefill_scratch_bytes = 0;
    std::vector<llama_kv_stream_rows> ranges;
    std::vector<llama_kv_stream_rows> layer_ranges{{0,ggml_kv_stream_operand::k,0,0},{0,ggml_kv_stream_operand::v,0,0}};
    size_t active = 0, bytes = 0, calls = 0;
    size_t attention_calls = 0;
    uint64_t generation = 0, epoch = 0;
    bool initialized = false, valid = false, busy = false, poisoned = false;
    uint64_t residency_revision = 1;
    ggml_backend_cuda_graph_is_capturing_t query_capture = nullptr;
    // Cached writer graphs retire before their leased workspace is released.
    std::unique_ptr<ggml_backend_memory_lease,decltype(&ggml_backend_memory_lease_free)>
        writer_lease{nullptr,ggml_backend_memory_lease_free};
    uintptr_t writer_base = 0;
    size_t writer_bytes = 0;
    std::unique_ptr<llama_kv_stream_writer> writer;
    llama_kv_stream_write_stats write_stats;
    const ggml_kv_stream_copy_ops * copy_ops = nullptr;
    const ggml_kv_stream_registered_copy_ops * registered_copy_ops = nullptr;
    std::shared_ptr<void> prepared_copies;
    std::shared_ptr<llama_kv_stream_host> copy_source;
    llama_kv_stream_ring_cache retained;
    struct prefetch_sequence {
        llama_kv_stream_prefetch_plan plan;
        std::shared_ptr<const llama_kv_stream_ring_guard> ring_guard;
        std::vector<uint32_t> layers;
        std::vector<resident_span_plan_ptr> span_plans;
        std::vector<uint8_t> resident_dirty, feedback_layer_sampled;
        size_t active = 0, padded = 0, span = 0, stable = 0, next = 0;
        uint64_t generation = 0, epoch = 0;
        bool started = false, feedback_valid = true, primed = false, measurement_active = false;
        uint32_t queries = 0;
        bool profile = false;
        bool decode = false;
        bool read_only = false, reused_pending = false;
        llama_kv_stream_prefetch_stats stats;
    };
    std::unique_ptr<prefetch_sequence> sequence;
    std::vector<std::shared_ptr<pending_resident_write>> pending_writes;
    llama_kv_stream_prefetch_stats finished_sequence;
    bool measuring = false;
    size_t bounded_span = 32, feedback_pages = 0;
    uint32_t feedback_queries = 0;
    uint64_t feedback_generation = 0, feedback_epoch = 0;
    std::vector<uint32_t> feedback_layers;
    llama_kv_stream_feedback_window window;
    llama_kv_stream_span_tuner tuner;
    llama_kv_stream_feedback_sampler sampler;
    ggml_kv_stream_copy_feedback last_feedback;
    struct pending_feedback {
        uint64_t id = 0, epoch = 0;
        size_t span = 0;
        uint32_t queries = 0;
        double elapsed_ms = 0;
    };
    std::array<pending_feedback,ggml_kv_stream_feedback_slots::capacity> feedback_pending{};
    std::chrono::steady_clock::time_point run_started;
    // Destroy the copy queue before tensor metadata and authoritative host storage.
    std::unique_ptr<void,void(*)(void*)> copies{nullptr,nullptr};

    bool capturing() const { return query_capture && query_capture(backend); }
    // A return to the same extent after streaming must not resurrect a previous resident capture.
    bool enter_streamed() {
        if (residency_revision == UINT64_MAX) return false;
        ++residency_revision; return true;
    }

    // Only future layers' mutable suffixes may change while historical DMA remains in flight.
    bool tail_valid(const std::vector<llama_kv_stream_write_span> & spans, bool generated) const {
        const auto & seq = *sequence;
        for (const auto & span : spans) {
            const auto found = std::find(seq.layers.begin()+seq.next,seq.layers.end(),span.layer);
            if (found == seq.layers.end() || (generated ? span.data != nullptr : span.data == nullptr) || !span.bytes ||
                    (span.operand != ggml_kv_stream_operand::k && span.operand != ggml_kv_stream_operand::v)) return false;
            const size_t stride = span.operand == ggml_kv_stream_operand::k ? page.k_token_bytes : page.v_token_bytes;
            if (span.offset%stride || span.bytes%stride || span.offset/stride < seq.stable ||
                    span.offset/stride > seq.active || span.bytes/stride > seq.active-span.offset/stride) return false;
        }
        return true;
    }

    // Publish the new content identity only after the complete K/V transaction succeeds.
    void tail_committed(const std::vector<llama_kv_stream_write_span> & spans) {
        auto & seq = *sequence;
        const bool tracked = feedback_generation == seq.generation && feedback_epoch == seq.epoch;
        for (const auto & span : spans) {
            const size_t index = size_t(std::find(seq.layers.begin()+seq.next,seq.layers.end(),span.layer)-seq.layers.begin());
            const size_t stride = span.operand == ggml_kv_stream_operand::k ? page.k_token_bytes : page.v_token_bytes;
            if (span.offset/stride < placement(span.layer).planes.tokens) seq.resident_dirty[index] = true;
            GGML_ASSERT(retained.invalidate_rows(span.layer,span.offset/stride,span.bytes/stride));
        }
        seq.generation = content->generation(); seq.epoch = content->mirror_epoch(); valid = false;
        if (tracked) { feedback_generation = seq.generation; feedback_epoch = seq.epoch; }
    }

    // Discard both counter continuity and timing trials after unknown content or execution changes.
    void reset_feedback() {
        window.reset(next_feedback_epoch.fetch_add(1,std::memory_order_relaxed)); tuner.reset(); sampler.reset(); last_feedback = {};
        feedback_pending = {};
        feedback_generation = feedback_epoch = 0;
    }
    // Poll without waiting; an old or cancelled snapshot can free storage but cannot train a new epoch.
    void collect_feedback(bool accept = true) {
        if (!measuring || !copies || copy_ops->version < 5) return;
        ggml_kv_stream_copy_snapshot snapshot;
        while (copy_ops->poll_feedback(copies.get(),&snapshot)) {
            auto found = std::find_if(feedback_pending.begin(),feedback_pending.end(),
                [&](const auto & entry) { return entry.id == snapshot.id; });
            if (found == feedback_pending.end()) continue;
            const auto entry = *found; *found = {};
            if (!accept || entry.epoch != window.snapshot().epoch) continue;
            if (!window.add(snapshot.value) || !sampler.observe(snapshot.value.samples,snapshot.value.misses)) {
                reset_feedback(); continue;
            }
            last_feedback = snapshot.value;
            const size_t slots = binding.initial_policy.ring_slots, bounded = std::min(slots,bounded_span);
            if (entry.queries == 1 && bounded < slots && (entry.span == bounded || entry.span >= slots))
                tuner.observe(entry.elapsed_ms,entry.span == bounded);
        }
    }
    void prepare_feedback(size_t tokens, uint32_t queries, const std::vector<uint32_t> & layers) {
        if (!measuring) return;
        const size_t pages = (tokens-1)/page.tokens+1;
        if (feedback_generation != content->generation() || feedback_epoch != content->mirror_epoch() ||
                pages != feedback_pages || queries != feedback_queries || layers != feedback_layers) reset_feedback();
        feedback_pages = pages; feedback_queries = queries; feedback_layers = layers;
        feedback_generation = content->generation(); feedback_epoch = content->mirror_epoch();
        collect_feedback();
    }
    // Only successful complete executions train the policy or end-to-end span trials.
    void record_feedback(size_t span) {
        if (!measuring) return;
        const uint64_t id = copy_ops->feedback_id(copies.get());
        if (id) {
            const auto found = std::find_if(feedback_pending.begin(),feedback_pending.end(),[](const auto & entry) { return !entry.id; });
            // The backend also has two slots; never replace metadata for an uncollected result.
            GGML_ASSERT(found != feedback_pending.end());
            *found = {id,window.snapshot().epoch,span,feedback_queries,
                std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-run_started).count()};
        }
        feedback_generation = content->generation(); feedback_epoch = content->mirror_epoch();
        collect_feedback();
    }

    // Reuse event resources only while their retained host allocation still matches the cache.
    bool ensure_copies(size_t slots) {
        const auto host = content->host();
        if (copies && copy_source != host) {
            if (measuring) reset_feedback();
            copies.reset(); copy_source.reset();
        }
        if (copies) return true;
        copy_source.reset();
        auto * reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(backend));
        auto get = reinterpret_cast<ggml_kv_stream_copy_ops_get>(ggml_backend_reg_get_proc_address(reg,"ggml_backend_kv_stream_copy_ops"));
        copy_ops = get ? get() : nullptr;
        if (!copy_ops || copy_ops->version < 2 || !copy_ops->enqueue_span || !copy_ops->stats) return false;
        if (prepared_copies && (copy_ops->version < 11 || !copy_ops->create_prepared)) return false;
        void * queue = nullptr;
        registered_copy_ops = nullptr;
        if (host->demand_backed()) {
            auto get_registered = reinterpret_cast<ggml_kv_stream_registered_copy_ops_get>(
                ggml_backend_reg_get_proc_address(reg,"ggml_backend_kv_stream_registered_copy_ops"));
            registered_copy_ops = get_registered ? get_registered() : nullptr;
            llama_kv_stream_host_layer first;
            if (!registered_copy_ops || !registered_copy_ops->version || !registered_copy_ops->create ||
                    !registered_copy_ops->enqueue || !host->layer(0,first)) return false;
            queue = registered_copy_ops->create(backend,prepared_copies.get(),binding.buffer,
                {first.k,host->bytes()},binding.config.shape,slots);
        } else {
            queue = prepared_copies ? copy_ops->create_prepared(backend,prepared_copies.get(),
                binding.buffer,host->buffer(),binding.config.shape,slots) :
                copy_ops->create(backend,binding.buffer,host->buffer(),binding.config.shape,slots);
        }
        copies = decltype(copies)(queue,copy_ops->free);
        if (!copies) return false;
        if (measuring && (copy_ops->version < 10 || !copy_ops->measure || !copy_ops->acquire_span || !copy_ops->release_span ||
                !copy_ops->feedback_id || !copy_ops->poll_feedback ||
                !copy_ops->begin_with_feedback || !copy_ops->enqueue_span_with_feedback || !copy_ops->probe_layer ||
                !copy_ops->measure(copies.get(),true))) { copies.reset(); return false; }
        copy_source = host; return true;
    }

    bool enqueue_registered(size_t slot, const void * k, const void * v, size_t live, size_t padded, bool eligible) {
        if (!copy_source || !registered_copy_ops) return false;
        try {
            std::vector<llama_kv_stream_host_range> keys, values;
            if (!copy_source->address_ranges(k,live*page.k_token_bytes,keys) ||
                    !copy_source->address_ranges(v,live*page.v_token_bytes,values)) return false;
            std::vector<ggml_kv_stream_registered_copy_fragment> k_parts, v_parts;
            for (const auto & range : keys) k_parts.push_back({range.buffer.get(),range.offset,range.bytes});
            for (const auto & range : values) v_parts.push_back({range.buffer.get(),range.offset,range.bytes});
            return registered_copy_ops->enqueue(copies.get(),slot,k_parts.data(),k_parts.size(),
                v_parts.data(),v_parts.size(),live,padded,eligible);
        } catch (const std::bad_alloc &) { return false; }
    }

    // Unknown cache mutations invalidate queued snapshots; authorized tail writes update these tokens.
    bool sequence_valid() const {
        return sequence && sequence->generation == content->generation() && sequence->epoch == content->mirror_epoch();
    }

    // Fill free physical slots in demand order, but do not copy an unready mutable tail.
    bool fill_sequence(bool newly_ready = false) {
        auto & seq = *sequence;
        const auto submit = [&](size_t index) {
            const auto & r = *seq.plan.request(index);
            if (r.submitted || !seq.plan.can_submit(r)) return true;
            bool reuse=seq.read_only && r.stable && retained.size();
            for (size_t i=0;reuse && i<r.pages;++i) {
                const size_t first=r.first+i*page.tokens;
                reuse=retained.contains(r.slot+i,seq.layers[r.layer],first,std::min(page.tokens,seq.active-first));
            }
            if (reuse) {
                if (!seq.plan.mark_submitted(index,true)) return false;
                seq.stats.reused_pages+=r.pages;
                seq.stats.reused_bytes+=std::min(r.tokens,seq.active-r.first)*(page.k_token_bytes+page.v_token_bytes);
                return true;
            }
            if (!seq.started) {
                if (!ensure_copies(binding.initial_policy.ring_slots)) return false;
                if (!(measuring ? copy_ops->begin_with_feedback(copies.get(),seq.profile) : copy_ops->begin(copies.get()))) return false;
                seq.started = true;
                seq.measurement_active=measuring && seq.profile && copy_ops->feedback_id(copies.get());
                seq.reused_pending=false;
            }
            // Cached reads have no upload record. The existing producer fence protects later slot overwrites.
            if (seq.reused_pending) {
                if (!copy_ops->fence_producer(copies.get())) return false;
                seq.reused_pending=false;
            }
            bool feedback_eligible=r.stable;
            if (measuring) {
                const bool first=!seq.feedback_layer_sampled[r.layer];
                feedback_eligible=seq.measurement_active && sampler.select(first,feedback_eligible);
                if (feedback_eligible) {
                    seq.feedback_layer_sampled[r.layer]=true;
                    ++seq.stats.feedback_uploads;
                }
            }
            llama_kv_stream_host_layer host;
            if (!content->host()->layer(seq.layers[r.layer],host)) return false;
            const size_t live = std::min(r.tokens,seq.active-r.first);
            const void * k = static_cast<const char *>(host.k)+r.first*page.k_token_bytes;
            const void * v = static_cast<const char *>(host.v)+r.first*page.v_token_bytes;
            if (retained.size() && !retained.invalidate(r.slot,r.pages)) return false;
            const bool queued = registered_copy_ops ? enqueue_registered(r.slot,k,v,live,r.tokens,feedback_eligible) :
                measuring ? copy_ops->enqueue_span_with_feedback(copies.get(),r.slot,k,v,live,r.tokens,feedback_eligible) :
                copy_ops->enqueue_span(copies.get(),r.slot,k,v,live,r.tokens);
            if (!queued) return false;
            for (size_t i=0;retained.size() && i<r.pages;++i) {
                const size_t first=r.first+i*page.tokens;
                if (!retained.record(r.slot+i,seq.layers[r.layer],first,std::min(page.tokens,seq.active-first))) return false;
            }
            if (!seq.plan.mark_submitted(index)) return false;
            seq.stats.max_layer_distance = std::max(seq.stats.max_layer_distance,r.layer-seq.next);
            return true;
        };
        // Only layer entry changes readiness of existing reservations; refill checks only newly added requests.
        if (newly_ready) for (size_t i = 0; i < seq.plan.pending(); ++i) if (!submit(i)) return false;
        llama_kv_stream_prefetch_request r;
        for (;;) {
            size_t limit=SIZE_MAX;
            if (seq.read_only && retained.size()) {
                if (!seq.plan.preview(r)) break;
                const auto hit=[&](size_t i) {
                    const size_t first=r.first+i*page.tokens;
                    return retained.contains(r.slot+i,seq.layers[r.layer],first,std::min(page.tokens,seq.active-first));
                };
                const bool reused=hit(0);
                for (limit=1;limit<r.pages && hit(limit) == reused;++limit) {}
            }
            if (!seq.plan.reserve(r,limit)) break;
            seq.stats.peak_pages = std::max(seq.stats.peak_pages,seq.plan.used());
            if (!submit(seq.plan.pending()-1)) return false;
        }
        return true;
    }

    // Retire pending DMA before releasing the logical session, including failure/cancellation.
    void stop_sequence(bool success = false) {
        if (!sequence) return;
        finished_sequence = sequence->stats;
        if (sequence->started) {
            copy_ops->drain(copies.get());
            const auto copied = copy_ops->stats(copies.get());
            finished_sequence.copy_bytes = copied.bytes; finished_sequence.copy_calls = copied.calls;
        }
        if (success) retained.advance(content->generation(),content->mirror_epoch());
        else retained.clear();
        if (measuring && !sequence->read_only) {
            if (success && sequence->started && sequence->feedback_valid && sequence->profile) {
                if (sequence->measurement_active) record_feedback(sequence->span);
            } else reset_feedback();
        }
        finished_sequence.pending_pages = 0;
        if (copies && copy_source != content->host()) { copies.reset(); copy_source.reset(); }
        sequence.reset();
        pending_writes.clear();
    }

    // Storage encoding must match the fixed device layout; replacement alone cannot change it.
    bool compatible() const {
        const auto host = content->host();
        const auto & a = binding.config.shape;
        const auto & b = host->config().shape;
        bool mapped = physical_layers.size() == host->config().layers;
        if (physical_layers.empty()) {
            mapped = binding.config.caches.empty() && binding.config.layers == host->config().layers;
            for (const auto & cache : binding.config.caches) {
                if (cache.id == host->cache_id() && cache.layers == host->config().layers) mapped = true;
            }
        }
        return binding.cache_id == host->cache_id() && mapped &&
            a.type_k == b.type_k && a.type_v == b.type_v && a.head_dim_k == b.head_dim_k &&
            a.head_dim_v == b.head_dim_v && a.heads == b.heads && a.page_tokens == b.page_tokens && a.alignment == b.alignment;
    }

    const llama_kv_stream_policy_layer & placement(uint32_t local) const {
        return layout.layers[physical_layers[local]];
    }

    // Refresh only the capacity assigned to each layer; concentrated layouts may assign zero rows.
    bool refresh(size_t padded, uint32_t only_layer = UINT32_MAX, bool defer_clean_sync = false) {
        const auto host = content->host();
        if (host->demand_backed() && !host->prepare(padded)) return false;
        const bool cold = !initialized;
        const auto start_us = cold ? ggml_time_us() : 0;
        bytes = calls = 0;
        bool drained=false;
        const auto drain=[&]() { if (!drained) { ggml_backend_synchronize(backend); drained=true; } };
        if (cold || !defer_clean_sync) drain();
        const auto drained_us = cold ? ggml_time_us() : 0;
        if (!initialized) {
            if (!content->reset_mirror()) return false;
            initialized = true;
        }
        auto & selected = only_layer == UINT32_MAX ? ranges : layer_ranges;
        for (auto & range : selected) {
            if (only_layer != UINT32_MAX) range.layer = only_layer;
            range.count = std::min(padded, placement(range.layer).planes.tokens);
        }
        const auto upload_start_us = cold ? ggml_time_us() : 0;
        if (!content->flush(selected, [&](const llama_kv_stream_copy_span & span) {
            drain();
            const bool value = span.rows.operand == ggml_kv_stream_operand::v;
            const auto & planes = placement(span.rows.layer).planes;
            const size_t stride = value ? planes.v_token_bytes : planes.k_token_bytes;
            auto * root = value ? roots[span.rows.layer].second : roots[span.rows.layer].first;
            if (host->demand_backed()) {
                if (!host->upload(backend,root,span.rows.first*stride,span.data,span.bytes,calls)) return false;
                ggml_backend_synchronize(backend);
            } else {
                ggml_backend_tensor_set(root, span.data, span.rows.first*stride, span.bytes);
                ++calls;
            }
            bytes += span.bytes;
            return true;
        })) return false;
        // Measure first-use mirror refill without adding a wait to its existing synchronous copies.
        if (cold) {
            const auto end_us = ggml_time_us();
            LLAMA_LOG_WARN("KV_reload: bytes=%zu calls=%zu padded_rows=%zu drain_us=%lld upload_us=%lld begin_us=%lld end_us=%lld\n",
                bytes,calls,padded,static_cast<long long>(drained_us-start_us),static_cast<long long>(end_us-upload_start_us),
                static_cast<long long>(start_us),static_cast<long long>(end_us));
        }
        return true;
    }

    // Ordinary CUDA attention needs padded keys, but every padded row must remain resident.
    bool extent(size_t tokens, size_t & padded) const {
        if (poisoned || !compatible() || !tokens || tokens > content->host()->config().context_tokens || tokens > size_t(INT32_MAX) - 255) return false;
        padded = (tokens + 255)/256*256;
        for (uint32_t local = 0; local < physical_layers.size(); ++local) if (padded > placement(local).planes.tokens) return false;
        return padded <= content->host()->layout().tokens;
    }

    // Describe token-major heads using the same strides as the original resident fast path.
    ggml_tensor descriptor(uint32_t layer, bool value, size_t padded) const {
        ggml_tensor tensor = *(value ? roots[layer].second : roots[layer].first);
        const auto & shape = binding.config.shape;
        const auto & planes = placement(layer).planes;
        tensor.ne[0] = value ? shape.head_dim_v : shape.head_dim_k;
        tensor.ne[1] = int64_t(padded);
        tensor.ne[2] = shape.heads;
        tensor.ne[3] = 1;
        tensor.nb[1] = value ? planes.v_token_bytes : planes.k_token_bytes;
        tensor.nb[2] = value ? planes.v_row_bytes : planes.k_row_bytes;
        tensor.nb[3] = value ? planes.v_bytes : planes.k_bytes;
        return tensor;
    }
};

// Reuse the existing optional copy adapter; enabling diagnostics does not alter default spans.
bool llama_kv_stream_resident::configure_feedback(bool enable, size_t bounded) {
    auto & s = *impl;
    if (s.busy || s.sequence || s.capturing() || !bounded) return false;
    if (enable && (!s.ensure_copies(s.binding.initial_policy.ring_slots) || s.copy_ops->version < 10 || !s.copy_ops->release_span ||
            !s.copy_ops->measure || !s.copy_ops->poll_feedback || !s.copy_ops->feedback_id || !s.copy_ops->acquire_span ||
            !s.copy_ops->begin_with_feedback || !s.copy_ops->enqueue_span_with_feedback || !s.copy_ops->probe_layer)) return false;
    if (s.copies && s.copy_ops->version >= 4 && !s.copy_ops->measure(s.copies.get(),enable)) return false;
    s.measuring = enable; s.bounded_span = bounded; s.reset_feedback();
    return true;
}

bool llama_kv_stream_resident::configure_native_graph_attention(bool enable) {
    auto & s = *impl;
    if (s.busy || s.sequence || s.capturing()) return false;
    auto * reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(s.backend));
    auto get = reinterpret_cast<ggml_kv_stream_partial_ops_get>(ggml_backend_reg_get_proc_address(reg,"ggml_backend_kv_stream_partial_ops"));
    if (enable && (!get || !get() || get()->version < 4 || !get()->direct)) return false;
    s.native_graph_attention = enable; return true;
}
bool llama_kv_stream_resident::configure_resumed_decode(bool enable) {
    auto & s = *impl;
    if (s.busy || s.sequence || s.capturing()) return false;
    s.resumed_decode = enable; return true;
}
bool llama_kv_stream_resident::configure_prefill_workspace(size_t bytes) {
    auto & s=*impl;
    if (s.busy || s.sequence || s.capturing() || bytes > SIZE_MAX-s.content->host()->layout().bytes) return false;
    if (bytes) {
        auto get=reinterpret_cast<ggml_kv_stream_partial_ops_get>(ggml_backend_reg_get_proc_address(
            ggml_backend_dev_backend_reg(ggml_backend_get_device(s.backend)),"ggml_backend_kv_stream_partial_ops"));
        if (!get || !get() || get()->version < 13 || !get()->prefill_workspace || !get()->resume_plan ||
                !get()->resume || !get()->resume_spans) return false;
    }
    s.prefill_scratch_bytes=bytes; return true;
}
size_t llama_kv_stream_resident::suggested_span_pages() const noexcept {
    (void) feedback();
    const auto & s = *impl;
    return s.tuner.bounded() ? std::min(size_t(s.binding.initial_policy.ring_slots),s.bounded_span) : s.binding.initial_policy.ring_slots;
}
llama_kv_stream_feedback llama_kv_stream_resident::feedback() const noexcept {
    auto & s = *impl;
    if (!s.measuring || s.busy || (s.sequence && !s.sequence->primed)) return {};
    const bool current = s.feedback_generation == s.content->generation() && s.feedback_epoch == s.content->mirror_epoch();
    s.collect_feedback(current);
    if (!current) return {};
    return s.window.snapshot();
}
ggml_kv_stream_copy_feedback llama_kv_stream_resident::copy_feedback() const noexcept {
    return feedback().available ? impl->last_feedback : ggml_kv_stream_copy_feedback{};
}
bool llama_kv_stream_resident::advance_feedback_identity() {
    auto & s=*impl;
    if (s.busy || s.sequence || s.capturing()) return false;
    if (s.measuring) {
        s.feedback_generation=s.content->generation();
        s.feedback_epoch=s.content->mirror_epoch();
    }
    return true;
}
// Reading feedback never advances the accepted policy cursor or changes device addresses.
bool llama_kv_stream_resident::recommend_policy(const llama_kv_stream_policy_state & previous, size_t tokens,
        uint32_t queries, llama_kv_stream_policy_decision & decision, bool decode_feedback, bool uniform_prefill) const {
    if (impl->busy || (impl->sequence && !impl->sequence->primed)) return false;
    const bool same = decode_feedback && (queries==1 || (impl->binding.config.double_buffer && queries>0 && queries<=8)) && tokens &&
        (tokens-1)/impl->page.tokens+1 == impl->feedback_pages && queries == impl->feedback_queries;
    return llama_kv_stream_policy_step(impl->binding.config,previous,
            {tokens,queries,same ? feedback() : llama_kv_stream_feedback{},uniform_prefill},decision).status == llama_kv_stream_policy_status::success;
}

// External captures must be retired before their binding execution pins are returned.
llama_kv_stream_resident::~llama_kv_stream_resident() = default;

// Establish a serial execution order and the host prefix that is already immutable for every layer.
bool llama_kv_stream_resident::begin_sequence(const std::vector<uint32_t> & layers, size_t active,
        size_t span, size_t stable, llama_kv_stream_feedback_context feedback_context,
        std::shared_ptr<const llama_kv_stream_ring_guard> ring_guard, bool defer_clean_sync) {
    auto & s = *impl;
    if (s.busy || s.sequence || s.capturing() || s.poisoned || !s.compatible() || layers.empty() || layers.size() > s.physical_layers.size() || !active || !span ||
            active > size_t(INT32_MAX)-255 || active > s.content->host()->config().context_tokens) return false;
    if (s.measuring) s.run_started = std::chrono::steady_clock::now();
    (void) feedback();
    auto * reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(s.backend));
    auto partial_ops = reinterpret_cast<ggml_kv_stream_partial_ops_get>(ggml_backend_reg_get_proc_address(reg,"ggml_backend_kv_stream_partial_ops"));
    auto copy_ops = reinterpret_cast<ggml_kv_stream_copy_ops_get>(ggml_backend_reg_get_proc_address(reg,"ggml_backend_kv_stream_copy_ops"));
    if (!partial_ops || !partial_ops() || !copy_ops || !copy_ops() || copy_ops()->version < 2) return false;
    if (ring_guard) {
        const auto & held = ring_guard->ring_layout();
        const auto & ring = s.layout.ring;
        if (ring_guard->pool_buffer() != s.binding.buffer ||
                ring_guard->blocked_slots().size() != s.binding.initial_policy.ring_slots ||
                held.bytes != ring.bytes || held.tokens != ring.tokens ||
                held.k_token_bytes != ring.k_token_bytes || held.v_token_bytes != ring.v_token_bytes ||
                held.v_offset != ring.v_offset) return false;
    }
    if (stable == SIZE_MAX) stable = active;
    if (stable > active) return false;
    if (feedback_context.read_only && (!feedback_context.decode || !feedback_context.query_tokens || stable != active ||
            !s.resumed_decode || ring_guard || copy_ops()->version < 8 || !copy_ops()->fence_producer)) return false;
    try {
        auto seq = std::make_unique<implementation::prefetch_sequence>();
        seq->ring_guard = std::move(ring_guard);
        seq->layers = layers; seq->resident_dirty.resize(layers.size(),false); seq->feedback_layer_sampled.resize(layers.size(),false);
        seq->span_plans.reserve(layers.size());
        seq->active = active; seq->padded = (active+255)/256*256; seq->span = span; seq->stable = stable;
        seq->queries = feedback_context.query_tokens;
        seq->decode = feedback_context.decode;
        seq->read_only = feedback_context.read_only;
        std::vector<size_t> prefixes;
        for (size_t i = 0; i < layers.size(); ++i) {
            if (layers[i] >= s.physical_layers.size() || std::find(layers.begin(),layers.begin()+i,layers[i]) != layers.begin()+i) return false;
            prefixes.push_back(std::min(seq->padded,s.placement(layers[i]).planes.tokens));
            const size_t immutable = stable == active ? seq->padded : stable/s.page.tokens*s.page.tokens;
            seq->profile |= !feedback_context.read_only && feedback_context.decode && (seq->queries==1 || (s.binding.config.double_buffer && seq->queries>0 && seq->queries<=8)) && prefixes.back() < immutable;
        }
        const std::vector<uint8_t> empty;
        const auto & blocked = seq->ring_guard ? seq->ring_guard->blocked_slots() : empty;
        const bool streamed = std::any_of(prefixes.begin(), prefixes.end(),
            [&](size_t prefix) { return prefix < seq->padded; });
        if (streamed && !blocked.empty() && std::none_of(blocked.begin(), blocked.end(),
                [](uint8_t value) { return value == 0; })) return false;
        // Keep another encoded wave queued while wide prefill consumes the first.
        const size_t slots=s.binding.initial_policy.ring_slots;
        const bool pipeline=!feedback_context.decode && feedback_context.query_tokens >= 128 && s.prefill_scratch_bytes &&
            copy_ops()->version >= 10 && copy_ops()->acquire_span && copy_ops()->release_span;
        const size_t transfer_span=pipeline ? std::min(span,slots/2+slots%2) : span;
        if (!seq->plan.start(prefixes,active,seq->padded,s.page.tokens,slots,transfer_span,stable,blocked)) return false;
        seq->stats.feedback_stride=s.sampler.stride();
        if (seq->profile) s.sampler.begin_run();
        if (streamed && !s.enter_streamed()) return false;
        if (!s.writer_lease) release_write_workspace();
        const bool feedback_tracked=s.feedback_generation == s.content->generation() &&
            s.feedback_epoch == s.content->mirror_epoch();
        s.busy = true; s.valid = false;
        struct guard { bool & busy; ~guard() { busy = false; } } operation{s.busy};
        if (!s.refresh(seq->padded,UINT32_MAX,defer_clean_sync)) return false;
        if (seq->ring_guard) s.retained.clear();
        if (seq->read_only && !s.retained.size() && !s.retained.reset(s.binding.initial_policy.ring_slots,s.page.tokens)) return false;
        s.retained.synchronize(s.content->generation(),s.content->mirror_epoch());
        seq->generation = s.content->generation(); seq->epoch = s.content->mirror_epoch();
        if (feedback_tracked) {
            s.feedback_generation=seq->generation;
            s.feedback_epoch=seq->epoch;
        }
        s.sequence = std::move(seq);
        if (!s.fill_sequence()) { s.stop_sequence(); return false; }
        return true;
    } catch (const std::bad_alloc &) { s.stop_sequence(); return false; }
}

bool llama_kv_stream_resident::prime_sequence(const std::vector<uint32_t> & layers, size_t active,
        size_t span, size_t stable, llama_kv_stream_feedback_context feedback_context,
        std::shared_ptr<const llama_kv_stream_ring_guard> ring_guard) {
    if (!begin_sequence(layers,active,span,stable,feedback_context,std::move(ring_guard),true)) return false;
    impl->sequence->primed = true;
    impl->sequence->stats.primed = true;
    return true;
}

bool llama_kv_stream_resident::adopt_sequence(const std::vector<uint32_t> & layers, size_t active,
        size_t span, size_t stable, llama_kv_stream_feedback_context feedback_context,
        std::shared_ptr<const llama_kv_stream_ring_guard> ring_guard) {
    auto & s=*impl;
    if (stable == SIZE_MAX) stable=active;
    if (s.busy || s.capturing() || s.poisoned || !s.sequence || !s.sequence->primed) return false;
    if (!s.sequence_valid()) { s.stop_sequence(); return false; }
    auto & seq=*s.sequence;
    const bool flexible=seq.queries == 0;
    if (seq.next || seq.layers != layers || (!flexible && seq.active != active) || seq.span != span || seq.stable != stable ||
            (!flexible && seq.queries != feedback_context.query_tokens) || seq.decode != feedback_context.decode ||
            seq.read_only != feedback_context.read_only ||
            seq.ring_guard != ring_guard) return false;
    if (flexible) {
        if (!feedback_context.query_tokens || !seq.plan.retarget(active)) return false;
        seq.active=active;
        seq.queries=feedback_context.query_tokens;
    }
    seq.primed = false;
    seq.stats.primed = false;
    seq.stats.adopted = true;
    if (s.measuring) s.run_started=std::chrono::steady_clock::now();
    return true;
}

// Only unconsumed tail rows may change while stable historical spans are in flight.
bool llama_kv_stream_resident::publish_sequence_tail(const std::vector<llama_kv_stream_write_span> & spans) {
    auto & s = *impl;
    if (s.busy || s.capturing() || !s.sequence) return false;
    if (!s.sequence_valid()) { s.stop_sequence(); return false; }
    if (!s.tail_valid(spans,false)) return false;
    llama_kv_stream_write write;
    if (!s.content->prepare(spans,write) || !s.content->commit(write)) return false;
    s.tail_committed(spans);
    return true;
}

// Caller may cancel only between owner-thread layer calls.
void llama_kv_stream_resident::cancel_sequence() { if (!impl->busy) impl->stop_sequence(); }
bool llama_kv_stream_resident::sequence_active() const noexcept { return bool(impl->sequence); }
llama_kv_stream_prefetch_stats llama_kv_stream_resident::sequence_stats() const noexcept {
    const auto & s = *impl;
    if (!s.sequence) return s.finished_sequence;
    auto result = s.sequence->stats; result.pending_pages = s.sequence->plan.used();
    if (s.sequence->started) {
        auto copy = s.copy_ops->stats(s.copies.get()); result.copy_bytes = copy.bytes; result.copy_calls = copy.calls;
    }
    for (size_t i = 0; i < s.sequence->plan.pending(); ++i) {
        const auto * r = s.sequence->plan.request(i);
        if (!r->submitted) continue;
        for (size_t page = 0; page < r->pages; ++page) result.ready_pages += r->reused ||
            (s.sequence->started && s.copy_ops->ready(s.copies.get(),r->slot+page));
    }
    const auto * front = s.sequence->plan.front();
    result.demand_ready = front && front->submitted && (front->reused ||
        (s.sequence->started && s.copy_ops->ready(s.copies.get(),front->slot)));
    return result;
}

// Construct only metadata and borrowed tensor bindings; do not copy or clear device memory in the factory.
std::unique_ptr<llama_kv_stream_resident> llama_kv_stream_resident::create(
        const llama_kv_stream_binding_view & binding, std::shared_ptr<llama_kv_stream_content> content, ggml_backend_t backend,
        const llama_kv_stream_policy_state * placement, std::shared_ptr<void> prepared_copies) {
    if (!content || !backend || !binding.lease || !binding.buffer || !binding.base || binding.capacity != binding.config.pool_bytes ||
            binding.capacity > ggml_backend_buffer_get_size(binding.buffer) ||
            binding.base != ggml_backend_buffer_get_base(binding.buffer) ||
            !ggml_backend_supports_buft(backend, ggml_backend_buffer_get_type(binding.buffer))) return {};
    const auto & shape = binding.config.shape;
    if (shape.page_tokens <= 0 || shape.page_tokens % 256 || shape.head_dim_k > INT32_MAX ||
            shape.head_dim_v > INT32_MAX || shape.heads > INT32_MAX) return {};
    try {
        std::unique_ptr<llama_kv_stream_resident> result(new llama_kv_stream_resident);
        result->impl = std::make_unique<implementation>();
        auto & s = *result->impl;
        s.binding = binding; s.content = std::move(content); s.backend = backend;
        s.prepared_copies = std::move(prepared_copies);
        s.pool_lease.reset(ggml_backend_memory_lease_retain(binding.lease));
        if (!s.pool_lease) return {};
        if (placement) s.binding.initial_policy = *placement;
        const auto & state = s.binding.initial_policy;
        if (size_t(state.decode_active_pages) > SIZE_MAX/size_t(shape.page_tokens)) return {};
        if (!s.compatible() || llama_kv_stream_policy_layout_make(binding.config, state,
                size_t(state.decode_active_pages)*size_t(shape.page_tokens), s.layout).status != llama_kv_stream_policy_status::success) return {};
        const size_t host_layers = s.content->host()->config().layers;
        s.physical_layers.reserve(host_layers);
        for (uint32_t physical = 0; physical < s.layout.layers.size(); ++physical) {
            const auto & entry = s.layout.layers[physical];
            if (s.binding.config.caches.empty() || entry.cache_id == s.content->host()->cache_id()) {
                if (entry.cache_layer != s.physical_layers.size()) return {};
                s.physical_layers.push_back(physical);
            }
        }
        if (s.physical_layers.size() != host_layers) return {};
        s.fallback = state.budget.page.attention == ggml_kv_stream_attention::f16;
        s.conversion = state.budget.page.conversion;
        auto * reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(backend));
        s.query_capture = reinterpret_cast<ggml_backend_cuda_graph_is_capturing_t>(
            ggml_backend_reg_get_proc_address(reg,"ggml_backend_cuda_graph_is_capturing"));
        auto get = reinterpret_cast<ggml_kv_stream_partial_ops_get>(ggml_backend_reg_get_proc_address(reg,"ggml_backend_kv_stream_partial_ops"));
        const auto * ops = get ? get() : nullptr;
        if (s.fallback && (!ops || ops->version < 3 || !ops->capabilities || !ops->supports_conversion || !ops->convert)) return {};
        if (ops && ops->version >= 3 && ops->capabilities) {
            auto actual = ops->capabilities(backend,shape.type_k,shape.type_v);
            if (s.fallback) actual.direct_pair = false;
            ggml_kv_stream_execution execution;
            if (ggml_kv_stream_resolve(shape,actual,size_t(shape.page_tokens),execution).status != ggml_kv_stream_status::success ||
                    execution.attention != state.budget.page.attention) return {};
        }
        const size_t layers = s.physical_layers.size();
        if (layers > (SIZE_MAX/ggml_tensor_overhead() - 5)/2) return {};
        s.context.reset(ggml_init({(2*layers + 5)*ggml_tensor_overhead(), nullptr, true}));
        if (!s.context) return {};
        s.roots.reserve(layers);
        s.ranges.reserve(2*layers);
        for (uint32_t layer = 0; layer < layers; ++layer) {
            const auto & entry = s.placement(layer);
            ggml_tensor * roots[2];
            for (int value = 0; value < 2; ++value) {
                const auto type = ggml_type(value ? shape.type_v : shape.type_k);
                const size_t dim = size_t(value ? shape.head_dim_v : shape.head_dim_k);
                const size_t bytes = value ? entry.planes.v_bytes : entry.planes.k_bytes;
                if (entry.planes.tokens > size_t(INT64_MAX)/size_t(shape.heads)/dim) return {};
                const size_t elements = entry.planes.tokens*size_t(shape.heads)*dim;
                // Flat roots naturally satisfy quantized matrix padding without adding bytes between the K/V planes.
                roots[value] = ggml_new_tensor_1d(s.context.get(), type, int64_t(elements));
                if (!bytes) continue;
                if (ggml_nbytes(roots[value]) != bytes ||
                        ggml_backend_buffer_get_alloc_size(binding.buffer, roots[value]) != bytes) return {};
                const size_t offset = entry.offset + (value ? entry.planes.v_offset : 0);
                if (offset > binding.capacity || bytes > binding.capacity - offset) return {};
                if (ggml_backend_tensor_alloc(binding.buffer, roots[value], static_cast<char *>(binding.base) + offset) != GGML_STATUS_SUCCESS) return {};
            }
            s.roots.emplace_back(roots[0], roots[1]);
            s.ranges.push_back({layer, ggml_kv_stream_operand::k, 0, 0});
            s.ranges.push_back({layer, ggml_kv_stream_operand::v, 0, 0});
        }
        if (ggml_kv_stream_layout_make(shape, size_t(shape.page_tokens), s.page).status != ggml_kv_stream_status::success ||
                s.page.bytes > s.layout.ring.bytes) return {};
        for (int value = 0; value < 2; ++value) {
            const auto type = ggml_type(value ? shape.type_v : shape.type_k);
            const size_t dim = size_t(value ? shape.head_dim_v : shape.head_dim_k);
            const size_t bytes = value ? s.page.v_bytes : s.page.k_bytes;
            if (s.page.tokens > size_t(INT64_MAX)/size_t(shape.heads)/dim) return {};
            s.stage[value] = ggml_new_tensor_1d(s.context.get(), type, int64_t(s.page.tokens*size_t(shape.heads)*dim));
            if (ggml_backend_buffer_get_alloc_size(binding.buffer,s.stage[value]) != bytes ||
                    ggml_backend_tensor_alloc(binding.buffer,s.stage[value],static_cast<char *>(binding.base)+(value ? s.layout.ring.v_offset : 0)) != GGML_STATUS_SUCCESS) return {};
        }
        if (s.fallback) for (int value = 0; value < 2; ++value) {
            const size_t bytes = value ? s.conversion.v_bytes : s.conversion.k_bytes;
            const size_t offset = s.layout.conversion_offset+(value ? s.conversion.v_offset : 0);
            if (s.conversion.bytes != s.layout.conversion_bytes || offset > binding.capacity ||
                    bytes > binding.capacity-offset || bytes/sizeof(ggml_fp16_t) > size_t(INT64_MAX)) return {};
            s.converted[value] = ggml_new_tensor_1d(s.context.get(),GGML_TYPE_F16,int64_t(bytes/sizeof(ggml_fp16_t)));
            if (ggml_backend_buffer_get_alloc_size(binding.buffer,s.converted[value]) != bytes ||
                    ggml_backend_tensor_alloc(binding.buffer,s.converted[value],static_cast<char *>(binding.base)+offset) != GGML_STATUS_SUCCESS) return {};
        }
        return result;
    } catch (const std::bad_alloc &) {
        return {};
    }
}

// Complete older attention before overwriting its inputs; acknowledgement follows completed synchronous copies.
bool llama_kv_stream_resident::synchronize(size_t active_tokens) {
    auto & s = *impl;
    if (s.busy || s.sequence || s.capturing()) return false;
    s.valid = false; s.bytes = s.calls = 0;
    size_t padded;
    if (!s.extent(active_tokens, padded)) return false;
    s.busy = true;
    struct guard { bool & busy; ~guard() { busy = false; } } operation{s.busy};
    if (!s.refresh(padded)) return false;
    s.active = active_tokens;
    s.generation = s.content->generation();
    s.epoch = s.content->mirror_epoch();
    s.valid = true;
    return true;
}

// Physical address stability alone does not prove that the resident contents are current.
bool llama_kv_stream_resident::ready(size_t active_tokens) const noexcept {
    const auto & s = *impl;
    return !s.busy && s.valid && s.active == active_tokens && s.generation == s.content->generation() && s.epoch == s.content->mirror_epoch();
}

// A data refresh at the same padded extent can reuse a capture; a replaced mirror or streamed epoch cannot.
bool llama_kv_stream_resident::capture_state(ggml_backend_t backend, size_t tokens, llama_kv_stream_capture_stamp & output) const {
    const auto & s = *impl;
    size_t padded;
    if (backend != s.backend || !s.query_capture || s.busy || s.sequence || s.fallback || !s.extent(tokens,padded)) return false;
    output = {s.binding.buffer,s.binding.revision,s.residency_revision,s.content->mirror_epoch(),padded};
    return true;
}

// Ask the backend for the native allocation, not the managed node's reduced output quote.
bool llama_kv_stream_resident::capture_without_output_extras(uint32_t query_heads, size_t tokens) const {
    const auto & s = *impl;
    llama_kv_stream_capture_stamp state;
    if (!query_heads || query_heads > INT32_MAX || query_heads%uint32_t(s.binding.config.shape.heads) ||
            !capture_state(s.backend, tokens, state)) return false;
    ggml_context_ptr context(ggml_init({65536, nullptr, true}));
    if (!context) return false;
    auto * q = ggml_new_tensor_3d(context.get(), GGML_TYPE_F32, s.binding.config.shape.head_dim_k, 1, query_heads);
    auto * mask = ggml_new_tensor_2d(context.get(), GGML_TYPE_F16, state.padded_tokens, 1);
    auto k = s.descriptor(0, false, state.padded_tokens);
    auto v = s.descriptor(0, true, state.padded_tokens);
    auto * op = ggml_flash_attn_ext(context.get(), q, &k, &v, mask, 1.0f, 0, 0);
    ggml_prec_set_acc(op, GGML_PREC_F32);
    return ggml_backend_supports_op(s.backend, op) &&
        ggml_backend_buft_get_alloc_size(ggml_backend_buffer_get_type(s.binding.buffer), op) == ggml_nbytes(op);
}

// Only ordinary native TG1 attention over this consumer's exact resident planes is capturable here.
bool llama_kv_stream_resident::capture_attention(const ggml_tensor * op, size_t tokens) const {
    const auto & s = *impl;
    llama_kv_stream_capture_stamp state;
    if (!op || op->op != GGML_OP_FLASH_ATTN_EXT || !capture_state(s.backend,tokens,state) ||
            !op->src[0] || op->src[0]->ne[1] != 1 || (!op->src[3] && tokens != state.padded_tokens)) return false;
    const auto equal = [](const ggml_tensor * actual, const ggml_tensor & expected) {
        return actual && actual->buffer == expected.buffer && actual->data == expected.data && actual->type == expected.type &&
            !std::memcmp(actual->ne,expected.ne,sizeof(expected.ne)) && !std::memcmp(actual->nb,expected.nb,sizeof(expected.nb));
    };
    bool planes = false;
    for (uint32_t layer = 0; layer < s.roots.size(); ++layer)
        if (equal(op->src[1],s.descriptor(layer,false,state.padded_tokens)) &&
                equal(op->src[2],s.descriptor(layer,true,state.padded_tokens)) &&
                op->src[1]->view_src == s.roots[layer].first && op->src[1]->src[0] == s.roots[layer].first &&
                op->src[2]->view_src == s.roots[layer].second && op->src[2]->src[0] == s.roots[layer].second &&
                !op->src[1]->view_offs && !op->src[2]->view_offs) { planes = true; break; }
    if (!planes) return false;
    ggml_kv_stream_execution execution;
    const auto & shape = s.binding.config.shape;
    return ggml_kv_stream_attention_validate(op,{shape.head_dim_k,shape.head_dim_v,256,shape.page_tokens,shape.alignment},
        s.binding.config.capabilities,state.padded_tokens,execution).status == ggml_kv_stream_status::success &&
        execution.attention == ggml_kv_stream_attention::direct && ggml_backend_supports_op(s.backend,op);
}

// Report completed uploads in the last synchronization attempt, not PCIe utilization.
size_t llama_kv_stream_resident::last_upload_bytes() const noexcept { return impl->bytes; }
size_t llama_kv_stream_resident::last_upload_calls() const noexcept { return impl->calls; }
size_t llama_kv_stream_resident::last_attention_calls() const noexcept { return impl->attention_calls; }

// Validate stack descriptors before GGML constructors can assert on malformed attention metadata.
ggml_tensor * llama_kv_stream_resident::attention(ggml_context * context, uint32_t layer, ggml_tensor * q,
        ggml_tensor * mask, size_t active_tokens, float scale) {
    auto & s = *impl;
    size_t padded;
    if (s.busy || s.sequence || !context || !q || layer >= s.roots.size() || !std::isfinite(scale) || scale <= 0 ||
            !s.extent(active_tokens, padded) || (!mask && active_tokens != padded) ||
            (mask && !ggml_is_contiguous(mask))) return nullptr;
    auto k = s.descriptor(layer, false, padded), v = s.descriptor(layer, true, padded);
    ggml_tensor prototype = {};
    prototype.type = GGML_TYPE_F32; prototype.op = GGML_OP_FLASH_ATTN_EXT;
    prototype.ne[0] = v.ne[0]; prototype.ne[1] = q->ne[2]; prototype.ne[2] = q->ne[1]; prototype.ne[3] = 1;
    prototype.nb[0] = sizeof(float);
    for (int i = 0; i < 3; ++i) {
        if (prototype.ne[i] <= 0 || uint64_t(prototype.ne[i]) > SIZE_MAX/prototype.nb[i]) return nullptr;
        prototype.nb[i+1] = prototype.nb[i]*size_t(prototype.ne[i]);
    }
    prototype.src[0] = q; prototype.src[1] = &k; prototype.src[2] = &v; prototype.src[3] = mask;
    std::memcpy(prototype.op_params, &scale, sizeof(scale));
    ggml_prec_set_acc(&prototype, GGML_PREC_F32);
    const auto & shape = s.binding.config.shape;
    const ggml_kv_stream_attention_limits limits{shape.head_dim_k, shape.head_dim_v, 256, shape.page_tokens, shape.alignment};
    ggml_kv_stream_execution execution;
    if (ggml_kv_stream_attention_validate(&prototype, limits, s.binding.config.capabilities, padded, execution).status !=
            ggml_kv_stream_status::success || execution.attention != ggml_kv_stream_attention::direct ||
            !ggml_backend_supports_op(s.backend, &prototype)) return nullptr;
    auto * kt = ggml_view_4d(context, s.roots[layer].first, k.ne[0], k.ne[1], k.ne[2], 1, k.nb[1], k.nb[2], k.nb[3], 0);
    auto * vt = ggml_view_4d(context, s.roots[layer].second, v.ne[0], v.ne[1], v.ne[2], 1, v.nb[1], v.nb[2], v.nb[3], 0);
    if (ggml_backend_view_init(kt) != GGML_STATUS_SUCCESS || ggml_backend_view_init(vt) != GGML_STATUS_SUCCESS) return nullptr;
    auto * out = ggml_flash_attn_ext(context, q, kt, vt, mask, scale, 0, 0);
    ggml_prec_set_acc(out, GGML_PREC_F32);
    return out;
}

// Default scratch borrows the idle ring; a separate leased region also permits online sequence producers.
bool llama_kv_stream_resident::configure_writes(size_t maximum, ggml_backend_memory_lease_t workspace) {
    auto & s = *impl;
    // Primed copies precede every writer; replacing a disjoint leased staging grant cannot overwrite them.
    const bool idle_prime=s.sequence && s.sequence->primed && !s.sequence->next && s.pending_writes.empty();
    if (s.busy || (s.sequence && (!idle_prime || !workspace)) || s.capturing() || s.poisoned || !s.compatible() || !maximum) return false;
    auto * buffer = s.binding.buffer;
    size_t bytes = s.layout.ring.bytes;
    if (workspace) {
        ggml_backend_memory_region region;
        buffer = ggml_backend_memory_lease_buffer(workspace);
        if (!buffer || !ggml_backend_memory_lease_get_region(workspace,&region) || !region.size ||
                region.size != ggml_backend_buffer_get_size(buffer) ||
                ggml_backend_buffer_get_type(buffer) != ggml_backend_buffer_get_type(s.binding.buffer)) return false;
        const auto base = uintptr_t(ggml_backend_buffer_get_base(buffer)), pool = uintptr_t(s.binding.base);
        bytes = region.size;
        if (!base || base%128 || base > UINTPTR_MAX-bytes || pool > UINTPTR_MAX-s.binding.capacity ||
                (base < pool+s.binding.capacity && pool < base+bytes)) return false;
    }
    if (!workspace) s.retained.clear();
    decltype(s.writer_lease) lease(ggml_backend_memory_lease_retain(workspace),ggml_backend_memory_lease_free);
    s.busy = true;
    struct guard { bool & busy; ~guard() { busy = false; } } operation{s.busy};
    ggml_backend_synchronize(s.backend);
    s.writer.reset();
    s.writer_lease.reset();
    s.writer_base = s.writer_bytes = 0;
    s.write_stats = {};
    s.writer = llama_kv_stream_writer::create(s.backend,buffer,bytes,s.binding.config.shape,maximum);
    if (s.writer && lease) {
        s.writer_base = uintptr_t(ggml_backend_buffer_get_base(buffer)); s.writer_bytes = bytes;
        s.writer_lease = std::move(lease);
    }
    return bool(s.writer);
}

// Complete quantization/download into a private ticket before making either producer plane visible.
bool llama_kv_stream_resident::write_sequence_rows(uint32_t layer, size_t first, const ggml_tensor * k, const ggml_tensor * v) {
    auto & s = *impl;
    if (s.busy || s.capturing() || !s.sequence || !s.writer || !s.writer_lease) return false;
    s.write_stats = {};
    if (!s.sequence_valid()) { s.stop_sequence(); return false; }
    if (!s.writer->accepts(k,false) || !s.writer->accepts(v,true) || k->ne[1] != v->ne[1] ||
            first != s.sequence->stable || size_t(k->ne[1]) != s.sequence->active-first) return false;
    const size_t rows = size_t(k->ne[1]);
    const std::vector<llama_kv_stream_write_span> spans{
        {layer,ggml_kv_stream_operand::k,first*s.page.k_token_bytes,nullptr,rows*s.page.k_token_bytes},
        {layer,ggml_kv_stream_operand::v,first*s.page.v_token_bytes,nullptr,rows*s.page.v_token_bytes}};
    if (!s.tail_valid(spans,true)) return false;
    s.busy = true;
    struct guard { bool & busy; ~guard() { busy = false; } } operation{s.busy};
    const auto accumulate = [&] {
        const auto part = s.writer->stats();
        s.write_stats.graph_submissions += part.graph_submissions;
        s.write_stats.d2h_bytes += part.d2h_bytes; s.write_stats.d2h_calls += part.d2h_calls;
        s.write_stats.device_scratch_bytes = std::max(s.write_stats.device_scratch_bytes,part.device_scratch_bytes);
        s.write_stats.host_payload_bytes += part.host_payload_bytes; s.write_stats.tile_rows = part.tile_rows;
    };
    try {
        llama_kv_stream_write write;
        const bool generated = s.content->prepare_generated(spans,[&](const auto & span, void * payload) {
            const bool value = span.operand == ggml_kv_stream_operand::v;
            try {
                const bool result = s.writer->generate(value ? v : k,value,payload,{});
                accumulate(); return result;
            } catch (...) { accumulate(); throw; }
        },write);
        if (!generated || !s.content->commit(write)) { s.stop_sequence(); return false; }
        s.tail_committed(spans);
        return true;
    } catch (...) { s.stop_sequence(); throw; }
}

// Publish host bytes atomically after all tiled generation completes; completed D2D tiles need no H2D refresh.
struct pending_resident_write {
    llama_kv_stream_write write;
    std::vector<llama_kv_stream_write_span> spans;
    std::function<void()> rollback;
    bool ready = false, committed = false;
    ~pending_resident_write() { if (!committed && rollback) rollback(); }
};

bool llama_kv_stream_resident::prepare_write_pair(uint32_t layer, size_t first, const ggml_tensor * k, const ggml_tensor * v,
        llama_kv_stream_publication_ticket & ticket, uint32_t pair,
        std::unique_ptr<llama_kv_stream_publication_pair> & output) {
    auto & s=*impl;
    if (output || s.busy || s.capturing() || s.poisoned || !s.writer || !s.writer_lease || !ticket.pending() ||
            pair >= ticket.pairs() || !k || !v || !s.writer->accepts(k,false) || !s.writer->accepts(v,true) ||
            k->ne[1] != v->ne[1] || layer >= s.roots.size()) return false;
    const bool sequence=bool(s.sequence);
    const size_t rows=size_t(k->ne[1]);
    if (!rows) return false;
    const auto host=s.content->host();
    if (first > host->config().context_tokens || rows > host->config().context_tokens-first) return false;
    auto pending=std::make_shared<pending_resident_write>();
    pending->spans={
        {layer,ggml_kv_stream_operand::k,first*s.page.k_token_bytes,nullptr,rows*s.page.k_token_bytes},
        {layer,ggml_kv_stream_operand::v,first*s.page.v_token_bytes,nullptr,rows*s.page.v_token_bytes}};
    if (sequence) {
        if (!s.sequence_valid()) { s.stop_sequence(); return false; }
        if (first != s.sequence->stable || rows != s.sequence->active-first || !s.tail_valid(pending->spans,true)) return false;
    } else {
        if (!s.compatible() || first > s.placement(layer).planes.tokens ||
                rows > s.placement(layer).planes.tokens-first) return false;
    }
    if (!s.retained.invalidate_rows(layer,first,rows)) return false;
    s.write_stats={};
    s.busy=true;
    struct guard { bool & busy; ~guard() { busy=false; } } operation{s.busy};
    if (!sequence && !s.initialized) {
        if (!s.content->reset_mirror()) return false;
        s.initialized=true;
    }
    bool copied=false;
    pending->rollback=[&s,&copied] {
        if (copied && !s.content->reset_mirror()) s.poisoned=true;
    };
    llama_kv_stream_publication_pair_dependencies dependencies;
    const auto accumulate=[&](size_t d2d_bytes,size_t d2d_calls) {
        const auto part=s.writer->stats();
        s.write_stats.graph_submissions += part.graph_submissions;
        s.write_stats.d2h_bytes += part.d2h_bytes; s.write_stats.d2h_calls += part.d2h_calls;
        s.write_stats.d2d_bytes += d2d_bytes; s.write_stats.d2d_calls += d2d_calls;
        s.write_stats.device_scratch_bytes=std::max(s.write_stats.device_scratch_bytes,part.device_scratch_bytes);
        s.write_stats.host_payload_bytes += part.host_payload_bytes; s.write_stats.tile_rows=part.tile_rows;
    };
    try {
        const bool generated=s.content->prepare_direct_generated(pending->spans,[&](const auto & span,void * destination) {
            const bool value=span.operand == ggml_kv_stream_operand::v;
            llama_kv_stream_writer_completion completion;
            size_t d2d_bytes=0,d2d_calls=0;
            const std::function<bool(const ggml_tensor *,size_t,size_t)> publish={[&,value](const ggml_tensor * stage,size_t offset,size_t count) {
                const size_t resident=s.placement(layer).planes.tokens;
                if (first+offset >= resident) return true;
                count=std::min(count,resident-first-offset);
                const size_t stride=value ? s.page.v_token_bytes : s.page.k_token_bytes;
                ggml_tensor src=*stage,dst=*stage;
                src.ne[0]=dst.ne[0]=int64_t((value ? s.binding.config.shape.head_dim_v : s.binding.config.shape.head_dim_k)*s.binding.config.shape.heads*count);
                src.ne[1]=src.ne[2]=src.ne[3]=dst.ne[1]=dst.ne[2]=dst.ne[3]=1;
                src.nb[1]=src.nb[2]=src.nb[3]=dst.nb[1]=dst.nb[2]=dst.nb[3]=count*stride;
                auto * root=value ? s.roots[layer].second : s.roots[layer].first;
                dst.buffer=root->buffer; dst.data=static_cast<char *>(root->data)+(first+offset)*stride;
                copied=true; d2d_bytes += count*stride; ++d2d_calls;
                ggml_backend_tensor_copy_async(s.backend,s.backend,&src,&dst); return true;
            }};
            bool ok=false;
            try {
                if (host->demand_backed()) {
                    std::vector<llama_kv_stream_host_range> ranges;
                    if (!host->ranges(span.layer,span.operand,span.offset,span.bytes,ranges)) return false;
                    ok=s.writer->generate_async_registered(value ? v : k,value,ranges,publish,completion);
                } else {
                    ok=s.writer->generate_async(value ? v : k,value,destination,publish,completion);
                }
                accumulate(d2d_bytes,d2d_calls);
            }
            catch (...) { accumulate(d2d_bytes,d2d_calls); throw; }
            if (!ok) return false;
            const size_t index=value;
            dependencies.device[index]=std::move(completion.device);
            dependencies.host[index]=std::move(completion.host);
            return true;
        },pending->write);
        if (!generated) {
            if (host->demand_backed()) ggml_backend_synchronize(s.backend);
            if (sequence) s.stop_sequence();
            return false;
        }
        pending->rollback=[&s,copied] { if (copied && !s.content->reset_mirror()) s.poisoned=true; };
        auto next=llama_kv_stream_publication_pair::create(ticket,pair,std::move(dependencies),[pending,&s,sequence,layer,first,rows] {
            if (s.busy || !pending->write.pending()) return false;
            s.busy=true; struct guard { bool & busy; ~guard() { busy=false; } } operation{s.busy};
            s.writer->release_completed();
            if (sequence) {
                pending->ready=true;
                return true;
            }
            if (!s.content->commit(pending->write)) return false;
            const std::vector<llama_kv_stream_rows> ranges{{layer,ggml_kv_stream_operand::k,first,rows},{layer,ggml_kv_stream_operand::v,first,rows}};
            if (!s.content->flush(ranges,[](const auto &) { return true; })) return false;
            s.generation=s.content->generation(); s.epoch=s.content->mirror_epoch(); s.valid=true;
            pending->committed=true; pending->rollback={}; return true;
        });
        if (!next) {
            if (host->demand_backed()) ggml_backend_synchronize(s.backend);
            if (sequence) s.stop_sequence();
            return false;
        }
        if (sequence) s.pending_writes.push_back(pending);
        output=std::move(next);
        return true;
    } catch (...) {
        if (host->demand_backed()) ggml_backend_synchronize(s.backend);
        if (sequence) s.stop_sequence();
        throw;
    }
}

bool llama_kv_stream_resident::commit_sequence_writes() {
    auto & s=*impl;
    if (s.busy || s.capturing() || !s.sequence ||
            s.sequence->next != s.sequence->layers.size() ||
            s.pending_writes.size() != s.sequence->layers.size()) return false;
    std::vector<llama_kv_stream_write *> writes;
    std::vector<llama_kv_stream_rows> copied_rows;
    try {
        writes.reserve(s.pending_writes.size());
        copied_rows.reserve(2*s.pending_writes.size());
        for (const auto & pending : s.pending_writes) {
            if (!pending || !pending->ready || !pending->write.pending()) return false;
            writes.push_back(&pending->write);
            for (const auto & span : pending->spans) {
                const size_t stride=span.operand == ggml_kv_stream_operand::k ?
                    s.page.k_token_bytes : s.page.v_token_bytes;
                const size_t first=span.offset/stride;
                const size_t resident=s.placement(span.layer).planes.tokens;
                if (first < resident) copied_rows.push_back({
                    span.layer,span.operand,first,std::min(span.bytes/stride,resident-first)});
            }
        }
    } catch (const std::bad_alloc &) {
        return false;
    }
    s.busy=true;
    struct guard { bool & busy; ~guard() { busy=false; } } operation{s.busy};
    if (!s.content->commit(std::move(writes)) ||
            (!copied_rows.empty() && !s.content->flush(copied_rows,[](const auto &) { return true; }))) return false;
    for (auto & pending : s.pending_writes) {
        pending->committed=true;
        pending->rollback={};
    }
    s.sequence->generation=s.content->generation();
    s.sequence->epoch=s.content->mirror_epoch();
    s.valid=false;
    s.stop_sequence(true);
    return true;
}

bool llama_kv_stream_resident::write_rows(uint32_t layer, ggml_kv_stream_operand operand, size_t first, const ggml_tensor * source) {
    auto & s = *impl;
    s.write_stats = {};
    const bool value = operand == ggml_kv_stream_operand::v;
    if (s.busy || s.sequence || s.capturing() || s.poisoned || !s.writer || !s.compatible() || layer >= s.roots.size() ||
            (operand != ggml_kv_stream_operand::k && !value) || !s.writer->accepts(source, value)) return false;
    const size_t rows = size_t(source->ne[1]);
    const auto host = s.content->host();
    if (first > host->config().context_tokens || rows > host->config().context_tokens - first ||
            first > s.placement(layer).planes.tokens || rows > s.placement(layer).planes.tokens - first) return false;
    s.retained.clear();
    s.busy = true; s.valid = false;
    struct guard { bool & busy; ~guard() { busy = false; } } operation{s.busy};
    // SET_ROWS queues behind earlier backend work; each tile drains before any resident overwrite.
    if (!s.initialized) {
        if (!s.content->reset_mirror()) return false;
        s.initialized = true;
    }
    const size_t stride = value ? host->layout().v_token_bytes : host->layout().k_token_bytes;
    const size_t width = size_t(value ? s.binding.config.shape.head_dim_v : s.binding.config.shape.head_dim_k)*size_t(s.binding.config.shape.heads);
    bool touched = false, generation_started = false;
    // If speculative mirror publication fails, the unchanged authoritative bytes must overwrite it on retry.
    auto rollback = [&] {
        if (touched && !s.content->reset_mirror()) s.poisoned = true;
    };
    try {
        const std::vector<llama_kv_stream_rows> acknowledge{{layer, operand, first, rows}};
        const std::function<bool(const llama_kv_stream_copy_span &)> already_copied = [&](const auto & span) {
            return span.rows.layer == layer && span.rows.operand == operand && span.rows.first >= first &&
                span.rows.first - first <= rows && span.rows.count <= rows - (span.rows.first - first);
        };
        llama_kv_stream_write write;
        const bool generated = s.content->prepare_generated({{layer, operand, first*stride, nullptr, rows*stride}},
            [&](const auto &, void * payload) {
                generation_started = true;
                return s.writer->generate(source, value, payload, [&](const ggml_tensor * stage, size_t offset, size_t count) {
                    ggml_tensor src = *stage, dst = *stage;
                    src.ne[0] = dst.ne[0] = int64_t(width*count);
                    src.ne[1] = src.ne[2] = src.ne[3] = dst.ne[1] = dst.ne[2] = dst.ne[3] = 1;
                    src.nb[1] = src.nb[2] = src.nb[3] = dst.nb[1] = dst.nb[2] = dst.nb[3] = count*stride;
                    auto * root = value ? s.roots[layer].second : s.roots[layer].first;
                    dst.buffer = root->buffer;
                    dst.data = static_cast<char *>(root->data) + (first + offset)*stride;
                    touched = true;
                    ggml_backend_tensor_copy_async(s.backend, s.backend, &src, &dst);
                    return true;
                });
            }, write);
        s.write_stats = generation_started ? s.writer->stats() : llama_kv_stream_write_stats{};
        if (!generated || !s.content->commit(write)) { rollback(); return false; }
        if (!s.content->flush(acknowledge, already_copied)) { rollback(); return false; }
        return true;
    } catch (...) {
        s.write_stats = generation_started ? s.writer->stats() : llama_kv_stream_write_stats{};
        rollback();
        throw;
    }
}

// Keep the previous one-block admission boundary while sharing the traversal implementation.
bool llama_kv_stream_resident::compute_one_block(uint32_t layer, ggml_tensor * q, ggml_tensor * mask,
        ggml_tensor * output, size_t active_tokens, float scale, ggml_backend_memory_lease_t workspace) {
    if (layer >= impl->physical_layers.size()) return false;
    const size_t prefix = impl->placement(layer).planes.tokens;
    if (active_tokens <= prefix || active_tokens-prefix > impl->page.tokens) return false;
    return compute_streamed(layer,q,mask,output,active_tokens,scale,workspace);
}

// Traverse resident and streamed ranges with one reusable export and an unnormalized accumulator.
bool llama_kv_stream_resident::compute_streamed(uint32_t layer, ggml_tensor * q, ggml_tensor * mask,
        ggml_tensor * output, size_t active_tokens, float scale, ggml_backend_memory_lease_t workspace, bool overlap, size_t span_pages, bool decode_feedback) {
    auto & s = *impl;
    if (s.busy || s.capturing()) return false; // Rejection must not drain/cancel an outer call or active capture.
    const bool cross = bool(s.sequence);
    if (!cross) s.retained.clear();
    if (!cross && s.measuring) s.run_started = std::chrono::steady_clock::now();
    struct session_guard {
        implementation & s; bool enabled, keep = false;
        ~session_guard() { if (enabled && !keep) s.stop_sequence(); }
    } session_call{s,cross};
    if (cross && (!s.sequence_valid() || !overlap || active_tokens != s.sequence->active || span_pages != s.sequence->span ||
            s.sequence->next >= s.sequence->layers.size() || layer != s.sequence->layers[s.sequence->next])) return false;
    if (s.busy || s.poisoned || !s.compatible() || layer >= s.roots.size() || !q || !mask || !output ||
            !workspace || !std::isfinite(scale) || scale <= 0 || active_tokens > size_t(INT32_MAX)-255 ||
            active_tokens > s.content->host()->config().context_tokens || q->ne[1] <= 0 || q->ne[2] <= 0 ||
            q->ne[1] > INT32_MAX/512/q->ne[2]) return false;
    if (!active_tokens) return false;
    if (cross && s.sequence->queries && q->ne[1] != s.sequence->queries) return false;
    const size_t padded = (active_tokens+255)/256*256;
    const bool compact_mask=mask->type == GGML_TYPE_I32;
    const size_t prefix = std::min(padded,s.placement(layer).planes.tokens);
    const size_t slots = s.binding.initial_policy.ring_slots;
    if (!slots || !span_pages || slots > s.layout.ring.bytes/s.page.bytes) return false;
    const size_t blocks = (padded-prefix)/s.page.tokens + ((padded-prefix)%s.page.tokens != 0);
    const auto width = [&](size_t block) { return ggml_kv_stream_contiguous_pages(block,blocks,slots,span_pages); };
    if (compact_mask) {
        if (mask->ne[0] != 4 || mask->ne[1] != q->ne[1] || mask->ne[2] != 1 || mask->ne[3] != 1 ||
                !mask->data || !ggml_is_contiguous(mask)) return false;
    } else if (mask->ne[0] < int64_t(padded) ||
            mask->type != GGML_TYPE_F16 || !mask->data || mask->nb[0] != sizeof(ggml_fp16_t) ||
            mask->ne[0] > INT32_MAX || mask->nb[1] < size_t(mask->ne[0])*sizeof(ggml_fp16_t)) return false;
    if (padded > s.content->host()->layout().tokens) return false;
    auto * reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(s.backend));
    auto get = reinterpret_cast<ggml_kv_stream_partial_ops_get>(ggml_backend_reg_get_proc_address(reg,"ggml_backend_kv_stream_partial_ops"));
    const auto * ops = get ? get() : nullptr;
    if (!ops || ops->version < 2 || !ops->supports || !ops->partial || !ops->merge || !ops->fold || !ops->clear) return false;
    ggml_kv_stream_block_layout work;
    ggml_kv_stream_layout gathered;
    ggml_kv_stream_resume_plan resume_plan;
    const bool prefill = cross && !s.sequence->decode;
    const bool bounded_prefill=prefill && s.prefill_scratch_bytes;
    if (compact_mask && (!bounded_prefill || ops->version < 14)) return false;
    const bool geometry=ops->version >= 15 && ops->geometry;
    const bool resumed = ((s.resumed_decode && cross && s.sequence->decode && q->ne[1] <= 8) || bounded_prefill) && !s.fallback &&
        ops->version >= 5 && (ops->resume_plan || geometry) && ops->resume &&
        ggml_kv_stream_resume_plan_query(ops,s.backend,{s.binding.config.shape,
            uint32_t(q->ne[2]),uint32_t(q->ne[1]),padded},resume_plan);
    if (bounded_prefill && !resumed) return false;
    const bool segmented = s.native_graph_attention && cross && !prefill && !s.fallback &&
        q->ne[1] <= 8 && blocks <= slots && ops->version >= 8 && ops->spans && ops->spans_workspace &&
        (((prefix == padded || !resumed) && (!resumed || !resume_plan.resume_resident)) ||
         (resumed && resume_plan.kernel_config[0] == 2));
    const bool span_resume=resumed && cross && !segmented && ops->version >= 11 &&
        ops->resume_spans && resume_plan.span_resume && s.pool_lease && s.copy_ops &&
        s.copy_ops->version >= 10 && s.copy_ops->acquire_span && s.copy_ops->release_span;
    const bool pipeline_prefill=bounded_prefill && q->ne[1] >= 128 && s.copy_ops &&
        s.copy_ops->version >= 10 && s.copy_ops->acquire_span && s.copy_ops->release_span;
    const size_t resume_group_pages=pipeline_prefill ? std::min(size_t(96),slots/2+slots%2) : 96;
    bool prefix_pending=span_resume && prefix && blocks;
    // Short prefills use the same encoded gather and stock kernel as longer prefills.
    const bool native = s.native_graph_attention && !resumed && (prefill || q->ne[1] != 2 || segmented || !s.resumed_decode);
    if (ggml_kv_stream_block_layout_make(size_t(q->ne[1])*size_t(q->ne[2]),size_t(output->ne[0]),work).status !=
            ggml_kv_stream_partial_status::success) return false;
    if (native && !segmented && ggml_kv_stream_layout_make(s.binding.config.shape,padded,gathered).status != ggml_kv_stream_status::success) return false;
    std::unique_ptr<ggml_backend_memory_lease, decltype(&ggml_backend_memory_lease_free)>
        lease(ggml_backend_memory_lease_retain(workspace),ggml_backend_memory_lease_free);
    auto * wb = ggml_backend_memory_lease_buffer(lease.get());
    ggml_backend_memory_region region;
    const size_t required_workspace = bounded_prefill ? s.prefill_scratch_bytes :
        (native || (resumed && !resume_plan.resume_resident)) && !s.fallback && prefix == padded ?
        0 : resumed ? resume_plan.bytes : native && !segmented ? gathered.bytes : work.bytes;
    if (!wb || !ggml_backend_memory_lease_get_region(lease.get(),&region) ||
            region.size != ggml_backend_buffer_get_size(wb) || region.size < required_workspace ||
            ggml_backend_buffer_get_type(wb) != ggml_backend_buffer_get_type(s.binding.buffer)) return false;
    const auto scratch = uintptr_t(ggml_backend_buffer_get_base(wb));
    const auto pool = uintptr_t(s.binding.base);
    if (!scratch || scratch%128 || scratch > UINTPTR_MAX-region.size || pool > UINTPTR_MAX-s.binding.capacity) return false;
    const auto overlaps = [](uintptr_t a, size_t na, uintptr_t b, size_t nb) {
        return a < b+nb && b < a+na;
    };
    if (overlaps(scratch,region.size,pool,s.binding.capacity)) return false;
    if (s.writer_bytes && overlaps(scratch,region.size,s.writer_base,s.writer_bytes)) return false;
    ggml_tensor k, v, ck, cv, slice, op;
    // Each slot selects one page from the separate contiguous ring K and V planes.
    const auto describe = [&](size_t first, size_t count, size_t slot, bool resident) {
        k = s.descriptor(layer,false,count); v = s.descriptor(layer,true,count);
        if (!resident) {
            k.buffer = v.buffer = s.binding.buffer;
            k.data = static_cast<char *>(s.stage[0]->data)+slot*s.page.k_bytes;
            v.data = static_cast<char *>(s.stage[1]->data)+slot*s.page.v_bytes;
            k.nb[3] = s.page.k_bytes; v.nb[3] = s.page.v_bytes;
        } else {
            k.data = static_cast<char *>(k.data)+first*s.page.k_token_bytes;
            v.data = static_cast<char *>(v.data)+first*s.page.v_token_bytes;
        }
        if (s.fallback) {
            if (count > s.conversion.tokens) return false;
            ck = *s.converted[0]; cv = *s.converted[1];
            for (auto item : {std::pair{&ck,false},std::pair{&cv,true}}) {
                auto * tensor = item.first;
                tensor->ne[0] = item.second ? s.binding.config.shape.head_dim_v : s.binding.config.shape.head_dim_k;
                tensor->ne[1] = int64_t(count); tensor->ne[2] = s.binding.config.shape.heads; tensor->ne[3] = 1;
                tensor->nb[1] = item.second ? s.conversion.v_token_bytes : s.conversion.k_token_bytes;
                tensor->nb[2] = item.second ? s.conversion.v_row_bytes : s.conversion.k_row_bytes;
                tensor->nb[3] = item.second ? s.conversion.v_bytes : s.conversion.k_bytes;
            }
            if (!ops->supports_conversion(s.backend,&k,&ck) || !ops->supports_conversion(s.backend,&v,&cv)) return false;
        }
        slice = *mask;
        if (!compact_mask) {
            slice.ne[0] = int64_t(count);
            if (uintptr_t(mask->data) > UINTPTR_MAX-first*sizeof(ggml_fp16_t)) return false;
            slice.data = reinterpret_cast<void *>(uintptr_t(mask->data)+first*sizeof(ggml_fp16_t));
        }
        op = *output; op.op = GGML_OP_FLASH_ATTN_EXT;
        std::memset(op.src,0,sizeof(op.src)); std::memset(op.op_params,0,sizeof(op.op_params));
        std::memcpy(op.op_params,&scale,sizeof(scale)); ggml_prec_set_acc(&op,GGML_PREC_F32);
        ggml_backend_execution_set_external_workspace(&op, ggml_backend_execution_has_external_workspace(output));
        if (bounded_prefill) ggml_backend_execution_set_stock_conversion(&op,true);
        op.src[0] = q; op.src[1] = s.fallback ? &ck : &k; op.src[2] = s.fallback ? &cv : &v;
        if (compact_mask) {
            if (!ggml_backend_execution_set_mask_bounds(&op,&slice)) return false;
        } else op.src[3]=&slice;
        return ops->supports(s.backend,&op);
    };
    const size_t resident_chunk = s.fallback ? s.page.tokens : prefix;
    for (size_t first = 0; first < prefix; first += resident_chunk)
        if (!describe(first,std::min(resident_chunk,prefix-first),0,true)) return false;
    // Validate bounded covering spans here; each actual queue span is checked again before execution.
    for (size_t block = 0; block < blocks; block += width(block)) {
        const size_t pages = width(block);
        for (size_t offset = 0; offset < pages; offset += s.fallback ? 1 : pages) {
            const size_t first = prefix+(block+offset)*s.page.tokens;
            const size_t count = std::min((s.fallback ? 1 : pages)*s.page.tokens,padded-first);
            if (!describe(first,count,block%slots+offset,false)) return false;
        }
    }
    // Backend validation checks shape arithmetic; also exclude aliases with unused pool/lease bytes.
    for (auto * tensor : {q,mask,output}) {
        const auto data = uintptr_t(tensor->data);
        const size_t bytes = ggml_nbytes(tensor);
        if (data > UINTPTR_MAX-bytes || overlaps(data,bytes,scratch,region.size) ||
                overlaps(data,bytes,pool,s.binding.capacity) ||
                (s.writer_bytes && overlaps(data,bytes,s.writer_base,s.writer_bytes))) return false;
    }
    if (!cross && !s.writer_lease) release_write_workspace();
    if (!cross && prefix < padded && !s.enter_streamed()) return false;
    s.busy = true; s.valid = false;
    bool succeeded = false;
    struct guard {
        implementation & s; bool & succeeded; bool cross;
        ~guard() { s.busy = false; if (!cross && !succeeded && s.measuring) s.reset_feedback(); }
    } operation{s,succeeded,cross};
    if (!cross) {
        if (!s.refresh(padded)) return false;
    } else {
        s.bytes = s.calls = 0;
        // begin_sequence refreshed the mirror; only authorized resident-tail publications can dirty it.
        if (s.sequence->resident_dirty[s.sequence->next]) {
            if (!s.refresh(padded,layer)) return false;
            s.sequence->resident_dirty[s.sequence->next] = false;
        }
    }
    llama_kv_stream_host_layer host;
    if (!s.content->host()->layer(layer,host)) return false;
    // Borrowed attention uses the same transport, not the target's policy-training identity.
    if (s.measuring && (!cross || !s.sequence->read_only)) {
        if (!cross) s.prepare_feedback(active_tokens,uint32_t(q->ne[1]),{layer});
        else if (s.sequence->next == 0) s.prepare_feedback(active_tokens,s.sequence->queries,s.sequence->layers);
        else if (s.feedback_queries != uint32_t(q->ne[1])) s.sequence->feedback_valid = false;
    }
    s.attention_calls = 0;
    const auto partial = [&](bool second) {
        if (!ops->partial(s.backend,&op,wb,second)) return false;
        ++s.attention_calls;
        return true;
    };
    struct copy_guard {
        const ggml_kv_stream_copy_ops * ops = nullptr;
        void * queue = nullptr;
        ~copy_guard() { if (queue) ops->drain(queue); }
    } copying;
    bool direct_result = false;
    const auto finish = [&] {
        if (cross && s.sequence->plan.front() && s.sequence->plan.front()->layer == s.sequence->next) return false;
        if (!direct_result && !ops->merge(s.backend,output,wb)) return false;
        if (cross) {
            ++s.sequence->next;
            if (s.sequence->next == s.sequence->layers.size() && s.pending_writes.empty()) s.stop_sequence(true);
            session_call.keep = true;
        } else if (s.measuring) {
            if (overlap && prefix < padded) {
                s.copy_ops->drain(s.copies.get()); copying.queue = nullptr;
                if (decode_feedback && (q->ne[1]==1 || (s.binding.config.double_buffer && q->ne[1]>0 && q->ne[1]<=8))) s.record_feedback(span_pages); else s.reset_feedback();
            }
            else s.reset_feedback();
        }
        succeeded = true;
        return true;
    };
    const bool prefetch = overlap && prefix < padded;
    // Ordered calls after a replacement must not keep the old pinned cache alive either.
    if (s.copies && s.copy_source != s.content->host()) { s.copies.reset(); s.copy_source.reset(); }
    if (cross) {
        if (prefix < padded && (!s.ensure_copies(slots) || (s.sequence->started &&
                (s.copy_ops->version < 8 || !s.copy_ops->fence_producer ||
                !s.copy_ops->fence_producer(s.copies.get()))))) return false;
        if (!s.sequence->plan.make_ready(s.sequence->next) || !s.fill_sequence(true)) {
            LLAMA_LOG_WARN("%s: layer %u prefetch admission failed, pending=%zu used=%zu\n",
                __func__, layer, s.sequence->plan.pending(), s.sequence->plan.used());
            return false;
        }
    } else if (prefetch) {
        if (!s.ensure_copies(slots)) return false;
        if (!(s.measuring ? s.copy_ops->begin_with_feedback(s.copies.get(),decode_feedback && (q->ne[1]==1 || (s.binding.config.double_buffer && q->ne[1]>0 && q->ne[1]<=8))) : s.copy_ops->begin(s.copies.get()))) return false;
        copying.ops = s.copy_ops; copying.queue = s.copies.get();
    }
    const auto enqueue = [&](size_t block) {
        const size_t first = prefix+block*s.page.tokens;
        const size_t count = std::min(width(block)*s.page.tokens,padded-first), live = std::min(count,active_tokens-first);
        const auto * k=static_cast<const char *>(host.k)+first*s.page.k_token_bytes;
        const auto * v=static_cast<const char *>(host.v)+first*s.page.v_token_bytes;
        const size_t before=s.registered_copy_ops ? s.copy_ops->stats(s.copies.get()).calls : 0;
        if (!(s.registered_copy_ops ? s.enqueue_registered(block%slots,k,v,live,count,true) :
                s.copy_ops->enqueue_span(s.copies.get(),block%slots,k,v,live,count))) return false;
        s.bytes += live*(s.page.k_token_bytes+s.page.v_token_bytes);
        s.calls += s.registered_copy_ops ? s.copy_ops->stats(s.copies.get()).calls-before : 2;
        return true;
    };
    if (prefetch && !cross) for (size_t block = 0; block < std::min(slots,blocks); block += width(block)) if (!enqueue(block)) return false;
    if (!bounded_prefill && (native || (resumed && !resume_plan.resume_resident)) && !s.fallback && prefix == padded && !segmented) {
        if (!describe(0,prefix,0,true) || !ops->direct(s.backend,&op)) return false;
        ++s.attention_calls; direct_result = true; return finish();
    }
    if (segmented) {
        if ((blocks && (!s.copy_ops || s.copy_ops->version < 3 || !s.copy_ops->acquire_span ||
                !s.copy_ops->release)) || !s.pool_lease) return false;
        std::vector<llama_kv_stream_prefetch_request> requests;
        std::vector<ggml_kv_stream_span_source> sources;
        std::vector<ggml_kv_stream_copy_range> layer_ranges;
        requests.reserve(s.sequence->plan.pending());
        sources.reserve(3);
        layer_ranges.reserve(s.sequence->plan.pending());
        const auto append = [&](size_t first,size_t tokens,size_t k_offset,size_t v_offset) {
            if (!tokens) return true;
            if (!sources.empty()) {
                auto & previous=sources.back();
                const bool safe=previous.tokens <= SIZE_MAX/s.page.k_token_bytes &&
                    previous.tokens <= SIZE_MAX/s.page.v_token_bytes;
                if (safe && previous.token_begin+previous.tokens == first &&
                        previous.k_offset+previous.tokens*s.page.k_token_bytes == k_offset &&
                        previous.v_offset+previous.tokens*s.page.v_token_bytes == v_offset) {
                    if (tokens > SIZE_MAX-previous.tokens) return false;
                    previous.tokens += tokens; return true;
                }
            }
            if (sources.size() == 3) {
                LLAMA_LOG_WARN("%s: layer %u needs more than three KV spans at token %zu\n", __func__, layer, first);
                return false;
            }
            sources.push_back({s.pool_lease.get(),s.pool_lease.get(),first,tokens,k_offset,v_offset});
            return true;
        };
        if (prefix) {
            const auto & planes=s.placement(layer);
            if (planes.offset > SIZE_MAX-planes.planes.v_offset ||
                    !append(0,prefix,planes.offset,planes.offset+planes.planes.v_offset)) return false;
        }
        size_t covered=prefix;
        for (size_t i=0;i<s.sequence->plan.pending() && covered<padded;++i) {
            const auto * request=s.sequence->plan.request(i);
            if (!request || request->layer != s.sequence->next || !request->submitted ||
                    request->first != covered || !request->pages || !request->tokens ||
                    request->slot > slots-request->pages || request->tokens > padded-covered) return false;
            if (request->slot > SIZE_MAX/s.page.k_bytes || request->slot > SIZE_MAX/s.page.v_bytes) return false;
            const size_t k_offset=request->slot*s.page.k_bytes;
            const size_t v_ring=request->slot*s.page.v_bytes;
            if (v_ring > SIZE_MAX-s.layout.ring.v_offset ||
                    !append(request->first,request->tokens,k_offset,s.layout.ring.v_offset+v_ring)) return false;
            requests.push_back(*request); covered += request->tokens;
        }
        if (covered != padded || (blocks && requests.empty())) {
            LLAMA_LOG_WARN("%s: layer %u incomplete span coverage %zu/%zu, requests=%zu\n",
                __func__, layer, covered, padded, requests.size());
            return false;
        }
        if (s.measuring && s.sequence->profile) {
            for (const auto & request : requests) if (request.stable && !request.reused)
                layer_ranges.push_back({request.slot,request.pages});
            if (!layer_ranges.empty() && !s.copy_ops->probe_layer(
                    s.copies.get(),layer_ranges.data(),layer_ranges.size())) return false;
        }
        for (const auto & request : requests)
            if (!request.reused && !s.copy_ops->acquire_span(s.copies.get(),request.slot,request.pages)) return false;

        k=s.descriptor(layer,false,padded); v=s.descriptor(layer,true,padded);
        k.buffer=v.buffer=s.binding.buffer;
        if (!k.data) k.data=s.binding.base;
        if (!v.data) v.data=s.binding.base;
        slice=*mask; slice.ne[0]=int64_t(padded);
        op=*output; op.op=GGML_OP_FLASH_ATTN_EXT;
        std::memset(op.src,0,sizeof(op.src)); std::memset(op.op_params,0,sizeof(op.op_params));
        std::memcpy(op.op_params,&scale,sizeof(scale)); ggml_prec_set_acc(&op,GGML_PREC_F32);
        ggml_backend_execution_set_external_workspace(&op, ggml_backend_execution_has_external_workspace(output));
        op.src[0]=q; op.src[1]=&k; op.src[2]=&v; op.src[3]=&slice;
        ggml_kv_stream_span_plan_t raw=nullptr;
        if (ggml_kv_stream_span_plan_make(s.binding.config.shape,sources.data(),sources.size(),
                padded,size_t(q->ne[1]),raw).status != ggml_kv_stream_status::success) return false;
        resident_span_plan_ptr plan(raw,ggml_kv_stream_span_plan_free);
        size_t required=0;
        if (!ops->spans_workspace(s.backend,&op,plan.get(),required) || required > region.size) {
            LLAMA_LOG_WARN("%s: layer %u span workspace rejected required=%zu available=%zu\n",
                __func__, layer, required, region.size);
            return false;
        }
        if (!ops->spans(s.backend,&op,plan.get(),wb)) {
            LLAMA_LOG_WARN("%s: layer %u span kernel rejected with %zu sources\n",
                __func__, layer, sources.size());
            return false;
        }
        s.sequence->span_plans.push_back(std::move(plan));
        for (const auto & request : requests) {
            if (request.reused) s.sequence->reused_pending=true;
            else if (!s.copy_ops->release_span(s.copies.get(),request.slot,request.pages)) return false;
            if (!s.sequence->plan.consume(request.pages)) return false;
        }
        if (!s.fill_sequence()) {
            LLAMA_LOG_WARN("%s: layer %u postconsume prefetch admission failed\n", __func__, layer);
            return false;
        }
        ++s.attention_calls; direct_result=true; return finish();
    }
    // Assemble one full logical layer, without changing its encoded bytes or native reduction order.
    const auto gather = [&](const void * key,const void * value,size_t first,size_t count) {
        for (bool is_value : {false,true}) {
            const size_t stride = is_value ? gathered.v_token_bytes : gathered.k_token_bytes;
            ggml_tensor source{},destination{};
            source.type = destination.type = GGML_TYPE_I8;
            source.buffer = s.binding.buffer; destination.buffer = wb;
            source.data = const_cast<void *>(is_value ? value : key);
            destination.data = reinterpret_cast<char *>(scratch)+(is_value ? gathered.v_offset : 0)+first*stride;
            source.ne[0] = destination.ne[0] = int64_t(count*stride);
            source.nb[0] = destination.nb[0] = 1;
            for (int i = 1; i < 4; ++i) { source.ne[i] = destination.ne[i] = 1; source.nb[i] = destination.nb[i] = count*stride; }
            ggml_backend_tensor_copy_async(s.backend,s.backend,&source,&destination);
        }
        // The next ring reuse must not race this encoded-device copy.
        ggml_backend_synchronize(s.backend); return true;
    };
    const auto finish_gather = [&] {
        k = s.descriptor(layer,false,padded); v = s.descriptor(layer,true,padded);
        k.buffer = v.buffer = wb;
        k.data = reinterpret_cast<void *>(scratch); v.data = reinterpret_cast<void *>(scratch+gathered.v_offset);
        k.nb[1] = gathered.k_token_bytes; k.nb[2] = gathered.k_row_bytes; k.nb[3] = gathered.k_bytes;
        v.nb[1] = gathered.v_token_bytes; v.nb[2] = gathered.v_row_bytes; v.nb[3] = gathered.v_bytes;
        slice = *mask; slice.ne[0] = int64_t(padded);
        op = *output; op.op = GGML_OP_FLASH_ATTN_EXT;
        std::memset(op.src,0,sizeof(op.src)); std::memset(op.op_params,0,sizeof(op.op_params));
        std::memcpy(op.op_params,&scale,sizeof(scale)); ggml_prec_set_acc(&op,GGML_PREC_F32);
        ggml_backend_execution_set_external_workspace(&op, ggml_backend_execution_has_external_workspace(output));
        op.src[0] = q; op.src[1] = &k; op.src[2] = &v; op.src[3] = &slice;
        if (!ops->direct(s.backend,&op)) return false;
        ++s.attention_calls; direct_result = true; return finish();
    };
    const auto convert_inputs = [&] {
        return !s.fallback || (ops->convert(s.backend,&k,&ck) && ops->convert(s.backend,&v,&cv));
    };
    if (resumed) {
        if (prefix && !prefix_pending && (!describe(0,prefix,0,true) || !ops->resume(s.backend,&op,wb,resume_plan,padded,0,prefix == padded))) return false;
        s.attention_calls += prefix != 0 && !prefix_pending;
        if (prefix == padded) {direct_result=true; return finish();}
    } else if (native) {
        if (prefix && !gather(s.roots[layer].first->data,s.roots[layer].second->data,0,prefix)) return false;
        if (prefix == padded) return finish_gather();
    } else if (prefix && !s.fallback) {
        if (!describe(0,prefix,0,true) || !partial(false)) return false;
    } else {
        if (!ops->clear(s.backend,output,wb,false)) return false;
        for (size_t first = 0; first < prefix; first += resident_chunk) {
            if (!describe(first,std::min(resident_chunk,prefix-first),0,true) || !convert_inputs() ||
                    !partial(true)) return false;
            if (first+std::min(resident_chunk,prefix-first) == padded) return finish();
            if (!ops->fold(s.backend,output,wb)) return false;
        }
    }
    for (size_t block = 0; block < blocks;) {
        const size_t first = prefix+block*s.page.tokens;
        if (span_resume) {
            llama_kv_stream_prefetch_wave wave;
            if (!s.sequence->plan.ready_wave(resume_group_pages,prefix_pending ? 2 : 3,wave)) return false;
            std::vector<ggml_kv_stream_span> sources;
            std::vector<llama_kv_stream_prefetch_request> requests;
            sources.reserve(3); requests.reserve(wave.requests);
            const auto append=[&](size_t token,size_t count,size_t ko,size_t vo) {
                if (!count) return true;
                if (!sources.empty()) {
                    auto & previous=sources.back();
                    if (previous.token_begin+previous.tokens == token &&
                            previous.k_offset+previous.tokens*s.page.k_token_bytes == ko &&
                            previous.v_offset+previous.tokens*s.page.v_token_bytes == vo) {
                        previous.tokens+=count; return true;
                    }
                }
                if (sources.size() == 3) return false;
                sources.push_back({s.binding.buffer,s.binding.buffer,token,count,ko,vo}); return true;
            };
            const size_t wave_first=prefix_pending ? 0 : first;
            if (prefix_pending) {
                const auto & planes=s.placement(layer);
                if (!append(0,prefix,planes.offset,planes.offset+planes.planes.v_offset)) return false;
            }
            size_t end=first;
            for (size_t i=0;i<wave.requests;++i) {
                const auto * request=s.sequence->plan.request(i);
                if (!request || request->layer != s.sequence->next || request->first != end || !request->submitted ||
                        request->tokens > padded-end || request->pages > slots || request->slot > slots-request->pages) return false;
                if (!append(request->first,request->tokens,request->slot*s.page.k_bytes,
                        s.layout.ring.v_offset+request->slot*s.page.v_bytes)) return false;
                requests.push_back(*request); end+=request->tokens;
            }
            k=s.descriptor(layer,false,padded); v=s.descriptor(layer,true,padded);
            k.buffer=v.buffer=s.binding.buffer;
            if (!k.data) k.data=s.binding.base;
            if (!v.data) v.data=s.binding.base;
            op=*output; op.op=GGML_OP_FLASH_ATTN_EXT;
            std::memset(op.src,0,sizeof(op.src)); std::memset(op.op_params,0,sizeof(op.op_params));
            std::memcpy(op.op_params,&scale,sizeof(scale)); ggml_prec_set_acc(&op,GGML_PREC_F32);
            ggml_backend_execution_set_external_workspace(&op,ggml_backend_execution_has_external_workspace(output));
            if (bounded_prefill) ggml_backend_execution_set_stock_conversion(&op,true);
            op.src[0]=q; op.src[1]=&k; op.src[2]=&v;
            if (compact_mask) {
                if (!ggml_backend_execution_set_mask_bounds(&op,mask)) return false;
            } else op.src[3]=mask;
            for (const auto & request : requests)
                if (!request.reused && !s.copy_ops->acquire_span(s.copies.get(),request.slot,request.pages)) return false;
            const ggml_kv_stream_span_plan_view view{s.binding.config.shape,sources.data(),sources.size(),padded,size_t(q->ne[1])};
            if (!ops->resume_spans(s.backend,&op,wb,resume_plan,view,wave_first,end)) return false;
            ++s.attention_calls; prefix_pending=false;
            for (const auto & request : requests) {
                if (request.reused) s.sequence->reused_pending=true;
                else if (!s.copy_ops->release_span(s.copies.get(),request.slot,request.pages)) return false;
            }
            for (const auto & request : requests)
                if (!s.sequence->plan.consume(request.pages)) return false;
            if (!s.fill_sequence()) return false;
            block+=wave.pages;
            if (end == padded) { direct_result=true; return finish(); }
            continue;
        }
        size_t pages = width(block), slot = block%slots;
        size_t grouped_requests = 0;
        if (cross) {
            const auto * request = s.sequence->plan.front();
            if (!request || request->layer != s.sequence->next || request->first != first || !request->submitted) return false;
            pages = request->pages; slot = request->slot;
            grouped_requests = 1;
            // Keep DMA requests at 32 pages, but amortize resumed-attention launches over three
            // physically contiguous ready batches. Each request retains its own ready fence.
            if (resumed && span_pages == 32) {
                while (pages < resume_group_pages) {
                    const auto * next = s.sequence->plan.request(grouped_requests);
                    if (!next || next->layer != s.sequence->next || !next->submitted ||
                            next->first != first+pages*s.page.tokens || next->slot != slot+pages ||
                            next->pages > resume_group_pages-pages) break;
                    pages += next->pages;
                    ++grouped_requests;
                }
            }
        }
        const size_t count = std::min(pages*s.page.tokens,padded-first);
        const size_t live = std::min(count,active_tokens-first);
        if (!prefetch) for (int value = 0; value < 2; ++value) {
            auto staged = *s.stage[value];
            staged.data = static_cast<char *>(staged.data)+slot*(value ? s.page.v_bytes : s.page.k_bytes);
            staged.ne[0] = int64_t(count)*s.binding.config.shape.heads*(value ? s.binding.config.shape.head_dim_v : s.binding.config.shape.head_dim_k);
            staged.nb[1] = staged.nb[2] = staged.nb[3] = ggml_row_size(staged.type,staged.ne[0]);
            const size_t stride = value ? s.page.v_token_bytes : s.page.k_token_bytes;
            const auto * source = static_cast<const char *>(value ? host.v : host.k);
            if (count > live) ggml_backend_tensor_memset(&staged,0,live*stride,(count-live)*stride);
            if (s.content->host()->demand_backed()) {
                if (!s.content->host()->upload(s.backend,&staged,0,source+first*stride,live*stride,s.calls)) return false;
                ggml_backend_synchronize(s.backend);
            } else {
                ggml_backend_tensor_set(&staged,source+first*stride,0,live*stride);
                ++s.calls;
            }
            s.bytes += live*stride;
        }
        // Fallback shares the batched transfer, but never grows its one-page conversion workspace.
        for (size_t offset = 0; offset < pages; offset += s.fallback ? 1 : pages) {
            const size_t consumed = s.fallback ? 1 : pages;
            const size_t token = first+offset*s.page.tokens;
            const size_t tokens = std::min(consumed*s.page.tokens,padded-token);
            if (!describe(token,tokens,slot+offset,false)) return false;
            if (prefetch) {
                if (resumed && cross) {
                    for (size_t i=0;i<grouped_requests;++i) {
                        const auto * request=s.sequence->plan.request(i);
                        if (!request || (!request->reused && !s.copy_ops->acquire_span(
                                s.copies.get(),request->slot,request->pages))) return false;
                    }
                } else if (s.measuring) {
                    if (!s.copy_ops->acquire_span(s.copies.get(),slot+offset,consumed)) return false;
                } else for (size_t i = 0; i < consumed; ++i)
                    if (!s.copy_ops->acquire(s.copies.get(),slot+offset+i)) return false;
            }
            if (!native && !resumed && !convert_inputs()) return false;
            const auto recycle = [&] {
                if (resumed && cross) {
                    // Retain one final-consumer fence per original DMA batch. Advance the FIFO only
                    // after every batch covered by this resumed launch has a completion dependency.
                    for (size_t i=0;i<grouped_requests;++i) {
                        const auto * request=s.sequence->plan.request(i);
                        if (!request) return false;
                        if (request->reused) {
                            s.sequence->reused_pending=true;
                        } else if (s.copy_ops->version >= 10 && s.copy_ops->release_span) {
                            if (!s.copy_ops->release_span(s.copies.get(),request->slot,request->pages)) return false;
                        } else for (size_t page=0;page<request->pages;++page) {
                            if (!s.copy_ops->release(s.copies.get(),request->slot+page)) return false;
                        }
                    }
                    for (size_t i=0;i<grouped_requests;++i) {
                        const auto * request=s.sequence->plan.front();
                        if (!request || !s.sequence->plan.consume(request->pages)) return false;
                    }
                    return s.fill_sequence();
                }
                for (size_t i = 0; i < consumed; ++i) {
                    // Resumed attention is asynchronous; its event fences ring reuse on the copy stream.
                    const bool completed = !resumed && cross && s.copy_ops->version >= 3 && s.copy_ops->release_completed;
                    const bool released = completed ?
                        s.copy_ops->release_completed(s.copies.get(),slot+offset+i) : s.copy_ops->release(s.copies.get(),slot+offset+i);
                    if (!released) return false;
                }
                if (cross) return s.sequence->plan.consume(consumed) && s.fill_sequence();
                // A contiguous DMA must wait for the complete destination run to become reusable.
                return offset+consumed != pages || block+slots >= blocks || enqueue(block+slots);
            };
            if (resumed) {
                const bool last = token+tokens == padded;
                if (!ops->resume(s.backend,&op,wb,resume_plan,padded,token,last)) return false;
                ++s.attention_calls;
                if (prefetch && !recycle()) return false;
                if (last) { direct_result = true; return finish(); }
                continue;
            }
            if (native) {
                if (!gather(k.data,v.data,token,tokens) || (prefetch && !recycle())) return false;
                if (token+tokens == padded) return finish_gather();
                continue;
            }
            if (prefetch && s.fallback && !recycle()) return false;
            if (!partial(true)) return false;
            if (prefetch && !s.fallback && !recycle()) return false;
            if (token+tokens == padded) return finish();
            if (!ops->fold(s.backend,output,wb)) return false;
        }
        block += pages;
    }
    return ops->clear(s.backend,output,wb,true) && finish();
}

// Expose exact submitted tile/copy counts and configured scratch bounds for tests and diagnostics.
llama_kv_stream_write_stats llama_kv_stream_resident::last_write_stats() const noexcept { return impl->write_stats; }

// Drop the single cached graph/source reference before a caller reclaims prefill input workspace.
void llama_kv_stream_resident::release_write_workspace() {
    const bool idle_prime=impl->sequence && impl->sequence->primed && !impl->sequence->next && impl->pending_writes.empty();
    if (impl->busy || (impl->sequence && !idle_prime) || impl->capturing()) return;
    ggml_backend_synchronize(impl->backend);
    impl->writer.reset();
    impl->writer_lease.reset();
    impl->writer_base = impl->writer_bytes = 0;
}

struct llama_kv_stream_group_buffering::implementation {
    std::vector<std::shared_ptr<llama_kv_stream_content>> owners;
    std::vector<size_t> extents;
    std::vector<uint64_t> epochs;
    std::function<bool()> quiesce;
    llama_kv_stream_policy_config config;
    llama_kv_stream_policy_state state;
    llama_kv_stream_feedback_window feedback;
    ggml_backend_buffer_t parent=nullptr;
    ggml_backend_memory_region region{};
    uint64_t generation=0,revision=1;
    size_t readers=0;
    bool initialized=false,aggregate=false;
    std::vector<uint32_t> role_layers,role_readers;
    std::vector<uint32_t> resident_roles;
    llama_kv_stream_aggregate_layout aggregate_layout;
};

std::shared_ptr<llama_kv_stream_group_buffering> llama_kv_stream_group_buffering::create(
        const std::vector<std::shared_ptr<llama_kv_stream_content>> & owners,std::function<bool()> quiesce) {
    if (owners.empty() || owners.size()>size_t(LLAMA_MAX_SEQ)*LLAMA_MAX_LAYERS) return {};
    try {
        std::unordered_set<const llama_kv_stream_host *> hosts;
        for (const auto & owner:owners) {
            if (!owner || !owner->host() || !owner->host()->valid() || !hosts.insert(owner->host().get()).second) return {};
        }
        auto result=std::shared_ptr<llama_kv_stream_group_buffering>(new llama_kv_stream_group_buffering);
        result->impl=std::make_unique<implementation>();
        result->impl->owners=owners;result->impl->quiesce=std::move(quiesce);
        result->impl->extents.resize(owners.size());
        for (const auto & owner : owners) result->impl->epochs.push_back(owner->mirror_epoch());
        return result;
    } catch (const std::bad_alloc &) {return {};}
}

std::shared_ptr<llama_kv_stream_group_buffering> llama_kv_stream_group_buffering::create_aggregate(
        const std::vector<std::vector<std::shared_ptr<llama_kv_stream_content>>> & requests,std::function<bool()> quiesce) {
    return create_aggregate(requests,std::move(quiesce),{});
}

std::shared_ptr<llama_kv_stream_group_buffering> llama_kv_stream_group_buffering::create_aggregate(
        const std::vector<std::vector<std::shared_ptr<llama_kv_stream_content>>> & requests,std::function<bool()> quiesce,
        const std::vector<uint32_t> & resident_roles) {
    if (requests.empty() || requests.size()>LLAMA_MAX_SEQ || requests.front().empty() || requests.front().size()>LLAMA_MAX_LAYERS) return {};
    try {
        std::vector<std::shared_ptr<llama_kv_stream_content>> owners;
        std::vector<uint32_t> layers;
        uint32_t total_layers=0;
        for (const auto & role:requests.front()) {
            if (!role || !role->host()) return {};
            const auto count=role->host()->config().layers;
            if (!count || count>LLAMA_MAX_LAYERS-total_layers) return {};
            total_layers+=count;layers.push_back(count);
        }
        for (const auto & request:requests) {
            if (request.size()!=layers.size()) return {};
            for (size_t role=0;role<request.size();++role) {
                if (!request[role] || !request[role]->host() || request[role]->host()->config().layers!=layers[role]) return {};
                owners.push_back(request[role]);
            }
        }
        std::vector<uint8_t> preferred(layers.size());
        for (auto role:resident_roles) {
            if (role>=layers.size() || preferred[role]) return {};
            preferred[role]=true;
        }
        auto result=create(owners,std::move(quiesce));if (!result) return {};
        result->impl->aggregate=true;result->impl->role_layers=std::move(layers);
        result->impl->resident_roles=resident_roles;
        result->impl->role_readers.resize(result->impl->role_layers.size());return result;
    } catch (const std::bad_alloc &) {return {};}
}

llama_kv_stream_group_buffering::~llama_kv_stream_group_buffering() = default;
llama_kv_stream_policy_state llama_kv_stream_group_buffering::snapshot() const {return impl->state;}

struct llama_kv_stream_group_reader::implementation {
    struct source {
        llama_kv_stream_group_reader_source config;
        resident_lease_ptr lease{nullptr,ggml_backend_memory_lease_free};
        ggml_kv_stream_layout ring;
        llama_kv_stream_policy_layout placement;
        ggml_context_ptr metadata;
        std::vector<std::pair<ggml_tensor *,ggml_tensor *>> prefix;
        struct pending_mirror_stamp {uint64_t generation=0,epoch=0;size_t stable=0,tokens=0;};
        std::vector<pending_mirror_stamp> pending_mirror;
        struct publication_stamp {pending_mirror_stamp identity;uint8_t planes=0;bool acknowledged=false;};
        std::vector<publication_stamp> publications;
        llama_kv_stream_ring_cache pending_pages;
        std::vector<uint8_t> queued;
        size_t slots=0;
        uint64_t frontier_generation=0,mirror_epoch=0;
        uint64_t policy_revision=0;
        size_t policy_owner=0;
        bool buffering_registered=false;
        uint64_t frame_feedback=0;
        std::array<uint64_t,2> accepted_feedback{};
        bool prefix_ready=false,ring_started=false,feedback_startup_pending=false;
        std::unique_ptr<void,void (*)(void *)> queue{nullptr,[](void *) {}};
        llama_kv_stream_prefetch_plan plan;
        std::vector<size_t> last_use,demand_last;
        std::vector<uint8_t> held,consumed;
        std::vector<bool> layer_sampled;
        size_t next=0,virtual_first=0;
    };
    ggml_backend_t backend=nullptr;
    const ggml_kv_stream_copy_ops * copies=nullptr;
    const ggml_kv_stream_registered_copy_ops * registered=nullptr;
    resident_lease_ptr staging{nullptr,ggml_backend_memory_lease_free};
    std::vector<source> sources;
    std::vector<resident_page_plan_ptr> page_plans;
    std::vector<resident_span_plan_ptr> span_plans;
    ggml_kv_stream_layout tile;
    std::function<bool(uint32_t)> current;
    std::function<bool()> storage_current;
    std::vector<ggml_kv_stream_gather_row> columns;
    uint32_t layer=0,staging_tiles=1;
    size_t next=0,resident_bytes=0;
    bool active=false,wide_prefill=false,pending=false;
    bool pipeline=false,sequence=false,retain_pages=false,contiguous_single=false;
    bool early_primed=false,early_seed=false,first_producer_fence=false;
    uint64_t early_generation=0,early_epoch=0,early_revision=0;
    size_t early_tokens=0,early_stable=0;
    uint32_t early_layer=0,first_layer_hint=UINT32_MAX;
    bool request_pipeline=false;
    uint32_t next_layer=0;
    llama_kv_stream_prefetch_stats stats;
    std::shared_ptr<llama_kv_stream_group_buffering> aggregate;
    source shared;
    size_t aggregate_role=0;
    bool aggregate_registered=false;
    struct readonly_source_stamp {
        const llama_kv_stream_content * content=nullptr;
        uint64_t generation=0,epoch=0;
        size_t tokens=0;
    };
    std::vector<readonly_source_stamp> readonly_sources;
    uint64_t readonly_revision=0;
    bool readonly_cached=false,readonly_reuse=false,readonly_frame=false;
    bool append_frame=false,append_pending=false;
    size_t readonly_start_slot=0;
    const bool trace_page_attention=[] {
        const char * value=std::getenv("GGML_CUDA_KV_PAGE_TRACE");
        return value && std::strcmp(value,"1")==0;
    }();
    llama_kv_stream_feedback_context frame_context{1,true,false};
    source & transport(source & value) {return aggregate ? shared : value;}
    void discard_readonly_cache() {
        readonly_cached=readonly_reuse=readonly_frame=append_frame=append_pending=false;
        readonly_start_slot=0;readonly_sources.clear();
    }
    bool readonly_stamp_current() const {
        if (!aggregate || readonly_revision!=aggregate->impl->revision || readonly_sources.size()!=sources.size() ||
                !placement_current()) return false;
        for (size_t i=0;i<sources.size();++i) {
            const auto & value=sources[i].config;const auto & stamp=readonly_sources[i];
            if (!value.content || value.content.get()!=stamp.content || value.content->generation()!=stamp.generation ||
                    value.content->mirror_epoch()!=stamp.epoch || value.tokens!=stamp.tokens ||
                    value.stable_tokens!=stamp.tokens) return false;
        }
        return true;
    }
    bool retain_last_append_layer() {
        if (!append_frame || !aggregate || !storage_current || !storage_current() || !placement_current() ||
                sources.size()!=1 || layer+1!=sources.front().placement.layers.size()) return false;
        const auto & value=sources.front();const auto & config=value.config;
        if (!config.content || config.content->generation()!=value.frontier_generation ||
                config.content->mirror_epoch()!=value.mirror_epoch) return false;
        const size_t pages=config.tokens/256+(config.tokens%256!=0);
        const size_t first=std::min(pages,value.placement.layers[layer].planes.tokens/256);
        if (first==pages || pages-first>shared.slots) return false;
        for (size_t candidate=0;candidate<shared.slots;++candidate) {
            bool complete=true;
            for (size_t i=0;i<pages-first && complete;++i)
                complete=shared.pending_pages.contains((candidate+i)%shared.slots,layer,
                    value.virtual_first+(first+i)*256,std::min(size_t(256),config.tokens-(first+i)*256));
            if (!complete) continue;
            readonly_sources={{config.content.get(),config.content->generation(),value.mirror_epoch,config.tokens}};
            readonly_revision=aggregate->impl->revision;readonly_start_slot=candidate;return true;
        }
        return false;
    }

    bool placement_current() const {
        if (!aggregate) return true;
        const auto & binding=*aggregate->impl;
        if (shared.policy_revision!=binding.revision) return false;
        const auto & prepared=binding.aggregate_layout.requirements.owner_pages;
        for (const auto & value:sources) {
            const size_t pages=value.config.tokens/256+(value.config.tokens%256!=0);
            if (value.policy_owner>=prepared.size() || pages>prepared[value.policy_owner]) return false;
        }
        return true;
    }

    bool configure_aggregate(source & value,const llama_kv_stream_policy_config & config) {
        auto & b=*aggregate->impl;
        const auto found=std::find_if(b.owners.begin(),b.owners.end(),[&](const auto & owner) {return owner->host()==value.config.host;});
        if (found==b.owners.end() || config.double_buffer) return false;
        value.policy_owner=size_t(found-b.owners.begin());
        const size_t role=value.policy_owner%b.role_layers.size(),request=value.policy_owner/b.role_layers.size();
        if (role!=aggregate_role || b.role_readers[role] || (!b.quiesce && b.readers)) return false;
        auto hosts=value.config.owning_caches;if (hosts.empty()) hosts.push_back(value.config.host);
        if (hosts.size()!=b.role_layers.size()) return false;
        for (size_t i=0;i<hosts.size();++i) if (hosts[i]!=b.owners[request*b.role_layers.size()+i]->host()) return false;
        ggml_backend_memory_region region;
        if (!ggml_backend_memory_lease_get_region(value.lease.get(),&region)) return false;
        if (!b.initialized) {
            b.config=config;
            if (llama_kv_stream_policy_initialize(config,b.state).status!=llama_kv_stream_policy_status::success) return false;
            b.parent=ggml_backend_memory_lease_parent(value.lease.get());b.region=region;
            b.generation=ggml_backend_memory_lease_generation(value.lease.get());b.initialized=true;
        } else if (b.parent!=ggml_backend_memory_lease_parent(value.lease.get()) ||
                b.generation!=ggml_backend_memory_lease_generation(value.lease.get()) || b.region.offset!=region.offset ||
                b.region.size!=region.size || b.config.pool_bytes!=config.pool_bytes || b.config.layers!=config.layers) return false;
        return true;
    }

    bool preserve_aggregate(const llama_kv_stream_aggregate_layout & next) {
        auto & b=*aggregate->impl;
        const auto & old=b.aggregate_layout;
        if (sources.empty() || (storage_current ? !storage_current() : !current || !current(0)) || old.owners.size()!=b.owners.size() ||
                next.owners.size()!=b.owners.size()) return false;
        auto * pool=ggml_backend_memory_lease_buffer(sources.front().lease.get());
        auto * scratch=ggml_backend_memory_lease_buffer(staging.get());
        if (!pool || !scratch || ggml_backend_memory_lease_parent(staging.get())!=b.parent ||
                ggml_backend_memory_lease_generation(staging.get())!=b.generation) return false;
        const size_t capacity=ggml_backend_buffer_get_size(pool);
        std::vector<llama_kv_stream_resident_move> moves;
        std::vector<std::vector<llama_kv_stream_rows>> changed(b.owners.size()),acknowledged(b.owners.size());
        for (size_t owner=0;owner<b.owners.size();++owner) {
            const auto & content=b.owners[owner];
            if (old.owners[owner].size()!=next.owners[owner].size()) return false;
            for (size_t layer=0;layer<next.owners[owner].size();++layer) {
                const auto & a=old.owners[owner][layer];const auto & z=next.owners[owner][layer];
                if (a.offset==z.offset && a.capacity_pages==z.capacity_pages && a.planes.v_offset==z.planes.v_offset) continue;
                if (a.capacity_pages>SIZE_MAX/256 || z.capacity_pages>SIZE_MAX/256) return false;
                const size_t maximum=std::min(content->host()->layout().tokens,
                    std::max(size_t(a.capacity_pages),size_t(z.capacity_pages))*256);
                const size_t retained=std::min({content->host()->layout().tokens,b.extents[owner],
                    size_t(a.capacity_pages)*256,size_t(z.capacity_pages)*256});
                std::vector<llama_kv_stream_rows> clean;
                if (!content->clean_ranges({{uint32_t(layer),ggml_kv_stream_operand::k,0,retained},
                        {uint32_t(layer),ggml_kv_stream_operand::v,0,retained}},clean)) return false;
                acknowledged[owner].insert(acknowledged[owner].end(),clean.begin(),clean.end());
                for (const auto & rows:clean) {
                    const bool value=rows.operand==ggml_kv_stream_operand::v;
                    const size_t stride=value ? a.planes.v_token_bytes : a.planes.k_token_bytes;
                    const size_t next_stride=value ? z.planes.v_token_bytes : z.planes.k_token_bytes;
                    const size_t old_plane=value ? a.planes.v_offset : 0,new_plane=value ? z.planes.v_offset : 0;
                    if (!stride || stride!=next_stride || rows.first>SIZE_MAX/stride || rows.count>SIZE_MAX/stride ||
                            a.offset>capacity || old_plane>capacity-a.offset ||
                            z.offset>capacity || new_plane>capacity-z.offset) return false;
                    const size_t first=rows.first*stride,bytes=rows.count*stride;
                    const size_t source=a.offset+old_plane,destination=z.offset+new_plane;
                    if (first>capacity-source || bytes>capacity-source-first ||
                            first>capacity-destination || bytes>capacity-destination-first) return false;
                    moves.push_back({source+first,destination+first,bytes});
                }
                if (maximum) for (auto operand:{ggml_kv_stream_operand::k,ggml_kv_stream_operand::v})
                    changed[owner].push_back({uint32_t(layer),operand,0,maximum});
            }
        }
        // Failed moves leave every affected row dirty. Only completed, previously clean runs are acknowledged.
        for (size_t owner=0;owner<b.owners.size();++owner)
            if (!b.owners[owner]->invalidate_mirror_rows(changed[owner])) return false;
        if (!llama_kv_stream_resident_moves_apply(backend,pool,scratch,moves)) return false;
        for (size_t owner=0;owner<b.owners.size();++owner)
            if (!b.owners[owner]->flush(acknowledged[owner],[](const auto &) {return true;})) return false;
        return true;
    }

    bool propose_aggregate(bool feedback=true,bool initialize_only=false) {
        auto & b=*aggregate->impl;
        for (size_t i=0;i<b.owners.size();++i) if (b.owners[i]->mirror_epoch()!=b.epochs[i]) return false;
        llama_kv_stream_aggregate_requirements requirements;
        if (!llama_kv_stream_aggregate_requirements_make(b.role_layers,b.extents,requirements) || !requirements.active_tokens) return false;
        llama_kv_stream_policy_decision decision;decision.next=b.state;
        const bool train=feedback && (sources.size()>1 || (frame_context.decode && frame_context.query_tokens==1));
        if (!initialize_only && llama_kv_stream_policy_step(b.config,b.state,
                {requirements.active_tokens,std::max(1u,frame_context.query_tokens),train ? b.feedback.snapshot() : llama_kv_stream_feedback{},!frame_context.decode},
                decision).status!=llama_kv_stream_policy_status::success) return false;
        if (!b.aggregate_layout.owners.empty() && !decision.layout_changed &&
                requirements.owner_pages==b.aggregate_layout.requirements.owner_pages) {b.state=std::move(decision.next);return true;}
        llama_kv_stream_aggregate_layout next;
        if (!llama_kv_stream_aggregate_prefetch_layout(b.config,decision.next,b.role_layers,b.extents,next,b.resident_roles)) return false;
        bool changed=b.aggregate_layout.owners.empty() || b.state.ring_slots!=decision.next.ring_slots;
        if (!changed) for (size_t owner=0;owner<next.owners.size();++owner) for (size_t layer=0;layer<next.owners[owner].size();++layer) {
            const auto & a=next.owners[owner][layer];const auto & old=b.aggregate_layout.owners[owner][layer];
            changed=changed || a.offset!=old.offset || a.capacity_pages!=old.capacity_pages || a.planes.v_offset!=old.planes.v_offset;
        }
        if (changed) {
            if (b.revision==UINT64_MAX || (b.quiesce && !b.quiesce())) return false;
            bool preserved=false;
            try {preserved=preserve_aggregate(next);} catch (const std::bad_alloc &) {}
            if (!preserved) for (size_t owner=0;owner<next.owners.size();++owner) for (size_t layer=0;layer<next.owners[owner].size();++layer) {
                const auto & part=next.owners[owner][layer];
                const auto * old=b.aggregate_layout.owners.empty() ? nullptr : &b.aggregate_layout.owners[owner][layer];
                if (old && part.offset==old->offset && part.capacity_pages==old->capacity_pages && part.planes.v_offset==old->planes.v_offset) continue;
                const size_t tokens=std::min(b.owners[owner]->host()->layout().tokens,std::max(size_t(part.capacity_pages),old ? size_t(old->capacity_pages) : 0)*256);
                if (tokens && !b.owners[owner]->invalidate_mirror_rows({{uint32_t(layer),ggml_kv_stream_operand::k,0,tokens},
                        {uint32_t(layer),ggml_kv_stream_operand::v,0,tokens}})) return false;
            }
            ++b.revision;
        }
        if (changed || decision.layout_changed || b.state.ring_slots!=decision.next.ring_slots) b.feedback.reset();
        b.state=std::move(decision.next);b.aggregate_layout=std::move(next);return true;
    }

    bool install_aggregate() {
        auto & b=*aggregate->impl;
        if (sources.empty() || !registered->create_multi || registered->version<2) return false;
        for (auto & value:sources) {
            if (value.config.content->mirror_epoch()!=b.epochs[value.policy_owner] ||
                    !install(value,b.config,b.state,&b.aggregate_layout.owners[value.policy_owner],true)) return false;
            value.virtual_first=b.aggregate_layout.requirements.owner_first[value.policy_owner];
        }
        shared.queue.reset();shared.lease.reset(ggml_backend_memory_lease_retain(sources.front().lease.get()));
        shared.config=sources.front().config;shared.policy_owner=sources.front().policy_owner;
        shared.config.tokens=b.aggregate_layout.requirements.role_tokens[aggregate_role];
        shared.ring=b.aggregate_layout.storage.ring;shared.slots=b.state.ring_slots;
        std::vector<ggml_kv_stream_registered_copy_source> ranges;
        for (const auto & value:sources) {llama_kv_stream_host_layer first;if (!value.config.host->layer(0,first)) return false;ranges.push_back({first.k,value.config.host->bytes()});}
        shared.queue={registered->create_multi(backend,shared.config.prepared_copies.get(),ggml_backend_memory_lease_buffer(shared.lease.get()),
            ranges.data(),ranges.size(),b.config.shape,shared.slots),copies->free};
        if (!shared.queue || !copies->measure(shared.queue.get(),true) || !shared.pending_pages.reset(shared.slots,256)) return false;
        shared.queued.assign(shared.slots,false);shared.held.assign(shared.slots,false);shared.consumed.assign(shared.slots,false);
        shared.layer_sampled.assign(shared.config.host->config().layers,false);
        shared.policy_revision=b.revision;shared.frame_feedback=0;shared.accepted_feedback={};return true;
    }

    bool adopt_aggregate() {
        auto & b=*aggregate->impl;
        if (shared.policy_revision!=b.revision && !install_aggregate()) return false;
        for (auto & value:sources) value.virtual_first=b.aggregate_layout.requirements.owner_first[value.policy_owner];
        shared.config.tokens=b.aggregate_layout.requirements.role_tokens[aggregate_role];return true;
    }

    bool configure_policy(source & source,const llama_kv_stream_policy_config & config) {
        auto & b=*source.config.buffering->impl;
        const auto & hosts=source.config.owning_caches;
        if (b.owners.size()!=(hosts.empty() ? 1 : hosts.size())) return false;
        bool found=false;
        for (size_t i=0;i<b.owners.size();++i) {
            const auto host=hosts.empty() ? source.config.host : hosts[i];
            if (b.owners[i]->host()!=host) return false;
            if (host==source.config.host) {source.policy_owner=i;found=true;}
        }
        ggml_backend_memory_region region;
        if (!found || !ggml_backend_memory_lease_get_region(source.lease.get(),&region)) return false;
        if (!b.initialized) {
            b.config=config;
            if (llama_kv_stream_policy_initialize(config,b.state).status!=llama_kv_stream_policy_status::success) return false;
            b.parent=ggml_backend_memory_lease_parent(source.lease.get());b.region=region;
            b.generation=ggml_backend_memory_lease_generation(source.lease.get());b.initialized=true;
        } else if (b.parent!=ggml_backend_memory_lease_parent(source.lease.get()) ||
                b.generation!=ggml_backend_memory_lease_generation(source.lease.get()) ||
                b.region.offset!=region.offset || b.region.size!=region.size || b.config.pool_bytes!=config.pool_bytes ||
                b.config.layers!=config.layers || (!b.quiesce && b.readers)) return false;
        b.extents[source.policy_owner]=source.config.tokens;
        return true;
    }

    bool propose_policy(source & source,bool feedback=true) {
        auto & b=*source.config.buffering->impl;
        const size_t extent=*std::max_element(b.extents.begin(),b.extents.end());
        llama_kv_stream_policy_decision decision;
        // Target and MTP readers share one uniform address map within this pool.
        if (llama_kv_stream_policy_step(b.config,b.state,{extent,1,feedback ? b.feedback.snapshot() : llama_kv_stream_feedback{},true},decision).status!=
                llama_kv_stream_policy_status::success) return false;
        if (decision.layout_changed) {
            if (b.revision==UINT64_MAX || (b.quiesce && !b.quiesce())) return false;
            for (const auto & owner : b.owners) if (!owner->reset_mirror()) return false;
            for (size_t i=0;i<b.owners.size();++i) b.epochs[i]=b.owners[i]->mirror_epoch();
            ++b.revision;b.feedback.reset();
        }
        b.state=std::move(decision.next);
        return true;
    }

    bool install(source & source,const llama_kv_stream_policy_config & config,const llama_kv_stream_policy_state & policy,
            const std::vector<llama_kv_stream_policy_layer> * local=nullptr,bool views_only=false) {
        llama_kv_stream_policy_layout placement;
        if (local) {
            placement.layers=*local;
            for (auto & layer:placement.layers) layer.cache_id=source.config.host->cache_id();
        }
        else {
        if (llama_kv_stream_policy_layout_make(config,policy,source.config.tokens,placement).status!=
                llama_kv_stream_policy_status::success) return false;
        if (!source.config.owning_caches.empty()) {
            std::vector<llama_kv_stream_policy_layer> local;
            for (const auto & layer : placement.layers) if (layer.cache_id==source.config.host->cache_id()) {
                if (layer.cache_layer!=local.size()) return false;
                local.push_back(layer);
            }
            if (local.size()!=source.config.host->config().layers) return false;
            placement.layers=std::move(local);
        }
        }
        const auto layers=source.config.host->config().layers;
        ggml_context_ptr metadata(ggml_init({size_t(layers)*2*ggml_tensor_overhead()+65536,nullptr,true}));
        if (!metadata) return false;
        std::vector<std::pair<ggml_tensor *,ggml_tensor *>> prefix(layers);
        auto * buffer=ggml_backend_memory_lease_buffer(source.lease.get());
        for (uint32_t layer=0;layer<layers;++layer) for (bool value : {false,true}) {
            const auto & entry=placement.layers[layer];const auto & planes=entry.planes;
            const auto bytes=value ? planes.v_bytes : planes.k_bytes;
            if (!bytes) continue;
            const auto type=ggml_type(value ? config.shape.type_v : config.shape.type_k);
            const size_t size=ggml_type_size(type),block=ggml_blck_size(type);
            if (!size || !block || bytes%size || bytes/size>size_t(INT64_MAX)/block) return false;
            auto * tensor=ggml_new_tensor_1d(metadata.get(),type,int64_t(bytes/size*block));
            const size_t offset=entry.offset+(value ? planes.v_offset : 0);
            if (ggml_nbytes(tensor)!=bytes || offset>config.pool_bytes || bytes>config.pool_bytes-offset ||
                    ggml_backend_buffer_get_alloc_size(buffer,tensor)!=bytes ||
                    ggml_backend_tensor_alloc(buffer,tensor,static_cast<char *>(ggml_backend_buffer_get_base(buffer))+offset)!=GGML_STATUS_SUCCESS) return false;
            (value ? prefix[layer].second : prefix[layer].first)=tensor;
        }
        ggml_kv_stream_layout ring;
        if (ggml_kv_stream_layout_make(config.shape,size_t(policy.ring_slots)*256,ring).status!=ggml_kv_stream_status::success ||
                ring.bytes>config.pool_bytes) return false;
        if (views_only) {
            source.metadata=std::move(metadata);source.prefix=std::move(prefix);source.placement=std::move(placement);
            source.ring=ring;source.slots=policy.ring_slots;
            source.pending_mirror.assign(layers,{});source.publications.assign(layers,{});
            source.policy_revision=source.config.buffering->impl->revision;
            source.mirror_epoch=source.config.content->mirror_epoch();return true;
        }
        llama_kv_stream_host_layer first;
        if (!source.config.host->layer(0,first)) return false;
        source.queue.reset();
        std::unique_ptr<void,void (*)(void *)> queue(registered->create(backend,source.config.prepared_copies.get(),buffer,
            {first.k,source.config.host->bytes()},config.shape,policy.ring_slots),copies->free);
        if (!queue || !copies->measure || !copies->poll_feedback || !copies->begin_with_feedback ||
                !copies->probe_layer || !copies->measure(queue.get(),true)) return false;
        source.queue=std::move(queue);source.metadata=std::move(metadata);source.prefix=std::move(prefix);
        source.placement=std::move(placement);source.ring=ring;source.slots=policy.ring_slots;
        source.pending_mirror.assign(layers,{});source.publications.assign(layers,{});
        if (!source.pending_pages.reset(source.slots,256)) return false;
        source.queued.assign(source.slots,false);source.held.assign(source.slots,false);source.consumed.assign(source.slots,false);
        source.layer_sampled.assign(layers,false);
        source.accepted_feedback={};source.frame_feedback=0;
        source.policy_revision=source.config.buffering->impl->revision;
        source.mirror_epoch=source.config.content->mirror_epoch();
        return true;
    }

    bool adopt_policy(source & source) {
        if (!source.config.buffering) return true;
        auto & b=*source.config.buffering->impl;
        if (source.policy_revision==b.revision) return true;
        return source.config.content->mirror_epoch()==b.epochs[source.policy_owner] && install(source,b.config,b.state);
    }

    void poll_feedback(source & source) {
        if (!source.config.buffering || !source.queue) return;
        ggml_kv_stream_copy_snapshot snapshot;
        auto & b=*source.config.buffering->impl;
        while (copies->poll_feedback(source.queue.get(),&snapshot)) {
            const auto accepted=std::find(source.accepted_feedback.begin(),source.accepted_feedback.end(),snapshot.id);
            if (!snapshot.id || accepted==source.accepted_feedback.end()) continue;
            *accepted=0;
            if (source.policy_revision==b.revision && source.config.content->mirror_epoch()==b.epochs[source.policy_owner])
                b.feedback.add(snapshot.value);
        }
    }

    void discard_early_prime() {
        if (!early_primed) return;
        if (shared.ring_started) copies->drain(shared.queue.get());
        poll_feedback(shared);
        shared.pending_pages.clear();
        std::fill(shared.queued.begin(),shared.queued.end(),false);
        shared.ring_started=false;shared.frame_feedback=0;shared.feedback_startup_pending=false;early_primed=false;
    }

    bool early_prime_matches() const {
        if (!early_primed || !aggregate || sources.size()!=1) return false;
        const auto & value=sources.front();
        return value.config.content && value.config.tokens==early_tokens && value.config.stable_tokens==early_stable &&
            value.config.content->generation()==early_generation && value.config.content->mirror_epoch()==early_epoch &&
            aggregate->impl->revision==early_revision && (!frame_context.read_only || layer==early_layer);
    }

    bool prime_stable_history() {
        if (!aggregate || sources.size()!=1 || !frame_context.whole_history || !frame_context.decode ||
                !storage_current || aggregate->impl->role_layers.size()!=1 || sources.front().placement.layers.size()<2) return true;
        if (!placement_current() || !storage_current()) return false;
        auto & value=sources.front();
        if (!value.config.content || value.config.content->generation()!=value.frontier_generation ||
                value.config.content->mirror_epoch()!=value.mirror_epoch) return false;
        const uint32_t reading=frame_context.read_only ? first_layer_hint : 0;
        if (reading>=value.placement.layers.size()) return true;
        if (frame_context.read_only && frame_context.reuse_read_only && readonly_cached &&
                layer==reading && readonly_stamp_current()) return true;
        const size_t pages=value.config.tokens/256+(value.config.tokens%256!=0);
        for (const auto & placement:value.placement.layers)
            if (pages-std::min(pages,placement.planes.tokens/256)>shared.slots) return true;
        const size_t first=std::min(pages,value.placement.layers[reading].planes.tokens/256);
        const size_t stable=value.config.stable_tokens==value.config.tokens ? pages : value.config.stable_tokens/256;
        if (stable<=first) return true;
        std::vector<ggml_kv_stream_registered_copy_fragment> fragments[2];
        const size_t padded=(stable-first)*256,tokens=std::min(padded,value.config.tokens-first*256);
        for (bool side : {false,true}) {
            const size_t stride=side ? tile.v_token_bytes : tile.k_token_bytes;
            std::vector<llama_kv_stream_host_range> ranges;
            if (!value.config.host->ranges(reading,side ? ggml_kv_stream_operand::v : ggml_kv_stream_operand::k,
                    first*256*stride,tokens*stride,ranges)) return false;
            for (const auto & range:ranges) fragments[side].push_back({range.buffer.get(),range.offset,range.bytes});
        }
        discard_readonly_cache();shared.pending_pages.clear();
        std::fill(shared.queued.begin(),shared.queued.end(),false);
        const size_t layers=value.placement.layers.size();
        const bool sample=!frame_context.read_only && frame_context.query_tokens==1 && layers>2;
        if (!copies->begin_with_feedback(shared.queue.get(),sample)) return false;
        shared.ring_started=early_primed=true;shared.frame_feedback=copies->feedback_id(shared.queue.get());
        shared.feedback_startup_pending=sample && shared.frame_feedback;
        early_generation=value.config.content->generation();early_epoch=value.config.content->mirror_epoch();
        early_revision=aggregate->impl->revision;early_tokens=value.config.tokens;early_stable=value.config.stable_tokens;early_layer=reading;
        if (!registered->enqueue(shared.queue.get(),0,fragments[0].data(),fragments[0].size(),
                fragments[1].data(),fragments[1].size(),tokens,padded,reading>0)) {
            discard_early_prime();return false;
        }
        for (size_t slot=0;slot<stable-first;++slot) {
            if (!shared.pending_pages.record(slot,reading,value.virtual_first+(first+slot)*256,
                    std::min(size_t(256),tokens-slot*256))) {discard_early_prime();return false;}
            shared.queued[slot]=true;
        }
        return true;
    }

    bool fill(source & source,bool newly_ready=false) {
        const auto submit=[&](size_t index) {
            const auto & request=*source.plan.request(index);
            if (request.submitted || !source.plan.can_submit(request)) return true;
            auto * owner=&source;
            if (aggregate) {
                const auto found=std::find_if(sources.begin(),sources.end(),[&](const auto & value) {
                    return request.first>=value.virtual_first && request.first-value.virtual_first<(value.config.tokens+255)/256*256;
                });
                if (found==sources.end()) return false;
                owner=&*found;
            }
            const size_t local_first=request.first-owner->virtual_first;
            if (request.layer>=owner->config.host->config().layers || local_first>=owner->config.tokens) return false;
            const size_t live=std::min(request.tokens,owner->config.tokens-local_first);
            if (early_seed) {
                if (!live || request.pages!=(live-1)/256+1) return false;
                bool reused=true;
                for (size_t i=0;i<request.pages;++i)
                    reused=reused && source.queued[request.slot+i] && source.pending_pages.contains(request.slot+i,
                        uint32_t(request.layer),request.first+i*256,std::min(size_t(256),live-i*256));
                if (!reused || !source.plan.mark_submitted(index)) return false;
                early_seed=false;
                stats.reused_pages+=request.pages;stats.reused_bytes+=live*(tile.k_token_bytes+tile.v_token_bytes);
                stats.feedback_uploads+=request.stable && request.layer>0;
                return true;
            }
            if (readonly_reuse && request.stable) {
                if (!live || request.pages!=(live-1)/256+1) return false;
                bool cached=true;
                for (size_t i=0;i<request.pages;++i)
                    cached=cached && source.pending_pages.contains(request.slot+i,uint32_t(request.layer),
                        request.first+i*256,std::min(size_t(256),live-i*256));
                if (cached) {
                    if (!source.plan.mark_submitted(index,true)) return false;
                    for (size_t i=0;i<request.pages;++i) source.queued[request.slot+i]=true;
                    stats.reused_pages+=request.pages;stats.reused_bytes+=live*(tile.k_token_bytes+tile.v_token_bytes);
                    return true;
                }
            }
            std::vector<ggml_kv_stream_registered_copy_fragment> fragments[2];
            for (bool value : {false,true}) {
                const size_t stride=value ? tile.v_token_bytes : tile.k_token_bytes;
                std::vector<llama_kv_stream_host_range> ranges;
                if (!owner->config.host->ranges(uint32_t(request.layer),value ? ggml_kv_stream_operand::v : ggml_kv_stream_operand::k,
                        local_first*stride,live*stride,ranges)) return false;
                for (const auto & range : ranges) fragments[value].push_back({range.buffer.get(),range.offset,range.bytes});
            }
            const bool eligible=request.stable && request.layer>0;
            if (!registered->enqueue(source.queue.get(),request.slot,fragments[0].data(),fragments[0].size(),
                    fragments[1].data(),fragments[1].size(),live,request.pages*256,eligible)) return false;
            for (size_t i=0;i<request.pages;++i) {
                const size_t first=request.first+i*256;
                if (!source.pending_pages.record(request.slot+i,uint32_t(request.layer),first,
                        std::min(size_t(256),owner->config.tokens-(first-owner->virtual_first)))) return false;
                source.queued[request.slot+i]=true;source.held[request.slot+i]=false;source.consumed[request.slot+i]=false;
            }
            if (!source.plan.mark_submitted(index)) return false;
            if (request.layer>=layer) stats.max_layer_distance=std::max(stats.max_layer_distance,request.layer-layer);
            stats.feedback_uploads+=eligible;
            return true;
        };
        if (newly_ready) for (size_t i=0;i<source.plan.pending();++i) if (!submit(i)) return false;
        llama_kv_stream_prefetch_request request;
        while (source.plan.reserve(request)) if (!submit(source.plan.pending()-1)) return false;
        size_t occupied=aggregate ? shared.plan.used() : 0;
        if (!aggregate) for (const auto & current : sources) occupied+=current.plan.used();
        stats.peak_pages=std::max(stats.peak_pages,occupied);
        return true;
    }

    bool identity_columns(const std::vector<ggml_kv_stream_gather_row> & columns,size_t count) const noexcept {
        if (sources.size()!=1 || count>columns.size() || sources.front().config.tokens>count) return false;
        const size_t real=sources.front().config.tokens;
        size_t difference=0;
        for (size_t i=0;i<real;++i) difference|=size_t(columns[i].source)|(columns[i].token^i);
        for (size_t i=real;i<count;++i) difference|=size_t(columns[i].source^UINT32_MAX);
        return difference==0;
    }

    bool start_aggregate(const std::vector<ggml_kv_stream_gather_row> & columns,size_t count,bool identity) {
        auto & stream=shared;const auto & b=*aggregate->impl;
        const bool adopted=early_prime_matches();
        if (early_primed && !adopted) discard_early_prime();
        const size_t padded=b.aggregate_layout.requirements.role_tokens[aggregate_role];
        const size_t layers=sources.front().placement.layers.size();
        stream.last_use.assign(padded/256,SIZE_MAX);
        contiguous_single=identity;
        // The complete-prefix proof has checked every real column and padded
        // sentinel. Its last use is the final live row of each page.
        if (identity) {
            const auto & source=sources.front();
            const size_t real=source.config.tokens,first_page=source.virtual_first/256,pages=(real+255)/256;
            if (first_page>stream.last_use.size() || pages>stream.last_use.size()-first_page) return false;
            for (size_t page=0;page<pages;++page) stream.last_use[first_page+page]=std::min(real,(page+1)*256)-1;
        } else for (size_t column=0;column<count;++column) {
            if (columns[column].source==UINT32_MAX) {
                continue;
            }
            const auto & owner=sources[columns[column].source];
            stream.last_use[(owner.virtual_first+columns[column].token)/256]=column;
        }
        std::vector<std::vector<llama_kv_stream_prefetch_segment>> fragments(layers);
        bool nonresident=false;
        for (size_t layer=0;layer<layers;++layer) {
            if (frame_context.read_only && layer!=this->layer) continue;
            size_t needed=0;
            for (const auto & owner:sources) {
                const size_t end=owner.virtual_first+(owner.config.tokens+255)/256*256;
                const size_t first=owner.virtual_first+std::min((owner.config.tokens+255)/256*256,owner.placement.layers[layer].planes.tokens);
                if (first==end) continue;
                const size_t stable=owner.config.stable_tokens==owner.config.tokens ? end :
                    owner.virtual_first+owner.config.stable_tokens/256*256;
                fragments[layer].push_back({first,end,std::max(first,std::min(stable,end))});
                needed+=(end-first)/256;
                for (size_t page=first/256;page<end/256;++page) if (stream.last_use[page]==SIZE_MAX) return false;
            }
            if (needed>stream.slots) return false;
            nonresident=nonresident || needed;
            std::sort(fragments[layer].begin(),fragments[layer].end(),[](const auto & a,const auto & b) {return a.first<b.first;});
        }
        const bool cacheable=frame_context.read_only && frame_context.reuse_read_only && nonresident &&
            b.role_layers.size()==1 && storage_current && storage_current();
        const bool cached=cacheable && readonly_cached && readonly_stamp_current();
        // A completed append can leave the same logical layer at a rotated ring origin.
        if (!stream.plan.start(std::vector<size_t>(layers,0),padded,padded,256,stream.slots,stream.slots,padded,{},nullptr,false,
                &fragments,cached ? readonly_start_slot : 0)) return false;
        if (!cached) readonly_start_slot=0;
        append_frame=!frame_context.read_only && frame_context.reuse_read_only && frame_context.whole_history &&
            frame_context.decode && sources.size()==1 && b.role_layers.size()==1 && nonresident && storage_current;
        append_pending=false;

        readonly_cached=false;readonly_reuse=cached;readonly_frame=cacheable;
        readonly_sources.clear();
        if (cacheable) {
            readonly_revision=b.revision;
            for (const auto & value:sources)
                readonly_sources.push_back({value.config.content.get(),value.config.content->generation(),
                    value.config.content->mirror_epoch(),value.config.tokens});
        }
        stats={};stats.primed=adopted;stats.adopted=cached || adopted;
        if (!cached && !adopted) stream.pending_pages.clear();
        if (!adopted) std::fill(stream.queued.begin(),stream.queued.end(),false);
        std::fill(stream.held.begin(),stream.held.end(),false);
        std::fill(stream.consumed.begin(),stream.consumed.end(),false);std::fill(stream.layer_sampled.begin(),stream.layer_sampled.end(),false);
        stream.ring_started=nonresident;
        if (!adopted) {stream.frame_feedback=0;stream.feedback_startup_pending=false;}
        early_seed=first_producer_fence=adopted;early_primed=false;
        if (nonresident && !adopted) {
            const bool initial_fill=std::any_of(fragments.front().begin(),fragments.front().end(),
                [](const auto & range) {return range.stable_end>range.first;});
            // Keep query eligibility; a cold two-layer run has no steady deadline.
            const bool sample=!frame_context.read_only && frame_context.decode && layers>1 &&
                (sources.size()>1 || frame_context.query_tokens==1) && (!initial_fill || layers>2);
            if (!copies->begin_with_feedback(stream.queue.get(),sample)) return false;
            stream.frame_feedback=copies->feedback_id(stream.queue.get());
            // This aggregate queue starts empty at each frame.
            // When layer zero needs old KV, the first successor deadline includes
            // that initial fill. More ring capacity cannot move its DMA ahead of
            // the initial upload; train on the subsequent steady-state deadlines.
            stream.feedback_startup_pending=sample && stream.frame_feedback && initial_fill;
        }
        this->columns.assign(columns.begin(),columns.begin()+count);sequence=pipeline=true;
        next_layer=frame_context.read_only ? this->layer : 0;return true;
    }

    bool start_sequence(const std::vector<ggml_kv_stream_gather_row> & columns,size_t count,bool identity) {
        if (aggregate) return start_aggregate(columns,count,identity);
        if (frame_context.read_only) return false;
        for (auto & source : sources) {
            if (!source.config.buffering || !source.config.content || !adopt_policy(source)) return false;
            const size_t pages=(source.config.tokens+255)/256;
            source.last_use.assign(pages,SIZE_MAX);
        }
        for (size_t col=0;col<count;++col) if (columns[col].source!=UINT32_MAX)
            sources[columns[col].source].last_use[columns[col].token/256]=col;
        for (const auto & source : sources) for (const auto & placement : source.placement.layers) {
            const size_t prefix=std::min((source.config.tokens+255)/256,placement.planes.tokens/256);
            if ((source.config.tokens+255)/256-prefix>source.slots/2) return false;
            for (size_t page=prefix;page<source.last_use.size();++page) if (source.last_use[page]==SIZE_MAX) return false;
        }
        stats={};
        for (auto & source : sources) {
            const size_t padded=(source.config.tokens+255)/256*256;
            std::vector<size_t> prefixes;
            for (const auto & placement : source.placement.layers) prefixes.push_back(std::min(padded,placement.planes.tokens));
            if (!source.plan.start(prefixes,source.config.tokens,padded,256,source.slots,
                    source.slots/2+source.slots%2,source.config.stable_tokens)) return false;
            source.pending_pages.clear();std::fill(source.queued.begin(),source.queued.end(),false);
            std::fill(source.held.begin(),source.held.end(),false);std::fill(source.consumed.begin(),source.consumed.end(),false);
            std::fill(source.layer_sampled.begin(),source.layer_sampled.end(),false);
            source.ring_started=std::any_of(prefixes.begin(),prefixes.end(),[&](size_t prefix) {return prefix<padded;});
            source.frame_feedback=0;
            if (source.ring_started) {
                if (!copies->begin_with_feedback(source.queue.get(),prefixes.size()>1)) return false;
                source.frame_feedback=copies->feedback_id(source.queue.get());
            }
        }
        this->columns.assign(columns.begin(),columns.begin()+count);sequence=pipeline=true;next_layer=0;
        return true;
    }

    bool probe(source & owner) {
        auto & source=transport(owner);
        if (!layer || source.layer_sampled[layer]) return true;
        std::vector<ggml_kv_stream_copy_range> ranges;
        for (size_t i=0;i<source.plan.pending();++i) {
            const auto & request=*source.plan.request(i);
            if (request.layer==layer && request.stable && request.submitted && !request.reused)
                ranges.push_back({request.slot,request.pages});
        }
        source.layer_sampled[layer]=true;
        const bool startup=source.feedback_startup_pending;
        source.feedback_startup_pending=false;
        // This affects telemetry only. Acquisition still enforces every copy-ready wait.
        if (startup) return true;
        return ranges.empty() || copies->probe_layer(source.queue.get(),ranges.data(),ranges.size());
    }

    bool acquire(source & owner,size_t first,size_t count) {
        auto & source=transport(owner);
        if (!pipeline) {
            if (!retain_pages) return copies->acquire_span(source.queue.get(),first,count);
            for (size_t i=0;i<count;++i) if (!source.held[first+i]) {
                if (!copies->acquire_span(source.queue.get(),first+i,1)) return false;
                source.held[first+i]=true;
            }
            return true;
        }
        if (!probe(source)) return false;
        for (size_t i=0;i<count;) {
            if (source.held[first+i]) {++i;continue;}
            const llama_kv_stream_prefetch_request * upload=nullptr;
            for (size_t j=0;j<source.plan.pending();++j) {
                const auto * request=source.plan.request(j);
                if (request->layer==layer && request->submitted && first+i>=request->slot &&
                        first+i-request->slot<request->pages) {upload=request;break;}
            }
            if (!upload) return false;
            size_t end=i+1;
            // A ready event belongs to one upload even when adjacent pages are contiguous.
            while (end<count && !source.held[first+end] && first+end<upload->slot+upload->pages) ++end;
            if (!upload->reused && !copies->acquire_span(source.queue.get(),first+i,end-i)) return false;
            std::fill(source.held.begin()+first+i,source.held.begin()+first+end,true);i=end;
        }
        return true;
    }

    bool release(source & owner,const std::vector<size_t> & physical,size_t end_column) {
        auto & source=transport(owner);
        if (!pipeline) {
            for (auto slot : physical) {
                if (retain_pages && source.demand_last[slot]>=end_column) continue;
                if (!copies->release_span(source.queue.get(),slot,1)) return false;
                if (retain_pages) source.held[slot]=false;
                source.queued[slot]=false;source.pending_pages.invalidate(slot,1);
            }
            return true;
        }
        std::vector<size_t> released;
        for (auto slot : physical) {
            const llama_kv_stream_prefetch_request * owner=nullptr;
            for (size_t i=0;i<source.plan.pending();++i) {
                const auto * request=source.plan.request(i);
                if (request->layer==layer && slot>=request->slot && slot-request->slot<request->pages) {owner=request;break;}
            }
            if (!owner) return false;
            const size_t page=owner->first/256+slot-owner->slot;
            if (source.last_use[page]>=end_column || source.consumed[slot]) continue;
            if (!source.held[slot]) return false;
            if (owner->reused) {source.held[slot]=false;source.consumed[slot]=true;continue;}
            released.push_back(slot);
        }
        std::sort(released.begin(),released.end());released.erase(std::unique(released.begin(),released.end()),released.end());
        for (size_t first=0;first<released.size();) {
            size_t end=first+1;
            while (end<released.size() && released[end]==released[end-1]+1) ++end;
            if (!copies->release_span(source.queue.get(),released[first],end-first)) return false;
            for (size_t i=first;i<end;++i) {source.held[released[i]]=false;source.consumed[released[i]]=true;}
            first=end;
        }
        size_t index=0;
        while (const auto * front=source.plan.request(index)) {
            if (aggregate && front->layer!=layer) {++index;continue;}
            size_t count=0;
            while (count<front->pages && source.consumed[front->slot+count]) ++count;
            if (!count) {if (aggregate) {++index;continue;} break;}
            const bool complete=count==front->pages;
            for (size_t i=0;i<count;++i) {
                source.queued[front->slot+i]=false;source.consumed[front->slot+i]=false;
                if (!readonly_frame && !(append_frame && layer+1==sources.front().placement.layers.size()))
                    source.pending_pages.invalidate(front->slot+i,1);
            }
            if (!(aggregate ? source.plan.consume_at(index,count) : source.plan.consume(count))) return false;
            if (aggregate && !complete) ++index;
        }
        return fill(source);
    }

    bool prepare_prefix(source & source) {
        if (!source.config.content || source.prefix_ready) return true;
        const auto & resident=source.placement.layers[layer];
        const size_t prefix=std::min(source.config.tokens,resident.planes.tokens);
        if (prefix && (!source.config.host->prepare(prefix) || !source.config.content->flush(
                {{layer,ggml_kv_stream_operand::k,0,prefix},{layer,ggml_kv_stream_operand::v,0,prefix}},
                [&](const llama_kv_stream_copy_span & span) {
                    const bool value=span.rows.operand==ggml_kv_stream_operand::v;
                    auto * tensor=value ? source.prefix[layer].second : source.prefix[layer].first;
                    const size_t stride=value ? resident.planes.v_token_bytes : resident.planes.k_token_bytes;
                    size_t calls=0;
                    if (!tensor || !source.config.host->upload(backend,tensor,span.rows.first*stride,span.data,span.bytes,calls)) return false;
                    ggml_backend_synchronize(backend);resident_bytes+=span.bytes;return true;
                }))) return false;
        source.prefix_ready=true;return true;
    }

    bool resident_span(size_t first,ggml_kv_stream_span & span) {
        const auto row=columns[first];
        if (row.source==UINT32_MAX || !sources[row.source].config.content) return false;
        auto & source=sources[row.source];
        const auto & resident=source.placement.layers[layer];
        const size_t capacity=resident.planes.tokens;
        if (row.token>=capacity) return false;
        size_t count=0;
        if (aggregate && pipeline && contiguous_single)
            count=std::min({columns.size()-first,capacity-row.token,source.config.tokens-row.token});
        else while (first+count<columns.size() && count<capacity-row.token &&
                columns[first+count].source==row.source && columns[first+count].token==row.token+count) ++count;
        count=count/256*256;
        if (!count) return false;
        auto * buffer=ggml_backend_memory_lease_buffer(source.lease.get());
        span={buffer,buffer,first,count,resident.offset+row.token*resident.planes.k_token_bytes,
            resident.offset+resident.planes.v_offset+row.token*resident.planes.v_token_bytes};
        return true;
    }

    size_t stream_pages(size_t first,size_t max_spans=3) const {
        const auto row=columns[first];
        if (row.source==UINT32_MAX || row.token%256) return 0;
        const auto & source=sources[row.source];
        const size_t prefix=source.config.content ? source.placement.layers[layer].planes.tokens : 0;
        if (row.token<prefix) return 0;
        if (aggregate && pipeline && contiguous_single) {
            const auto * front=shared.plan.front();
            llama_kv_stream_prefetch_wave wave;
            if (!front || front->layer!=layer || front->first!=source.virtual_first+row.token ||
                    !shared.plan.ready_wave(shared.slots,max_spans,wave)) return 0;
            const size_t remaining=source.config.tokens-row.token;
            // The ready event also covers the copy queue's zero-padded final page.
            return std::min(wave.pages,remaining/256+(remaining%256!=0));
        }
        const size_t capacity=aggregate ? std::min(size_t(96),shared.slots) : source.slots/2+source.slots%2;
        const size_t limit=std::min(capacity,(source.config.tokens-row.token)/256)*256;
        size_t count=0;
        while (count<limit && first+count<columns.size() &&
                columns[first+count].source==row.source && columns[first+count].token==row.token+count) ++count;
        return count/256;
    }

    bool load_page(source & source,size_t page,size_t & physical) {
        if (page>SIZE_MAX/256) return false;
        const size_t token=page*256;
        if (token>=source.config.tokens) return false;
        const size_t live=std::min(size_t(256),source.config.tokens-token);
        auto & stream=transport(source);const size_t virtual_token=source.virtual_first+token;
        if (pipeline) {
            size_t slot=0;
            if (!stream.plan.locate_page(layer,virtual_token,slot) || slot>=stream.slots || !stream.queued[slot] ||
                    !stream.pending_pages.contains(slot,layer,virtual_token,live)) return false;
            physical=slot;return true;
        }
        for (size_t slot=0;slot<stream.slots;++slot) if (stream.queued[slot] &&
                stream.pending_pages.contains(slot,layer,virtual_token,live)) {physical=slot;return true;}
        size_t slot=stream.slots;
        for (size_t i=0;i<stream.slots;++i) {
            const auto candidate=(stream.next+i)%stream.slots;
            if (!stream.queued[candidate]) {slot=candidate;break;}
        }
        if (slot==stream.slots) return false;
        std::vector<llama_kv_stream_host_range> ranges[2];
        std::vector<ggml_kv_stream_registered_copy_fragment> fragments[2];
        for (bool value : {false,true}) {
            const size_t stride=value ? tile.v_token_bytes : tile.k_token_bytes;
            if (!source.config.host->ranges(layer,value ? ggml_kv_stream_operand::v : ggml_kv_stream_operand::k,
                    token*stride,live*stride,ranges[value])) return false;
            for (const auto & range : ranges[value]) fragments[value].push_back({range.buffer.get(),range.offset,range.bytes});
        }
        if (!registered->enqueue(stream.queue.get(),slot,fragments[0].data(),fragments[0].size(),
                fragments[1].data(),fragments[1].size(),live,256,false) ||
                !stream.pending_pages.record(slot,layer,virtual_token,live)) return false;
        stream.queued[slot]=true;stream.next=(slot+1)%stream.slots;
        if (retain_pages) {
            const size_t index=virtual_token/256;
            if (index>=stream.last_use.size() || slot>=stream.demand_last.size()) return false;
            stream.demand_last[slot]=stream.last_use[index];
        }
        physical=slot;return true;
    }

    bool prime(size_t first) {
        if (!active || first!=next || first>=columns.size() || !current(layer)) return false;
        if (pipeline) {
            if (aggregate) return fill(shared);
            for (auto & source : sources) if (!fill(source)) return false;
            return true;
        }
        if (aggregate) return true;
        for (size_t index=0;index<sources.size();++index) {
            auto & source=sources[index];
            const size_t prefix=source.config.content ?
                std::min((source.config.tokens+255)/256*256,source.placement.layers[layer].planes.tokens) : 0;
            std::vector<size_t> pages;
            for (size_t col=first;col<first+256;++col) if (columns[col].source==index && columns[col].token>=prefix)
                pages.push_back(columns[col].token/256);
            std::sort(pages.begin(),pages.end());pages.erase(std::unique(pages.begin(),pages.end()),pages.end());
            const size_t ceiling=std::min(size_t(3),wide_prefill ? source.slots/2+source.slots%2 : source.slots);
            for (size_t i=0;i<std::min(pages.size(),ceiling);++i) {
                size_t slot=0;if (!load_page(source,pages[i],slot)) return false;
            }
        }
        return true;
    }
    bool attention_whole(const ggml_kv_stream_partial_ops * ops,ggml_tensor * op,ggml_backend_buffer_t workspace,
            const ggml_kv_stream_resume_plan & native,const std::vector<ggml_kv_stream_span> & values,bool & handled) {
        handled=false;
        if (!aggregate || !pipeline || !contiguous_single || native.kernel_config[0]!=2 || values.empty() || values.size()>3 ||
                ops->version<8 || !ops->spans || !ops->spans_workspace) return true;
        const auto pool=ggml_backend_memory_lease_buffer(sources.front().lease.get());
        const auto stage=ggml_backend_memory_lease_buffer(staging.get());
        std::array<ggml_kv_stream_span_source,3> mapped;
        for (size_t i=0;i<values.size();++i) {
            const auto & span=values[i];
            if (span.k_buffer!=span.v_buffer) return true;
            auto * lease=span.k_buffer==pool ? sources.front().lease.get() : span.k_buffer==stage ? staging.get() : nullptr;
            if (!lease) return true;
            mapped[i]={lease,lease,span.token_begin,span.tokens,span.k_offset,span.v_offset};
        }
        ggml_kv_stream_span_plan_t raw=nullptr;
        if (ggml_kv_stream_span_plan_make(sources.front().config.host->config().shape,mapped.data(),values.size(),
                columns.size(),native.queries,raw).status!=ggml_kv_stream_status::success) return false;
        resident_span_plan_ptr plan(raw,ggml_kv_stream_span_plan_free);
        size_t required=0;
        if (!ops->spans_workspace(backend,op,plan.get(),required) || required>ggml_backend_buffer_get_size(workspace)) return true;
        if (!current(layer)) return false;
        // Keep native span metadata and leases until queued compute drains.
        span_plans.push_back(std::move(plan));
        if (!ops->spans(backend,op,span_plans.back().get(),workspace)) return false;
        handled=true;return true;
    }

    bool attention_pages(const ggml_kv_stream_page_ops * ops, ggml_tensor * op,
            ggml_backend_memory_lease_t workspace, const ggml_kv_stream_resume_plan & native, bool & handled) {
        handled=false;
        if (!ops || !aggregate || !pipeline) return true;
        const auto & shape=sources.front().config.host->config().shape;
        const bool single_target=contiguous_single && shape.head_dim_k==512 && shape.head_dim_v==512 &&
            shape.type_k==GGML_TYPE_Q8_0 && shape.type_v==GGML_TYPE_Q4_0 && sources.size()==1 &&
            aggregate->impl->role_layers.size()==1 && frame_context.decode && frame_context.query_tokens==1 &&
            frame_context.whole_history && !frame_context.read_only && !frame_context.reuse_read_only &&
            sources.front().config.tokens>sources.front().placement.layers[layer].planes.tokens &&
            storage_current && storage_current();
        if ((contiguous_single && !single_target) || !native.span_resume ||
                native.kernel_config[0]!=2 || !ops->supports(backend,op)) return true;
        if (!current(layer)) return false;
        std::vector<std::vector<uint32_t>> indices;
        indices.reserve(sources.size());
        for (const auto & owner:sources) indices.emplace_back((owner.config.tokens+255)/256,GGML_KV_STREAM_ZERO_ROW);
        std::vector<ggml_kv_stream_page_source> pages;
        std::vector<uint32_t> rows(columns.size(),GGML_KV_STREAM_ZERO_ROW);
        std::vector<size_t> ring_pages;
        std::vector<bool> ring_seen(shared.slots);
        for (size_t column=0;column<columns.size();++column) {
            const auto row=columns[column];
            if (row.source==UINT32_MAX) continue;
            auto & owner=sources[row.source];
            const size_t page=row.token/256,first=page*256;
            auto & index=indices[row.source][page];
            if (index==GGML_KV_STREAM_ZERO_ROW) {
                if (pages.size()>=UINT32_MAX/256) return true;
                const auto & resident=owner.placement.layers[layer];
                size_t k_offset=0,v_offset=0;
                if (owner.config.content && first<resident.planes.tokens) {
                    k_offset=resident.offset+first*tile.k_token_bytes;
                    v_offset=resident.offset+resident.planes.v_offset+first*tile.v_token_bytes;
                } else {
                    size_t physical=0;
                    // Missing readiness selects native waves before attention or retirement is queued.
                    if (!load_page(owner,page,physical)) return true;
                    k_offset=physical*tile.k_bytes;v_offset=shared.ring.v_offset+physical*tile.v_bytes;
                    if (!ring_seen[physical]) {ring_pages.push_back(physical);ring_seen[physical]=true;}
                }
                index=uint32_t(pages.size());
                pages.push_back({owner.lease.get(),owner.lease.get(),std::min(size_t(256),owner.config.tokens-first),k_offset,v_offset});
            }
            rows[column]=(index<<8)|uint32_t(row.token%256);
        }
        ggml_kv_stream_page_metadata_layout metadata;
        if (pages.empty() || !ggml_kv_stream_page_metadata_layout_make(rows.size(),pages.size(),
                ggml_backend_buffer_get_size(ggml_backend_memory_lease_buffer(staging.get())),metadata)) return true;
        ggml_kv_stream_page_plan_t raw=nullptr;
        if (ggml_kv_stream_page_plan_make(sources.front().config.host->config().shape,pages.data(),pages.size(),rows.data(),rows.size(),
                0,columns.size(),native.queries,ggml_backend_memory_lease_generation(staging.get()),raw).status!=ggml_kv_stream_status::success) return false;
        resident_page_plan_ptr plan(raw,ggml_kv_stream_page_plan_free);
        page_plans.push_back(std::move(plan));
        for (auto & owner:sources) if (!prepare_prefix(owner)) return false;
        std::sort(ring_pages.begin(),ring_pages.end());
        for (size_t first=0;first<ring_pages.size();) {
            size_t end=first+1;
            while (end<ring_pages.size() && ring_pages[end]==ring_pages[end-1]+1) ++end;
            if (!acquire(sources.front(),ring_pages[first],end-first)) return false;
            first=end;
        }
        ggml_kv_stream_page_receipt receipt;
        if (!ops->execute(backend,op,workspace,staging.get(),native,raw,receipt)) return true;
        handled=true;next=columns.size();
        // Release fences the compute stream before the copy planner can overwrite these payload pages.
        if (!ring_pages.empty() && !release(sources.front(),ring_pages,columns.size())) return false;
        if (trace_page_attention) LLAMA_LOG_DEBUG("kv_page_attention: layer=%u rows=%zu pages=%zu blocks=%u native_blocks=%u metadata_bytes=%zu\n",
            layer,columns.size(),pages.size(),receipt.launched_blocks,receipt.native_blocks,receipt.metadata_bytes);
        return true;
    }
};

std::unique_ptr<llama_kv_stream_group_reader> llama_kv_stream_group_reader::create(ggml_backend_t backend,
        const std::vector<llama_kv_stream_group_reader_source> & sources,ggml_backend_memory_lease_t staging,
        std::function<bool(uint32_t)> source_current) {
    return create(backend,sources,staging,std::move(source_current),{});
}

std::unique_ptr<llama_kv_stream_group_reader> llama_kv_stream_group_reader::create(ggml_backend_t backend,
        const std::vector<llama_kv_stream_group_reader_source> & sources,ggml_backend_memory_lease_t staging,
        std::function<bool(uint32_t)> source_current,std::function<bool()> storage_current) {
    if (!backend || sources.empty() || sources.size()>LLAMA_MAX_SEQ || !staging || !source_current) return {};
    auto * device=ggml_backend_get_device(backend);
    auto * type=llama_kv_stream_device_buffer_type(device);
    auto * reg=ggml_backend_dev_backend_reg(device);
    const auto copy_get=reinterpret_cast<ggml_kv_stream_copy_ops_get>(ggml_backend_reg_get_proc_address(reg,"ggml_backend_kv_stream_copy_ops"));
    const auto registered_get=reinterpret_cast<ggml_kv_stream_registered_copy_ops_get>(ggml_backend_reg_get_proc_address(reg,"ggml_backend_kv_stream_registered_copy_ops"));
    const auto * copies=copy_get ? copy_get() : nullptr;
    const auto * registered=registered_get ? registered_get() : nullptr;
    if (!type || !copies || copies->version<12 || !copies->begin || !copies->drain || !copies->free ||
            !copies->acquire_span || !copies->release_span || !copies->gather || !registered ||
            !registered->version || !registered->create || !registered->enqueue) return {};
    try {
        auto result=std::unique_ptr<llama_kv_stream_group_reader>(new llama_kv_stream_group_reader);
        result->impl=std::make_unique<implementation>();auto & s=*result->impl;
        s.backend=backend;s.copies=copies;s.registered=registered;s.current=std::move(source_current);
        s.storage_current=std::move(storage_current);
        if (sources.front().buffering && sources.front().buffering->impl->aggregate) {
            s.aggregate=sources.front().buffering;
            auto & b=*s.aggregate->impl;
            const auto found=std::find_if(b.owners.begin(),b.owners.end(),[&](const auto & owner) {return owner->host()==sources.front().host;});
            if (found==b.owners.end()) return {};
            s.aggregate_role=size_t(found-b.owners.begin())%b.role_layers.size();
            if (b.role_readers[s.aggregate_role]) return {};
        }
        auto * parent=ggml_backend_memory_lease_parent(staging);
        const auto generation=ggml_backend_memory_lease_generation(staging);
        std::vector<ggml_backend_memory_region> regions;
        const auto accept=[&](ggml_backend_memory_lease_t lease,bool shared=false) {
            ggml_backend_memory_region region;
            auto * buffer=ggml_backend_memory_lease_buffer(lease);
            if (!lease || !buffer || !parent || ggml_backend_memory_lease_parent(lease)!=parent ||
                    !generation || ggml_backend_memory_lease_generation(lease)!=generation ||
                    ggml_backend_buffer_get_type(buffer)!=type || !ggml_backend_memory_lease_get_region(lease,&region) ||
                    !region.size || region.offset>SIZE_MAX-region.size) return false;
            for (size_t i=0;i<regions.size();++i) {
                const auto & old=regions[i];
                if (old.offset<region.offset+region.size && region.offset<old.offset+old.size)
                    return shared && i>0 && old.offset==region.offset && old.size==region.size;
            }
            regions.push_back(region);return true;
        };
        if (!accept(staging) || !sources.front().host) return {};
        const auto & shape=sources.front().host->config().shape;
        if (shape.page_tokens!=256 || ggml_kv_stream_layout_make(shape,256,s.tile).status!=ggml_kv_stream_status::success) return {};
        const size_t stage_bytes=ggml_backend_buffer_get_size(ggml_backend_memory_lease_buffer(staging));
        if (!stage_bytes || stage_bytes%s.tile.bytes || stage_bytes/s.tile.bytes>64) return {};
        s.staging_tiles=uint32_t(stage_bytes/s.tile.bytes);
        s.staging.reset(ggml_backend_memory_lease_retain(staging));
        std::vector<uint64_t> owning_ids;
        const auto same_shape=[&](const ggml_kv_stream_shape & other) {
            return other.type_k==shape.type_k && other.type_v==shape.type_v && other.head_dim_k==shape.head_dim_k &&
                other.head_dim_v==shape.head_dim_v && other.heads==shape.heads && other.page_tokens==shape.page_tokens &&
                other.alignment==shape.alignment;
        };
        for (const auto & grant : sources) {
            if (!grant.host || !grant.host->valid() || !grant.prepared_copies || !grant.pages ||
                    grant.pages>size_t(INT32_MAX)/256 || !grant.tokens || grant.tokens>grant.host->config().context_tokens ||
                    !accept(grant.pool,bool(s.aggregate))) return {};
            if ((s.aggregate && (grant.buffering!=s.aggregate || grant.prepared_copies!=sources.front().prepared_copies)) ||
                    (!s.aggregate && grant.buffering && grant.buffering->impl->aggregate)) return {};
            if (!same_shape(grant.host->config().shape) || (!grant.content && (!grant.owning_caches.empty() || grant.buffering))) return {};
            auto owners=grant.owning_caches;
            if (owners.empty()) owners.push_back(grant.host);
            bool included=false;uint32_t physical_layers=0;
            for (const auto & owner : owners) {
                if (!owner || !owner->valid() || !same_shape(owner->config().shape) ||
                        owner->config().context_tokens!=grant.host->config().context_tokens || !owner->config().cache_id ||
                        !owner->config().layers || owner->config().layers>LLAMA_MAX_LAYERS-physical_layers ||
                        std::find(owning_ids.begin(),owning_ids.end(),owner->config().cache_id)!=owning_ids.end()) return {};
                owning_ids.push_back(owner->config().cache_id);physical_layers+=owner->config().layers;
                included=included || owner==grant.host;
            }
            if (!included) return {};
            implementation::source source;source.config=grant;
            if (source.config.stable_tokens==SIZE_MAX) source.config.stable_tokens=grant.tokens;
            if (source.config.stable_tokens>grant.tokens) return {};
            source.lease.reset(ggml_backend_memory_lease_retain(grant.pool));source.slots=grant.pages;
            if (grant.content) {
                if (grant.content->host()!=grant.host || grant.host->config().layers>LLAMA_MAX_LAYERS) return {};
                const auto get=reinterpret_cast<ggml_kv_stream_partial_ops_get>(ggml_backend_reg_get_proc_address(reg,"ggml_backend_kv_stream_partial_ops"));
                const auto * partial=get ? get() : nullptr;
                if (!partial || !partial->capabilities) return {};
                llama_kv_stream_policy_config config;
                config.shape=shape;config.capabilities=partial->capabilities(backend,shape.type_k,shape.type_v);
                config.double_buffer=bool(grant.buffering) && !s.aggregate;
                config.layers=physical_layers;config.pool_bytes=ggml_backend_buffer_get_size(ggml_backend_memory_lease_buffer(grant.pool));
                if (!grant.owning_caches.empty()) for (const auto & owner : owners)
                    config.caches.push_back({owner->config().cache_id,owner->config().layers});
                if (s.aggregate) {
                    config.caches.clear();const auto & b=*s.aggregate->impl;
                    for (size_t role=0;role<b.role_layers.size();++role) config.caches.push_back({b.owners[role]->host()->cache_id(),b.role_layers[role]});
                    if (!s.configure_aggregate(source,config)) return {};
                } else if (grant.buffering) {
                    if (!s.configure_policy(source,config) || !s.propose_policy(source,false) ||
                            !s.install(source,config,grant.buffering->impl->state)) return {};
                } else {
                llama_kv_stream_policy_state policy;
                if (llama_kv_stream_policy_initialize(config,policy).status!=llama_kv_stream_policy_status::success ||
                        policy.budget.pages!=grant.pages ||
                        llama_kv_stream_policy_layout_make(config,policy,grant.tokens,source.placement).status!=llama_kv_stream_policy_status::success) return {};
                if (!grant.owning_caches.empty()) {
                    std::vector<llama_kv_stream_policy_layer> local;
                    for (const auto & layer : source.placement.layers) if (layer.cache_id==grant.host->config().cache_id) {
                        if (layer.cache_layer!=local.size()) return {};
                        local.push_back(layer);
                    }
                    if (local.size()!=grant.host->config().layers) return {};
                    source.placement.layers=std::move(local);
                }
                const auto layers=grant.host->config().layers;
                source.slots=policy.ring_slots;
                source.metadata.reset(ggml_init({size_t(layers)*2*ggml_tensor_overhead()+65536,nullptr,true}));
                if (!source.metadata) return {};
                source.prefix.resize(layers);source.pending_mirror.resize(layers);source.publications.resize(layers);
                auto * buffer=ggml_backend_memory_lease_buffer(grant.pool);
                for (uint32_t layer=0;layer<layers;++layer) for (bool value : {false,true}) {
                    const auto & entry=source.placement.layers[layer];const auto & planes=entry.planes;
                    const auto bytes=value ? planes.v_bytes : planes.k_bytes;
                    if (!bytes) continue;
                    const auto dtype=ggml_type(value ? shape.type_v : shape.type_k);
                    const size_t size=ggml_type_size(dtype),block=ggml_blck_size(dtype);
                    if (!size || !block || bytes%size || bytes/size>size_t(INT64_MAX)/block) return {};
                    auto * tensor=ggml_new_tensor_1d(source.metadata.get(),dtype,int64_t(bytes/size*block));
                    const size_t offset=entry.offset+(value ? planes.v_offset : 0);
                    if (ggml_nbytes(tensor)!=bytes || offset>config.pool_bytes || bytes>config.pool_bytes-offset ||
                            ggml_backend_buffer_get_alloc_size(buffer,tensor)!=bytes ||
                            ggml_backend_tensor_alloc(buffer,tensor,static_cast<char *>(ggml_backend_buffer_get_base(buffer))+offset)!=GGML_STATUS_SUCCESS) return {};
                    (value ? source.prefix[layer].second : source.prefix[layer].first)=tensor;
                }
                }
            }
            if (!grant.buffering) {
            if (ggml_kv_stream_layout_make(shape,source.slots*256,source.ring).status!=ggml_kv_stream_status::success ||
                    source.ring.bytes>ggml_backend_buffer_get_size(ggml_backend_memory_lease_buffer(grant.pool))) return {};
            if (!source.pending_pages.reset(source.slots,256)) return {};
            source.queued.resize(source.slots);
            llama_kv_stream_host_layer first;
            if (!grant.host->layer(0,first)) return {};
            source.queue={registered->create(backend,grant.prepared_copies.get(),ggml_backend_memory_lease_buffer(grant.pool),
                {first.k,grant.host->bytes()},shape,source.slots),copies->free};
            if (!source.queue) return {};
            }
            size_t resident=0,streamed=0,streamed_layers=0;
            for (const auto & layer : source.placement.layers) {
                resident+=layer.resident_live_pages;streamed+=layer.streamed_pages;streamed_layers+=layer.streamed_pages!=0;
            }
            if (!s.aggregate) LLAMA_LOG_DEBUG("stream_group_reader: cache=%" PRIu64 " tokens=%zu pool_pages=%zu ring_slots=%zu resident_live_pages_total=%zu streamed_pages_total=%zu streamed_layers=%zu\n",
                grant.host->cache_id(),grant.tokens,grant.pages,source.slots,resident,streamed,streamed_layers);
            s.sources.push_back(std::move(source));
            if (grant.buffering && !s.aggregate) {++grant.buffering->impl->readers;s.sources.back().buffering_registered=true;}
        }
        if (s.aggregate) {
            auto & b=*s.aggregate->impl;
            for (size_t owner=s.aggregate_role;owner<b.extents.size();owner+=b.role_layers.size()) b.extents[owner]=0;
            for (const auto & source:s.sources) b.extents[source.policy_owner]=source.config.tokens;
            if (!s.propose_aggregate(false,true) || !s.install_aggregate()) return {};
            LLAMA_LOG_DEBUG("stream_group_aggregate: sources=%zu layers=%u pool_pages=%u ring_slots=%u active_tokens=%zu\n",
                s.sources.size(),b.config.layers,b.state.budget.pages,b.state.ring_slots,b.aggregate_layout.requirements.active_tokens);
        }
        for (auto & source : s.sources) if (source.config.content) {
            if (!source.config.content->reset_mirror()) return {};
            source.frontier_generation=source.config.content->generation();
            source.mirror_epoch=source.config.content->mirror_epoch();
            if (source.config.buffering) source.config.buffering->impl->epochs[source.policy_owner]=source.mirror_epoch;
        }
        if (s.aggregate) {
            ++s.aggregate->impl->readers;++s.aggregate->impl->role_readers[s.aggregate_role];s.aggregate_registered=true;
        }
        return result;
    } catch (const std::bad_alloc &) {return {};}
}

llama_kv_stream_group_reader::~llama_kv_stream_group_reader() {
    if (!impl) return;
    finish();
    if (impl->aggregate_registered) {--impl->aggregate->impl->readers;--impl->aggregate->impl->role_readers[impl->aggregate_role];}
    for (auto & source : impl->sources) if (source.buffering_registered) --source.config.buffering->impl->readers;
}

bool llama_kv_stream_group_reader::prepare_frame(const std::vector<llama_kv_stream_group_frontier> & frontiers,
        llama_kv_stream_feedback_context context) {
    if (context.reuse_read_only && !context.read_only && (!context.whole_history || !context.decode)) return false;
    if (context.read_only && (!context.decode || !context.query_tokens ||
            std::any_of(frontiers.begin(),frontiers.end(),[](const auto & value) {return value.tokens!=value.stable_tokens;}))) return false;
    if (!finish() || !update_frontiers(frontiers)) return false;
    try {
        auto & s=*impl;s.frame_context=context;
        if (!context.read_only || !context.reuse_read_only) s.discard_readonly_cache();
        if (context.read_only) return s.placement_current() && s.prime_stable_history();
        if (s.aggregate) {
            s.poll_feedback(s.shared);
            for (const auto & source:s.sources) s.aggregate->impl->extents[source.policy_owner]=source.config.tokens;
            return s.propose_aggregate() && s.adopt_aggregate() && s.prime_stable_history();
        }
        for (auto & source : s.sources) s.poll_feedback(source);
        for (auto & source : s.sources) if (source.config.buffering)
            source.config.buffering->impl->extents[source.policy_owner]=source.config.tokens;
        for (auto & source : s.sources) if (source.config.buffering && !s.propose_policy(source)) return false;
        for (auto & source : s.sources) if (!s.adopt_policy(source)) return false;
        return true;
    } catch (...) {finish();return false;}
}

bool llama_kv_stream_group_reader::set_first_layer_hint(uint32_t layer) noexcept {
    if (!impl || impl->sources.empty() || impl->active || impl->pending || impl->sequence || impl->early_primed ||
            layer>=impl->sources.front().config.host->config().layers) return false;
    impl->first_layer_hint=layer;return true;
}

bool llama_kv_stream_group_reader::confirm_append(const std::vector<llama_kv_stream_group_frontier> & frontiers) noexcept {
    if (!impl || !impl->append_pending) return false;
    auto & s=*impl;
    try {
        bool valid=!s.active && !s.sequence && frontiers.size()==s.sources.size() &&
            s.readonly_sources.size()==s.sources.size() && s.aggregate && s.readonly_revision==s.aggregate->impl->revision &&
            s.storage_current && s.storage_current();
        for (size_t i=0;i<s.sources.size() && valid;++i) {
            const auto & value=s.sources[i];const auto & stamp=s.readonly_sources[i];const auto & next=frontiers[i];
            const uint64_t advance=value.config.stable_tokens<value.config.tokens;
            valid=value.config.content && value.config.content.get()==stamp.content && stamp.generation<=UINT64_MAX-advance &&
                value.config.content->generation()==stamp.generation+advance && value.config.content->mirror_epoch()==stamp.epoch &&
                next.tokens==stamp.tokens && next.stable_tokens==stamp.tokens;
        }
        if (!valid || !update_frontiers(frontiers)) {s.discard_readonly_cache();return false;}
        for (size_t i=0;i<s.sources.size();++i) s.readonly_sources[i].generation=s.sources[i].config.content->generation();
        s.append_pending=false;s.readonly_cached=true;return true;
    } catch (...) {s.discard_readonly_cache();return false;}
}

bool llama_kv_stream_group_reader::update_frontiers(const std::vector<llama_kv_stream_group_frontier> & frontiers) {
    if (!impl || impl->active || frontiers.size()!=impl->sources.size()) return false;
    if (impl->sequence || impl->early_primed) for (size_t i=0;i<frontiers.size();++i)
        if ((frontiers[i].tokens!=impl->sources[i].config.tokens || frontiers[i].stable_tokens!=impl->sources[i].config.stable_tokens) && !finish()) return false;
    if (impl->aggregate) {if (!impl->adopt_aggregate()) return false;}
    else for (auto & source : impl->sources) if (!impl->adopt_policy(source)) return false;
    for (size_t i=0;i<frontiers.size();++i) {
        const auto & source=impl->sources[i];const auto & next=frontiers[i];const auto & old=source.config;
        const bool rewind=next.tokens<old.tokens;
        if (old.content && (old.content->host()!=old.host || old.content->mirror_epoch()!=source.mirror_epoch ||
                old.content->generation()<source.frontier_generation)) return false;
        if (rewind && (!old.content || old.content->generation()<=source.frontier_generation || next.stable_tokens!=next.tokens)) return false;
        if (!next.tokens || next.tokens>old.host->config().context_tokens ||
                next.stable_tokens>next.tokens || (next.tokens>old.tokens && next.stable_tokens!=old.tokens) ||
                (next.tokens==old.tokens && next.stable_tokens!=old.stable_tokens && next.stable_tokens!=next.tokens)) return false;
    }
    for (size_t i=0;i<frontiers.size();++i) {
        impl->sources[i].config.tokens=frontiers[i].tokens;
        impl->sources[i].config.stable_tokens=frontiers[i].stable_tokens;
        if (impl->sources[i].config.content) impl->sources[i].frontier_generation=impl->sources[i].config.content->generation();
    }
    return true;
}

bool llama_kv_stream_group_reader::begin(uint32_t layer,const std::vector<ggml_kv_stream_gather_row> & columns) {
    return begin_prefix(layer,columns,columns.size());
}

bool llama_kv_stream_group_reader::begin_prefix(uint32_t layer,const std::vector<ggml_kv_stream_gather_row> & columns,size_t count) {
    auto & s=*impl;
    if (s.active || !count || count>columns.size() || count>INT32_MAX || count%256) return false;
    try {
        if (!s.placement_current()) {finish();return false;}
        const auto same_columns=[&] {
            if (count!=s.columns.size()) return false;
            if (columns.data()==s.columns.data()) return true;
            if (!s.aggregate || !s.contiguous_single) return std::equal(columns.begin(),columns.begin()+count,s.columns.begin(),
                [](const auto & a,const auto & b) {return a.source==b.source && a.token==b.token;});
            const size_t real=s.sources.front().config.tokens;
            if (real>count) return false;
            // Compare against the proved identity prefix without rereading its full snapshot.
            size_t difference=0;
            for (size_t i=0;i<real;++i) difference|=size_t(columns[i].source)|(columns[i].token^i);
            for (size_t i=real;i<count;++i)
                difference|=size_t(columns[i].source^s.columns[i].source)|(columns[i].token^s.columns[i].token);
            return difference==0;
        };
        if (s.sequence && (layer!=s.next_layer || !same_columns() || !s.request_pipeline) && !finish()) return false;
        if (!s.current(layer)) {if (s.sequence || s.early_primed) finish();return false;}
        for (const auto & source : s.sources) {
            if (layer>=source.config.host->config().layers || !source.config.host->contains_rows(source.config.tokens)) return false;
        }
        const bool identity=!s.sequence && s.aggregate && s.identity_columns(columns,count);
        std::vector<bool> needs_ring;
        if (!s.sequence) {
            needs_ring.resize(s.sources.size());
            if (identity) {
                const auto & source=s.sources.front();
                needs_ring[0]=!source.config.content || source.config.tokens>source.placement.layers[layer].planes.tokens;
            } else for (size_t index=0;index<count;++index) if (const auto & row=columns[index];row.source!=UINT32_MAX) {
                if (row.source>=s.sources.size() || row.token>=s.sources[row.source].config.tokens) return false;
                const auto & source=s.sources[row.source];
                needs_ring[row.source]=needs_ring[row.source] || !source.config.content || row.token>=source.placement.layers[layer].planes.tokens;
            }
        }
        for (auto & source : s.sources) if (source.config.content && source.config.stable_tokens<source.config.tokens) {
            auto & stamp=source.pending_mirror[layer];const auto & config=source.config;
            const auto generation=config.content->generation(),epoch=config.content->mirror_epoch();
            if (stamp.generation!=generation || stamp.epoch!=epoch || stamp.stable!=config.stable_tokens || stamp.tokens!=config.tokens) {
                const size_t first=config.stable_tokens,count=config.tokens-first;
                if (!config.content->invalidate_mirror_rows({{layer,ggml_kv_stream_operand::k,first,count},
                        {layer,ggml_kv_stream_operand::v,first,count}})) return false;
                stamp={generation,epoch,first,config.tokens};
            }
        }
        s.layer=layer;s.first_layer_hint=layer;s.next=0;s.resident_bytes=0;s.active=true;s.wide_prefill=false;
        if (s.request_pipeline && !s.sequence && (layer==0 || s.frame_context.read_only)) {
            if (!s.start_sequence(columns,count,identity) && (s.aggregate ? s.shared.ring_started :
                    std::any_of(s.sources.begin(),s.sources.end(),[](const auto & source) {return source.ring_started;}))) {
                finish();return false;
            }
        }
        if (s.sequence) {
            s.pipeline=true;
            if (s.aggregate) {
                for (auto & source:s.sources) source.prefix_ready=false;
                if (((layer || s.first_producer_fence) && s.shared.ring_started && !s.copies->fence_producer(s.shared.queue.get())) ||
                        !s.shared.plan.make_ready(layer) || !s.fill(s.shared,true) || !s.probe(s.sources.front())) {finish();return false;}
                s.first_producer_fence=false;
                return true;
            }
            for (auto & source : s.sources) {
                source.prefix_ready=false;
                if (layer && source.ring_started && (!s.copies->fence_producer ||
                        !s.copies->fence_producer(source.queue.get()))) {finish();return false;}
                if (!source.plan.make_ready(layer) || !s.fill(source,true)) {finish();return false;}
            }
            return true;
        }
        std::vector<ggml_kv_stream_gather_row> next(columns.begin(),columns.begin()+count);
        s.discard_readonly_cache();
        s.pipeline=false;s.retain_pages=s.request_pipeline;
        if (s.aggregate) s.retain_pages=s.retain_pages && s.shared.slots>=2*s.sources.size();
        else for (const auto & source:s.sources) s.retain_pages=s.retain_pages && source.slots>=2;
        std::vector<size_t> previous(s.sources.size(),SIZE_MAX);
        if (s.retain_pages) for (const auto & row:next) if (row.source!=UINT32_MAX) {
            const size_t page=row.token/256;
            if (previous[row.source]!=SIZE_MAX && page<previous[row.source]) {s.retain_pages=false;break;}
            previous[row.source]=page;
        }
        if (s.retain_pages) {
            if (s.aggregate) s.shared.last_use.assign(s.aggregate->impl->aggregate_layout.requirements.role_tokens[s.aggregate_role]/256,SIZE_MAX);
            else for (auto & source:s.sources) source.last_use.assign((source.config.tokens+255)/256,SIZE_MAX);
            for (size_t column=0;column<next.size();++column) if (next[column].source!=UINT32_MAX) {
                auto & source=s.sources[next[column].source];auto & stream=s.transport(source);
                const size_t page=(source.virtual_first+next[column].token)/256;
                if (page>=stream.last_use.size()) return false;
                stream.last_use[page]=column;
            }
        }
        if (!layer) s.stats={};
        if (s.aggregate) {
            for (auto & source:s.sources) source.prefix_ready=false;
            s.shared.pending_pages.clear();std::fill(s.shared.queued.begin(),s.shared.queued.end(),false);
            std::fill(s.shared.held.begin(),s.shared.held.end(),false);s.shared.demand_last.assign(s.shared.slots,SIZE_MAX);
            s.shared.ring_started=std::any_of(needs_ring.begin(),needs_ring.end(),[](bool value) {return value;});
            if (s.shared.ring_started && !s.copies->begin_with_feedback(s.shared.queue.get(),false)) {finish();return false;}
            s.columns=std::move(next);return true;
        }
        for (size_t index=0;index<s.sources.size();++index) {
            auto & source=s.sources[index];
            source.prefix_ready=false;source.pending_pages.clear();std::fill(source.queued.begin(),source.queued.end(),false);
            source.held.assign(source.slots,false);source.demand_last.assign(source.slots,SIZE_MAX);
            source.ring_started=needs_ring[index];
            if (source.ring_started && !(source.config.buffering ? s.copies->begin_with_feedback(source.queue.get(),false) :
                    s.copies->begin(source.queue.get()))) {finish();return false;}
        }
        s.columns=std::move(next);return true;
    } catch (...) {finish();return false;}
}

bool llama_kv_stream_group_reader::gather(size_t first) {
    return gather_into(first,0,1);
}

bool llama_kv_stream_group_reader::gather_into(size_t first,size_t tile_index,size_t tiles) {
    auto & s=*impl;
    if (!s.active || first!=s.next || first>=s.columns.size()) return false;
    try {
        if (!s.current(s.layer)) return false;
        if (!tiles || tiles>s.staging_tiles || tile_index>=tiles) return false;
        ggml_kv_stream_layout destination_layout;
        if (ggml_kv_stream_layout_make(s.sources.front().config.host->config().shape,tiles*256,destination_layout).status!=ggml_kv_stream_status::success) return false;
        auto * destination=ggml_backend_memory_lease_buffer(s.staging.get());
        ggml_backend_buffer_ptr destination_view,packet_view;
        if (tiles<s.staging_tiles) {
            destination_view.reset(ggml_backend_buffer_view(destination,0,destination_layout.bytes));
            if (!destination_view) return false;
            destination=destination_view.get();
        }
        auto * builder=destination;
        if (tiles>1) {
            packet_view.reset(ggml_backend_buffer_view(destination,0,s.tile.bytes));
            if (!packet_view) return false;
            builder=packet_view.get();
        }
        bool initialize=tile_index==0;
        std::vector<ggml_kv_stream_span_plan_view> views(s.sources.size());
        for (size_t i=0;i<s.sources.size();++i) views[i]={s.sources[i].config.host->config().shape,nullptr,0,
            (s.sources[i].config.tokens+255)/256*256,1};
        std::vector<ggml_kv_stream_gather_row> packet(256);
        std::vector<ggml_kv_stream_copy_rectangle> rectangles,combined;
        std::vector<std::pair<size_t,std::vector<size_t>>> held;
        std::vector<std::pair<size_t,size_t>> required;
        for (size_t column=first;column<first+256;++column) {
            const auto row=s.columns[column];
            if (row.source==UINT32_MAX) continue;
            const auto & source=s.sources[row.source];
            const size_t prefix=source.config.content ? std::min((source.config.tokens+255)/256*256,source.placement.layers[s.layer].planes.tokens) : 0;
            if (row.token>=prefix) required.push_back({row.source,row.token/256});
        }
        std::sort(required.begin(),required.end());required.erase(std::unique(required.begin(),required.end()),required.end());
        bool coalesce=true;
        if (s.aggregate) coalesce=required.size()+(!s.pipeline && s.retain_pages ? size_t(std::count(s.shared.held.begin(),s.shared.held.end(),uint8_t(1))) : 0)<=s.shared.slots;
        else for (size_t i=0;i<s.sources.size();++i)
            coalesce=coalesce && size_t(std::count_if(required.begin(),required.end(),[&](const auto & page) {return page.first==i;}))+(!s.pipeline && s.retain_pages ? size_t(std::count(s.sources[i].held.begin(),s.sources[i].held.end(),uint8_t(1))) : 0)<=s.sources[i].slots;

        const auto submit=[&] {
            for (auto & rectangle : rectangles) {
                const bool value=rectangle.destination_offset>=s.tile.v_offset;
                rectangle.destination_offset+=tile_index*(value ? s.tile.v_bytes : s.tile.k_bytes);
                if (value) rectangle.destination_offset+=destination_layout.v_offset-s.tile.v_offset;
            }
            if (coalesce) {combined.insert(combined.end(),rectangles.begin(),rectangles.end());return true;}
            return s.copies->gather(s.backend,destination,rectangles.data(),rectangles.size(),initialize);
        };
        for (size_t i=0;i<s.sources.size();++i) {
            auto & source=s.sources[i];
            const auto * resident=source.config.content ? &source.placement.layers[s.layer] : nullptr;
            const size_t prefix=resident ? std::min((source.config.tokens+255)/256*256,resident->planes.tokens) : 0;
            if (prefix && !s.prepare_prefix(source)) {finish();return false;}
            bool resident_packet=false;
            std::fill(packet.begin(),packet.end(),ggml_kv_stream_gather_row{});
            for (size_t col=first;col<first+256;++col) if (s.columns[col].source==i && s.columns[col].token<prefix) {
                packet[col-first]=s.columns[col];resident_packet=true;
            }
            if (resident_packet) {
                auto * buffer=ggml_backend_memory_lease_buffer(source.lease.get());
                const ggml_kv_stream_span span{buffer,buffer,0,prefix,resident->offset,resident->offset+resident->planes.v_offset};
                views[i].spans=&span;views[i].count=1;
                if (!ggml_kv_stream_gather_make(views.data(),views.size(),packet,0,
                        builder,rectangles) || !submit()) {
                    finish();return false;
                }
                views[i].spans=nullptr;views[i].count=0;initialize=false;
            }
            std::vector<size_t> pages;
            for (size_t col=first;col<first+256;++col) if (s.columns[col].source==i && s.columns[col].token>=prefix)
                pages.push_back(s.columns[col].token/256);
            std::sort(pages.begin(),pages.end());pages.erase(std::unique(pages.begin(),pages.end()),pages.end());
            for (size_t batch=0;batch<pages.size();) {
                const size_t ceiling=s.wide_prefill ? source.slots/2+source.slots%2 : source.slots;
                const size_t count=std::min({size_t(3),ceiling,pages.size()-batch});
                ggml_kv_stream_span spans[3];
                size_t physical[3];
                for (size_t part=0;part<count;++part) {
                    const size_t token=pages[batch+part]*256;
                    if (!s.load_page(source,pages[batch+part],physical[part]) ||
                            !s.acquire(source,physical[part],1)) {finish();return false;}
                    auto * buffer=ggml_backend_memory_lease_buffer(source.lease.get());
                    spans[part]={buffer,buffer,token,256,physical[part]*s.tile.k_bytes,source.ring.v_offset+physical[part]*s.tile.v_bytes};
                }
                views[i].spans=spans;views[i].count=count;
                std::fill(packet.begin(),packet.end(),ggml_kv_stream_gather_row{});
                for (size_t col=first;col<first+256;++col) if (s.columns[col].source==i &&
                        std::binary_search(pages.begin()+batch,pages.begin()+batch+count,s.columns[col].token/256)) packet[col-first]=s.columns[col];
                if (!ggml_kv_stream_gather_make(views.data(),views.size(),packet,0,
                        builder,rectangles) || !submit()) {
                    finish();return false;
                }
                if (coalesce) held.push_back({i,std::vector<size_t>(physical,physical+count)});
                else if (!s.release(source,std::vector<size_t>(physical,physical+count),first+256)) {finish();return false;}
                views[i].spans=nullptr;views[i].count=0;
                initialize=false;batch+=count;
            }
        }
        if (coalesce) {
            if (!s.copies->gather(s.backend,destination,combined.data(),combined.size(),tile_index==0)) {finish();return false;}
            for (const auto & item : held) if (!s.release(s.sources[item.first],item.second,first+256)) {finish();return false;}
        } else if (initialize && !s.copies->gather(s.backend,destination,nullptr,0,true)) {finish();return false;}
        s.next+=256;return true;
    } catch (...) {finish();return false;}
}

bool llama_kv_stream_group_reader::finish() noexcept {
    if (!impl || (!impl->active && !impl->pending && !impl->sequence && !impl->early_primed)) return true;
    auto & s=*impl;
    try {
        const bool complete=s.readonly_frame && s.frame_context.read_only && s.frame_context.reuse_read_only &&
            s.sequence && s.pipeline && !s.active && s.pending && s.next_layer==s.layer+1;
        s.discard_early_prime();
        if (s.aggregate) {if (s.shared.ring_started) s.copies->drain(s.shared.queue.get());}
        else for (auto & source:s.sources) if (source.ring_started) s.copies->drain(source.queue.get());
        ggml_backend_synchronize(s.backend);
        const bool keep=complete && s.readonly_stamp_current();
        const bool append=s.append_frame && s.sequence && s.pipeline && !s.active && s.pending &&
            s.next_layer==s.sources.front().placement.layers.size() && s.retain_last_append_layer();
        s.page_plans.clear();
        s.span_plans.clear();
        const auto close=[&](auto & source) {
            if (source.ring_started) {
                const auto copied=s.copies->stats(source.queue.get());s.stats.copy_bytes+=copied.bytes;s.stats.copy_calls+=copied.calls;
            }
            // Late telemetry trains only successful complete frames.
            if (s.sequence && s.next_layer==source.config.host->config().layers && source.frame_feedback) {
                const auto free=std::find(source.accepted_feedback.begin(),source.accepted_feedback.end(),uint64_t(0));
                if (free==source.accepted_feedback.end()) return false;
                *free=source.frame_feedback;
            }
            s.poll_feedback(source);source.frame_feedback=0;
            source.ring_started=false;source.feedback_startup_pending=false;
            if (!keep && !append) source.pending_pages.clear();
            source.plan={};
            std::fill(source.queued.begin(),source.queued.end(),false);std::fill(source.held.begin(),source.held.end(),false);
            return true;
        };
        if (s.aggregate) {if (!close(s.shared)) {s.discard_readonly_cache();return false;}}
        else for (auto & source:s.sources) if (!close(source)) {s.discard_readonly_cache();return false;}
        s.readonly_cached=keep;s.readonly_reuse=s.readonly_frame=s.append_frame=false;s.append_pending=append;
        if (!keep && !append) s.readonly_sources.clear();
        s.active=false;s.pending=false;s.sequence=false;s.pipeline=false;s.wide_prefill=false;s.early_seed=s.first_producer_fence=false;s.columns.clear();return true;
    } catch (...) {s.discard_readonly_cache();return false;}
}

size_t llama_kv_stream_group_reader::resident_upload_bytes() const noexcept {return impl ? impl->resident_bytes : 0;}
llama_kv_stream_prefetch_stats llama_kv_stream_group_reader::sequence_stats() const noexcept {
    if (!impl) return {};
    auto result=impl->stats;
    result.pending_pages=0;
    if (impl->aggregate) result.pending_pages=impl->shared.plan.used();
    else for (const auto & source : impl->sources) result.pending_pages+=source.plan.used();
    return result;
}

bool llama_kv_stream_group_reader::can_publish(ggml_backend_memory_lease_t encoded,uint32_t layer,
        const std::vector<ggml_kv_stream_gather_row> & rows) const {
    if (!impl || impl->active || !encoded || rows.empty() || rows.size()>256) return false;
    const auto & s=*impl;
    if (!s.placement_current()) return false;
    auto * buffer=ggml_backend_memory_lease_buffer(encoded);
    if (!buffer || ggml_backend_memory_lease_parent(encoded)!=ggml_backend_memory_lease_parent(s.staging.get()) ||
            ggml_backend_memory_lease_generation(encoded)!=ggml_backend_memory_lease_generation(s.staging.get())) return false;
    const auto base=uintptr_t(ggml_backend_buffer_get_base(buffer));const size_t bytes=ggml_backend_buffer_get_size(buffer);
    if (!base || bytes>UINTPTR_MAX-base) return false;
    std::vector<size_t> counts(s.sources.size());
    for (const auto & source : s.sources) {
        auto * pool=ggml_backend_memory_lease_buffer(source.lease.get());
        if (!pool || ggml_backend_buffer_get_type(buffer)!=ggml_backend_buffer_get_type(pool) ||
                !source.config.content || !source.config.host->valid() || source.config.content->host()!=source.config.host ||
                source.config.content->generation()!=source.frontier_generation || source.config.content->mirror_epoch()!=source.mirror_epoch ||
                layer>=source.placement.layers.size()) return false;
        const auto start=uintptr_t(ggml_backend_buffer_get_base(pool));const size_t size=ggml_backend_buffer_get_size(pool);
        if (!start || size>UINTPTR_MAX-start || (base<start+size && start<base+bytes)) return false;
    }
    for (const auto & row : rows) {
        if (row.source>=s.sources.size()) return false;
        const auto & source=s.sources[row.source];
        if (row.token<source.config.stable_tokens || row.token>=source.config.tokens ||
                row.token-source.config.stable_tokens!=counts[row.source] ||
                row.token>=source.placement.layers[layer].planes.tokens) return false;
        ++counts[row.source];
    }
    for (size_t index=0;index<counts.size();++index)
        if (counts[index]!=s.sources[index].config.tokens-s.sources[index].config.stable_tokens) return false;
    return true;
}

bool llama_kv_stream_group_reader::publish_encoded(ggml_backend_memory_lease_t encoded,uint32_t layer,bool value,
        const ggml_tensor * tensor,size_t first,size_t count,const std::vector<ggml_kv_stream_gather_row> & rows) {
    if (!tensor || first || count!=rows.size() || !can_publish(encoded,layer,rows)) return false;
    auto & s=*impl;
    auto * input=ggml_backend_memory_lease_buffer(encoded);
    const auto & shape=s.sources.front().config.host->config().shape;
    const size_t stride=value ? s.tile.v_token_bytes : s.tile.k_token_bytes;
    if (tensor->buffer!=input || !tensor->data || !ggml_is_contiguous(tensor) ||
            tensor->type!=ggml_type(value ? shape.type_v : shape.type_k) || count>SIZE_MAX/stride || ggml_nbytes(tensor)<count*stride) return false;
    const auto base=uintptr_t(ggml_backend_buffer_get_base(input)),data=uintptr_t(tensor->data);
    const size_t capacity=ggml_backend_buffer_get_size(input);
    if (data<base || data-base>capacity || count*stride>capacity-size_t(data-base)) return false;
    std::vector<std::vector<ggml_kv_stream_copy_rectangle>> rectangles(s.sources.size());
    std::vector<size_t> counts(s.sources.size());
    for (size_t index=0;index<rows.size();++index) {
        const auto & row=rows[index];auto & source=s.sources[row.source];
        const auto & placement=source.placement.layers[layer];
        const size_t destination=placement.offset+(value ? placement.planes.v_offset : 0)+row.token*stride;
        auto & copies=rectangles[row.source];
        if (!copies.empty() && copies.back().source_offset+copies.back().rows*stride==size_t(data-base)+index*stride &&
                copies.back().destination_offset+copies.back().rows*stride==destination) ++copies.back().rows;
        else copies.push_back({input,size_t(data-base)+index*stride,stride,destination,stride,stride,1});
        ++counts[row.source];
    }
    for (size_t index=0;index<s.sources.size();++index) if (counts[index]) {
        const auto & source=s.sources[index];const auto & stamp=source.publications[layer];
        const bool same=stamp.identity.generation==source.config.content->generation() && stamp.identity.epoch==source.mirror_epoch &&
            stamp.identity.stable==source.config.stable_tokens && stamp.identity.tokens==source.config.tokens;
        if ((same && (stamp.planes & (value ? 2 : 1))) ||
                !ggml_kv_stream_gather_validate(ggml_backend_memory_lease_buffer(source.lease.get()),rectangles[index].data(),rectangles[index].size())) return false;
    }
    for (size_t index=0;index<s.sources.size();++index) if (counts[index] && !s.copies->gather(s.backend,
            ggml_backend_memory_lease_buffer(s.sources[index].lease.get()),rectangles[index].data(),rectangles[index].size(),false)) return false;
    for (size_t index=0;index<s.sources.size();++index) if (counts[index]) {
        auto & source=s.sources[index];auto & stamp=source.publications[layer];
        const implementation::source::pending_mirror_stamp identity{source.config.content->generation(),source.mirror_epoch,
            source.config.stable_tokens,source.config.tokens};
        if (stamp.identity.generation!=identity.generation || stamp.identity.epoch!=identity.epoch ||
                stamp.identity.stable!=identity.stable || stamp.identity.tokens!=identity.tokens) stamp={identity,0,false};
        stamp.planes|=value ? 2 : 1;
    }
    return true;
}

bool llama_kv_stream_group_reader::complete_publication(uint32_t layer,const std::vector<ggml_kv_stream_gather_row> & rows,bool committed) {
    if (!impl || impl->active || rows.empty() || rows.size()>256) return false;
    auto & s=*impl;if (!s.placement_current()) return false;
    std::vector<size_t> counts(s.sources.size());
    for (const auto & row : rows) {
        if (row.source>=s.sources.size() || layer>=s.sources[row.source].publications.size()) return false;
        const auto & stamp=s.sources[row.source].publications[layer].identity;
        if (row.token<stamp.stable || row.token>=stamp.tokens || row.token-stamp.stable!=counts[row.source]) return false;
        ++counts[row.source];
    }
    for (size_t index=0;index<s.sources.size();++index) if (counts[index]) {
        const auto & source=s.sources[index];const auto & publication=source.publications[layer];const auto & stamp=publication.identity;
        if (!source.config.content || !source.config.host->valid() || source.config.content->host()!=source.config.host ||
                !ggml_backend_memory_lease_buffer(source.lease.get()) || publication.planes!=3 ||
                source.config.content->mirror_epoch()!=stamp.epoch || stamp.epoch!=source.mirror_epoch ||
                counts[index]!=stamp.tokens-stamp.stable || (committed ? !publication.acknowledged : publication.acknowledged)) return false;
        if (committed) {
            if (stamp.generation==UINT64_MAX || source.config.content->generation()!=stamp.generation+1) return false;
        } else if (source.config.content->generation()!=stamp.generation || source.config.stable_tokens!=stamp.stable || source.config.tokens!=stamp.tokens) return false;
    }
    for (size_t index=0;index<s.sources.size();++index) if (counts[index]) {
        auto & source=s.sources[index];auto & publication=source.publications[layer];const auto stamp=publication.identity;
        if (!source.config.content->flush({{layer,ggml_kv_stream_operand::k,stamp.stable,counts[index]},
                {layer,ggml_kv_stream_operand::v,stamp.stable,counts[index]}},[](const auto &) {return true;})) return false;
        if (committed) publication={};
        else {source.pending_mirror[layer]=stamp;publication.acknowledged=true;}
    }
    return true;
}

bool llama_kv_stream_group_reader::enqueue_attention(uint32_t layer,const std::vector<ggml_kv_stream_gather_row> & columns,
        ggml_tensor * op,ggml_backend_memory_lease_t workspace,bool decode) {
    return attention_impl(layer,columns,op,workspace,decode,true);
}

bool llama_kv_stream_group_reader::can_continue(uint32_t layer,size_t count) const noexcept {
    if (!impl || impl->sources.empty() || !layer || !count) return false;
    const auto & s=*impl;
    return !s.active && s.pending && s.sequence && layer==s.next_layer && count==s.columns.size() &&
        layer<s.sources.front().config.host->config().layers;
}

bool llama_kv_stream_group_reader::enqueue_continuation(uint32_t layer,ggml_tensor * op,ggml_backend_memory_lease_t workspace) {
    if (!op || !op->src[1] || op->src[1]->ne[1]<=0 || !can_continue(layer,size_t(op->src[1]->ne[1]))) return false;
    return attention_impl(layer,impl->columns,op,workspace,true,true);
}

bool llama_kv_stream_group_reader::attention(uint32_t layer,const std::vector<ggml_kv_stream_gather_row> & columns,
        ggml_tensor * op,ggml_backend_memory_lease_t workspace,bool decode) {
    return attention_impl(layer,columns,op,workspace,decode,false);
}

bool llama_kv_stream_group_reader::attention_impl(uint32_t layer,const std::vector<ggml_kv_stream_gather_row> & native_columns,
        ggml_tensor * op,ggml_backend_memory_lease_t workspace,bool decode,bool queued) {
    auto & s=*impl;
    if (s.active || !op || !workspace) return false;
    try {
        auto * registry=ggml_backend_dev_backend_reg(ggml_backend_get_device(s.backend));
        const auto get=reinterpret_cast<ggml_kv_stream_partial_ops_get>(ggml_backend_reg_get_proc_address(registry,"ggml_backend_kv_stream_partial_ops"));
        const auto * partial=get ? get() : nullptr;
        if (!partial || !partial->capabilities || !partial->resume || !partial->resume_spans) return false;
        const auto & shape=s.sources.front().config.host->config().shape;
        ggml_kv_stream_execution execution;
        if (ggml_kv_stream_attention_validate(op,{shape.head_dim_k,shape.head_dim_v,256,shape.page_tokens,shape.alignment},
                partial->capabilities(s.backend,shape.type_k,shape.type_v),256,execution).status!=ggml_kv_stream_status::success ||
                op->src[1]->type!=shape.type_k || op->src[2]->type!=shape.type_v ||
                op->src[1]->ne[2]!=shape.heads || size_t(op->src[1]->ne[1])>native_columns.size()) return false;
        auto * scratch=ggml_backend_memory_lease_buffer(workspace);
        if (!scratch || ggml_backend_memory_lease_parent(workspace)!=ggml_backend_memory_lease_parent(s.staging.get()) ||
                ggml_backend_memory_lease_generation(workspace)!=ggml_backend_memory_lease_generation(s.staging.get()) ||
                ggml_backend_buffer_get_type(scratch)!=ggml_backend_buffer_get_type(ggml_backend_memory_lease_buffer(s.staging.get()))) return false;
        struct range {uintptr_t first,last;};
        const auto buffer_range=[](ggml_backend_buffer_t buffer,range & output) {
            if (!buffer) return false;
            const auto base=uintptr_t(ggml_backend_buffer_get_base(buffer));const auto bytes=ggml_backend_buffer_get_size(buffer);
            if (!base || !bytes || bytes>UINTPTR_MAX-base) return false;
            output={base,base+bytes};return true;
        };
        const auto overlaps=[](range a,range b) {return a.first<b.last && b.first<a.last;};
        range work;
        if (!buffer_range(scratch,work)) return false;
        std::vector<range> reserved;
        range staging;
        if (!buffer_range(ggml_backend_memory_lease_buffer(s.staging.get()),staging) || overlaps(staging,work)) return false;
        reserved.push_back(staging);
        for (const auto & source : s.sources) {
            range pool;
            if (!buffer_range(ggml_backend_memory_lease_buffer(source.lease.get()),pool) || overlaps(pool,work)) return false;
            reserved.push_back(pool);
        }
        reserved.push_back(work);
        std::vector<range> inputs;
        for (const auto * tensor : {op->src[0],op->src[5] ? op->src[5] : op->src[3],op}) {
            if (!tensor || !tensor->data) return false;
            auto * buffer=tensor->buffer ? tensor->buffer : tensor->view_src ? tensor->view_src->buffer : nullptr;
            range backing;
            if (!buffer_range(buffer,backing) || ggml_backend_buft_get_device(ggml_backend_buffer_get_type(buffer))!=
                    ggml_backend_get_device(s.backend)) return false;
            size_t bytes=ggml_type_size(tensor->type);
            for (int dimension=0;dimension<4;++dimension) {
                if (tensor->ne[dimension]<=0 || tensor->ne[dimension]>INT32_MAX) return false;
                const auto count=size_t(tensor->ne[dimension]-1),stride=tensor->nb[dimension];
                if (count && stride>(SIZE_MAX-bytes)/count) return false;
                bytes+=count*stride;
            }
            const auto address=uintptr_t(tensor->data);
            if (address<backing.first || address>backing.last || bytes>backing.last-address) return false;
            const range value{address,address+bytes};
            for (const auto old : reserved) if (overlaps(value,old)) return false;
            for (const auto old : inputs) if (overlaps(value,old)) return false;
            inputs.push_back(value);
        }
        const uint32_t queries=uint32_t(op->src[0]->ne[1]),heads=uint32_t(op->src[0]->ne[2]);
        const size_t tokens=size_t(op->src[1]->ne[1]);
        ggml_kv_stream_resume_plan plan;
        size_t needed=0;
        const ggml_kv_stream_attention_request request{shape,heads,queries,tokens};
        const auto kind=decode ? ggml_kv_stream_workspace_kind::decode : ggml_kv_stream_workspace_kind::prefill;
        if (!ggml_kv_stream_resume_plan_query(partial,s.backend,request,plan) ||
                (!ggml_kv_stream_workspace_query(partial,s.backend,request,kind,needed) &&
                    (kind!=ggml_kv_stream_workspace_kind::decode || !ggml_kv_stream_workspace_query(
                        partial,s.backend,request,ggml_kv_stream_workspace_kind::prefill,needed))) ||
                needed>ggml_backend_buffer_get_size(scratch) || plan.bytes>ggml_backend_buffer_get_size(scratch)) return false;
        std::vector<ggml_kv_stream_span> spans;
        std::vector<size_t> held;
        spans.reserve(3);held.reserve(3);
        s.request_pipeline=queued && decode;
        const bool begun=begin_prefix(layer,native_columns,tokens);s.request_pipeline=false;
        if (!begun) {finish();return false;}
        const auto & columns=s.columns;
        s.wide_prefill=!decode && queries>=128;
        if (!s.prime(0)) {finish();return false;}
        bool page_handled=false;
        if (queued && decode && !s.attention_pages(ggml_kv_stream_page_ops_query(s.backend),op,workspace,plan,page_handled)) {
            finish();return false;
        }
        ggml_kv_stream_span deferred_prefix;
        bool prefix_pending=false;
        for (size_t first=0;!page_handled && first<tokens;) {
            if (!s.current(layer)) {finish();return false;}
            spans.clear();held.clear();
            if (prefix_pending) {spans.push_back(deferred_prefix);prefix_pending=false;}
            ggml_kv_stream_span resident;
            size_t held_count=0;
            implementation::source * streamed=nullptr;
            const bool direct=decode;
            const bool resident_ready=direct && s.resident_span(first,resident);
            if (resident_ready) {
                if (!s.prepare_prefix(s.sources[columns[first].source])) {finish();return false;}
                spans.push_back(resident);s.next=first+resident.tokens;
            } else if (direct && (held_count=s.stream_pages(first,3-spans.size()))) {
                streamed=&s.sources[columns[first].source];held.resize(held_count);
                auto * buffer=ggml_backend_memory_lease_buffer(streamed->lease.get());
                for (size_t part=0;part<held_count;++part) {
                    if (!s.load_page(*streamed,columns[first].token/256+part,held[part]) ||
                            (!s.pipeline && !s.acquire(*streamed,held[part],1))) {finish();return false;}
                    const ggml_kv_stream_span next{buffer,buffer,first+part*256,256,
                        held[part]*s.tile.k_bytes,streamed->ring.v_offset+held[part]*s.tile.v_bytes};
                    if (!spans.empty() && spans.back().k_offset+spans.back().tokens*s.tile.k_token_bytes==next.k_offset &&
                            spans.back().v_offset+spans.back().tokens*s.tile.v_token_bytes==next.v_offset)
                        spans.back().tokens+=256;
                    else spans.push_back(next);
                }
                if (s.pipeline) for (size_t part=0;part<held_count;) {
                    size_t end=part+1;
                    while (end<held_count && held[end]==held[end-1]+1) ++end;
                    if (!s.acquire(*streamed,held[part],end-part)) {finish();return false;}
                    part=end;
                }
                s.next=first+held_count*256;
            } else {
                const size_t tiles=queued && decode ? std::min(size_t(s.staging_tiles),(tokens-first)/256) : 1;
                for (size_t tile=0;tile<tiles;++tile)
                    if (!gather_into(first+tile*256,tile,queued && decode ? s.staging_tiles : 1)) {finish();return false;}
                ggml_kv_stream_layout staged;
                if (ggml_kv_stream_layout_make(shape,(queued && decode ? s.staging_tiles : 1)*256,staged).status!=ggml_kv_stream_status::success) {finish();return false;}
                auto * buffer=ggml_backend_memory_lease_buffer(s.staging.get());
                spans.push_back({buffer,buffer,first,tiles*256,0,staged.v_offset});
            }
            const size_t end=s.next;
            if (!streamed && end<tokens && !s.prime(end)) {finish();return false;}
            // Join the prefix to its next native wave without delaying ring-page release.
            if (resident_ready && s.aggregate && s.pipeline && plan.span_resume && end<tokens &&
                    columns[end].source==columns[first].source &&
                    (s.stream_pages(end,2) || (s.contiguous_single && tokens-end==256))) {
                deferred_prefix=resident;prefix_pending=true;first=end;continue;
            }
            auto step=*op;
            if (plan.span_resume) {
                auto logical_key=*op->src[1],logical_value=*op->src[2];
                logical_key.buffer=logical_value.buffer=nullptr;logical_key.data=logical_value.data=nullptr;
                step.src[1]=&logical_key;step.src[2]=&logical_value;
                bool whole=false;
                if (queued && decode && !spans.empty() && spans.front().token_begin==0 && end==tokens &&
                        !s.attention_whole(partial,&step,scratch,plan,spans,whole)) {finish();return false;}
                for (size_t index=0;!whole && index<spans.size();index+=3) {
                    const size_t count=std::min(size_t(3),spans.size()-index);
                    const auto & last=spans[index+count-1];
                    const ggml_kv_stream_span_plan_view wave{shape,spans.data()+index,count,tokens,queries};
                    if (!partial->resume_spans(s.backend,&step,scratch,plan,wave,spans[index].token_begin,
                            last.token_begin+last.tokens)) {finish();return false;}
                }
            } else for (size_t index=0;index<spans.size();++index) {
                const auto & span=spans[index];
                ggml_tensor key{},value{};
                for (auto * tensor : {&key,&value}) {
                    const bool side=tensor==&value;tensor->type=ggml_type(side ? shape.type_v : shape.type_k);
                    tensor->ne[0]=side ? shape.head_dim_v : shape.head_dim_k;tensor->ne[1]=int64_t(span.tokens);
                    tensor->ne[2]=shape.heads;tensor->ne[3]=1;
                    tensor->nb[0]=ggml_type_size(tensor->type);tensor->nb[1]=side ? s.tile.v_token_bytes : s.tile.k_token_bytes;
                    tensor->nb[2]=side ? s.tile.v_row_bytes : s.tile.k_row_bytes;tensor->nb[3]=tensor->nb[1]*span.tokens;
                    tensor->buffer=side ? span.v_buffer : span.k_buffer;
                    tensor->data=static_cast<uint8_t *>(ggml_backend_buffer_get_base(tensor->buffer))+(side ? span.v_offset : span.k_offset);
                }
                step.src[1]=&key;step.src[2]=&value;ggml_tensor mask;
                if (op->src[3]) {mask=*op->src[3];mask.ne[0]=int64_t(span.tokens);mask.data=static_cast<uint8_t *>(mask.data)+span.token_begin*sizeof(ggml_fp16_t);step.src[3]=&mask;}
                if (!partial->resume(s.backend,&step,scratch,plan,tokens,span.token_begin,span.token_begin+span.tokens==tokens)) {finish();return false;}
            }
            if (streamed) {
                if (!s.release(*streamed,held,end)) {finish();return false;}
                if (end<tokens && !s.prime(end)) {finish();return false;}
            }
            first=end;
        }
        if (s.pipeline) {
            s.pending=true;s.active=false;s.next_layer=layer+1;return true;
        }
        if (queued && decode && (s.aggregate ? !s.shared.ring_started :
                std::none_of(s.sources.begin(),s.sources.end(),[](const auto & source) {return source.ring_started;}))) {
            s.pending=true;s.active=false;s.columns.clear();return true;
        }
        return finish();
    } catch (...) {finish();return false;}
}
