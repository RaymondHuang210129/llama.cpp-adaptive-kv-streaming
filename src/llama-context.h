#pragma once

#include "llama.h"
#include "llama-ext.h"
#include "llama-cparams.h"
#include "llama-context-workspace.h"
#include "llama-context-memory.h"
#include "llama-graph.h"
#include "llama-adapter.h"
#include "llama-impl.h"
#include "llama-memory.h"
#include "llama-memory-recurrent-provider.h"
#include "llama-moe-cache.h"
#include "llama-kv-stream-logical-cache.h"

#include "ggml-cpp.h"
#include "ggml-opt.h"

#include <array>
#include <map>
#include <vector>

struct llama_model;
struct llama_kv_stream_slot_projection;
struct llama_kv_stream_slot_handle;
struct llama_kv_stream_selection;
class llama_kv_stream_slot_table;

// Process-local native role snapshots. Canonical full KV remains owned by the slot table.
struct llama_context_group_sequence_state {
    const llama_model * model = nullptr;
    llama_seq_id sequence = -1;
    uint64_t request_epoch = 0, cache_id = 0, cache_generation = 0;
    size_t tokens = 0;
    llama_pos draft_position = -1;
    std::vector<uint8_t> recurrent, bounded;
    std::vector<uint32_t> full_columns;
    std::vector<uint32_t> full_rows;
    uint32_t full_head = UINT32_MAX;
    // Only parked live state retains masked headroom; public checkpoints use native pruning.
    bool bounded_live = false;
};
// Parked request checkpoint. No physical GPU ownership or process-local source identity is restored.
struct llama_context_group_checkpoint {
    const llama_model * model = nullptr;
    const llama_model * auxiliary_model = nullptr;
    uint32_t slot = UINT32_MAX;
    std::vector<llama_kv_stream_logical_snapshot> histories;
    std::vector<std::shared_ptr<llama_kv_cells>> cells;
    llama_context_group_sequence_state target, auxiliary;
    // Payload accounting, separate from process RSS and container/node overhead.
    LLAMA_API size_t payload_size() const noexcept;
};
class llama_batch_allocr;
class llama_moe_cache;

class llama_io_read_i;
class llama_io_write_i;

// "memory" as in abstract memory for the context
struct llama_memory_i;
struct llama_memory_context_i;

// stores copy of the memory in device buffer. used for fast state save/load
struct llama_memory_buffer {
    int n_tensors = 0;
    size_t total_size = 0;

    ggml_backend_buffer_ptr buf;

    ggml_context_ptr ctx;

    std::vector<ggml_tensor *> org;
    std::vector<ggml_tensor *> cpy;
};

using llama_memory_buffers = std::map<ggml_backend_buffer_type_t, llama_memory_buffer>;

enum class llama_context_mode { execution, measurement, group_initialization };

struct llama_context {
    // init scheduler and compute buffers, reserve worst-case graphs
    llama_context(
            const llama_model & model,
                  llama_context_params params);
    llama_context(
            const llama_model & model,
                  llama_context_params params,
                  uint32_t serial_prediction_rows);
    llama_context(
            const llama_model & model,
                  llama_context_params params,
                  uint32_t serial_prediction_rows, bool serial_image_inputs);

    // Build topology and size storage without allocating or executing it.
    llama_context(const llama_model & model, llama_context_params params, llama_context_mode mode);
    bool is_measurement_only() const { return measurement_only; }
    // Selected-state metadata stays non-executable until all group grants are bound.
    LLAMA_API llama_context(const llama_model & model, llama_context_params params, const std::vector<llama_seq_id> & selected,
        const llama_context * prepared = nullptr);
    LLAMA_API llama_context(const llama_model & model,llama_context_params params,
        const std::vector<llama_seq_id> & selected,uint32_t prediction_rows,const llama_context * prepared = nullptr);
    bool group_storage_pending() const noexcept { return group_initializing; }
    const llama_context * group_target_context() const noexcept { return group_target; }
    // The supplied owner and measured workspace cover all selected native state and graph users.
    bool attach_group_execution(std::unique_ptr<llama_context_memory> & workspace,
        std::shared_ptr<llama_kv_stream_slot_projection> projection,std::unique_ptr<llama_memory_phase_owner> & owner,
        llama_memory_work_phase phase,uint32_t profile,uint64_t selection_revision);
    bool group_submission_allowed() const noexcept;
    // Check an exact prefill quote against the live frame, without retiring its grants.
    LLAMA_API bool group_prefill_workload_fits(const llama_context_group_plan & quote) const;
    LLAMA_API bool prepare_group_prefill_reuse(const llama_context_group_plan & quote);
    bool group_mtp_ready(uint32_t future_tokens) const noexcept;
    // Selected recurrent destinations are retained outside every draft workspace view.
    LLAMA_API bool group_recurrent_restore_isolated() const noexcept;
    bool group_restore_recurrent_after_attention();
    // Borrow already initialized chains from the same model's non-executing metadata context.
    // The frontend retains their RNG/grammar ownership through group retirement.
    LLAMA_API bool bind_group_samplers_from(const llama_context & prepared);
    // Internal phase-boundary operation; no model submission may be in progress.
    // Cost templates are advisory; replacing storage always refreshes graph measurement and admission.
    LLAMA_API bool set_serial_recurrent_placement(llama_recurrent_representation representation,
        llama_recurrent_placement_plan * quote = nullptr);
    // Compose the measured group on one caller-retained parent, or allocate its first parent.
    // quote_only describes an unbounded candidate without allocating. Normal admission is still required.
    bool initialize_group_execution(std::shared_ptr<llama_kv_stream_slot_table> table,
        std::shared_ptr<llama_kv_stream_slot_projection> projection,const llama_batch & representative,
        llama_memory_work_phase phase,uint32_t profile,uint64_t selection_revision,
        ggml_backend_buffer_t parent = nullptr,const std::vector<llama_context_group_sequence_state> & states = {},
        llama_context_memory_create_result * result = nullptr,llama_context * auxiliary = nullptr,
        std::shared_ptr<llama_kv_stream_slot_projection> auxiliary_projection = {},
        const std::vector<llama_context_group_sequence_state> & auxiliary_states = {},
        llama_context_group_plan * quote_only = nullptr);
    LLAMA_API ggml_backend_buffer_t group_parent() const noexcept;
    // Export only selected current/SWA roles after all group work has completed.
    bool save_group_sequences(std::vector<llama_context_group_sequence_state> & output);
    bool save_group_sequences(std::vector<llama_context_group_sequence_state> & output,bool retain_bounded);
    // Save any desired current/SWA snapshots first. Failed retirement stays non-executable.
    bool detach_group_execution() noexcept;
    // Drain failed work and cancel its publication before releasing selected device state.
    bool abort_group_execution() noexcept;
    // Restore only into a closed, rebound selected-state layout; the full KV checkpoint must still match.
    bool restore_group_sequences(const std::vector<llama_context_group_sequence_state> & states,
        const llama_kv_stream_slot_projection & projection);
    // Managed attention storage is quoted separately; failure preserves sizes.
    bool measure_workspace(uint32_t tokens, uint32_t sequences, uint32_t outputs,
        bool managed_full_attention, std::vector<size_t> & sizes);
    bool measure_workspace(const llama_ubatch & native_batch, bool managed_full_attention,
        std::vector<size_t> & sizes);
    bool measure_target_workload(const llama_batch & batch,
        const std::vector<llama_memory_phase_cache_identity> & selected_sources,
        llama_memory_work_phase phase, uint64_t id, llama_context_group_workload_quote & output);
    LLAMA_API llama_context_memory_create_result quote_target_group(const llama_batch & batch,
        const std::vector<llama_memory_phase_cache_identity> & selected_sources,
        llama_memory_phase_cache_identity bounded_identity, llama_memory_work_phase phase,
        uint64_t id, size_t capacity, llama_context_group_plan & output,
        llama_context * auxiliary = nullptr,
        const std::vector<llama_memory_phase_cache_identity> & auxiliary_sources = {});

    LLAMA_API ~llama_context();

    // reserve a new backend scheduler (if needed)
    // for example, when:
    //   - changing loras
    //   - changing samplers
    //   - changing attention type
    //   - etc.
    void sched_reserve();

    void synchronize();

    LLAMA_API const llama_model   & get_model()   const;
    LLAMA_API const llama_cparams & get_cparams() const;

    ggml_backend_sched_t get_sched() const;

    // Return whether at least one scheduler workspace is backed by an arena.
    bool uses_compute_arenas() const;

    // Report whether this context uses serial coordinated workspace ownership.
    bool uses_memory_coordinator() const;
    // Internal diagnostics; the context retains ownership of this scheduler coordinator.
    const llama_context_memory * get_compute_memory() const noexcept;
    bool serial_features_match(const llama_batch_ext & batch,const int32_t * layers,uint32_t count) const;
    // Resume bounded device grants and discard graph metadata from the previous binding.
    bool resume_kv_device(llama_memory_text_phase phase);


    uint32_t n_ctx()     const;
    uint32_t n_ctx_seq() const;
    uint32_t n_batch()   const;
    uint32_t n_ubatch()  const;
    uint32_t n_seq_max() const;

    uint32_t n_threads()       const;
    uint32_t n_threads_batch() const;

    llama_memory_t get_memory() const;
    llama_memory_kv_resources get_kv_resources() const noexcept { return kv_resources; }

    // return true if the memory was updated
    bool memory_update(bool optimize);

    enum llama_pooling_type pooling_type() const;

    float * get_logits();
    float * get_logits_ith(int32_t i);

    float * get_embeddings();
    float * get_embeddings_ith(int32_t i);
    float * get_embeddings_seq(llama_seq_id seq_id);

    float * get_embeddings_nextn();
    float * get_embeddings_nextn_ith(int32_t i);

    float * get_embeddings_layer_inp(uint32_t lid);

    llama_token * get_sampled_tokens() const;
    llama_token   get_sampled_token_ith(int32_t idx);

    float * get_sampled_logits_ith(int32_t idx);
    size_t  get_sampled_logits_count(int32_t idx);

    float * get_sampled_probs_ith(int32_t idx);
    size_t  get_sampled_probs_count(int32_t idx);

    const llama_token * get_sampled_candidates_ith(int32_t idx);
    size_t get_sampled_candidates_count(int32_t idx);

    bool get_causal_attn() const;

    void attach_threadpool(
            ggml_threadpool_t threadpool,
            ggml_threadpool_t threadpool_batch);

    void detach_threadpool();

    void set_n_threads(int32_t n_threads, int32_t n_threads_batch);

    void set_abort_callback(bool (*abort_callback)(void * data), void * abort_callback_data);

    void set_embeddings (bool value);
    LLAMA_API void set_embeddings_nextn(bool value, bool masked);
    LLAMA_API void set_embeddings_layer_inp(uint32_t lid, bool enable);
    void set_nextn_layer_offset(int32_t offset);
    void set_causal_attn(bool value);
    void set_kv_stream_decode(bool value) { cparams.kv_stream_decode = value; }
    void set_warmup(bool value);

    void set_adapters_lora(llama_adapter_lora ** adapters, size_t n_adapters, float * scales);

    bool adapters_lora_are_same(llama_adapter_lora ** adapters, size_t n_adapters, float * scales);

    bool set_adapter_cvec(
            const float * data,
                 size_t   len,
                int32_t   n_embd,
                int32_t   il_start,
                int32_t   il_end);

    // process a single ubatch with a specific graph type
    // if memory_context is provided, it will be applied first to the context's memory
    // ret contains the status of the graph computation
    // returns nullptr only if ret != GGML_STATUS_SUCCESS
    llm_graph_result * process_ubatch(
                    const llama_ubatch & ubatch,
                        llm_graph_type   gtype,
                llama_memory_context_i * mctx,
            llama_memory_text_phase   phase,
                           ggml_status & ret);

    int encode(const llama_batch_ext & batch_inp);
    int decode(const llama_batch_ext & batch_inp);

    // compat version
    int encode(const llama_batch & batch_inp);
    int decode(const llama_batch & batch_inp);
    // Decode visual MTP rows with distinct raw inputs and previous hidden states.
    int decode_mtp_embeddings(const llama_batch & batch, const float * hidden, size_t elements);
    int decode_mtp_embeddings(const llama_batch_ext & batch, const float * hidden, size_t elements);

    //
    // state save/load
    //

    size_t state_get_size();
    size_t state_get_data(      uint8_t * dst, size_t size);
    size_t state_set_data(const uint8_t * src, size_t size);

    size_t state_seq_get_size(llama_seq_id seq_id, llama_state_seq_flags flags);

    size_t state_seq_get_data(llama_seq_id seq_id,       uint8_t * dst, size_t size, llama_state_seq_flags flags);
    size_t state_seq_set_data(llama_seq_id seq_id, const uint8_t * src, size_t size, llama_state_seq_flags flags);

    bool state_load_file(
            const char * filepath,
           llama_token * tokens_out,
                size_t   n_token_capacity,
                size_t * n_token_count_out);

    bool state_save_file(
            const char * filepath,
     const llama_token * tokens,
                size_t   n_token_count);

    size_t state_seq_load_file(
          llama_seq_id   seq_id,
            const char * filepath,
           llama_token * tokens_out,
                size_t   n_token_capacity,
                size_t * n_token_count_out);

    size_t state_seq_save_file(
          llama_seq_id   seq_id,
            const char * filepath,
     const llama_token * tokens,
                size_t   n_token_count);

    //
    // perf
    //

    llama_perf_context_data perf_get_data() const;
    void perf_reset();

    llama_memory_breakdown memory_breakdown() const;

    //
    // training
    //

    void opt_init(struct llama_model * model, struct llama_opt_params lopt_params);

    // TODO: more flexible combinations of logical/physical batch size and context size
    void opt_epoch(
            ggml_opt_dataset_t      dataset,
            ggml_opt_result_t       result_train,
            ggml_opt_result_t       result_eval,
            int64_t                 idata_split,
            ggml_opt_epoch_callback callback_train,
            ggml_opt_epoch_callback callback_eval);

    void opt_epoch_iter(
            ggml_opt_dataset_t               dataset,
            ggml_opt_result_t                result,
            const std::vector<llama_token> & tokens,
            const std::vector<llama_token> & labels_sparse,
            llama_batch                    & batch,
            ggml_opt_epoch_callback          callback,
            bool                             train,
            int64_t                          idata_in_loop,
            int64_t                          ndata_in_loop,
            int64_t                          t_loop_start);

private:
    friend class llama_context_group;
    friend bool llama_mtp_rebind_compatible(const llama_context * old_target,const llama_context * old_draft,
        const llama_context * target,const llama_context * draft,llama_sampler * const * samplers,size_t count);
    friend bool llama_speculative_rebind_compatible(const llama_context * old_target,const llama_context * old_draft,
        const llama_context * target,const llama_context * draft,llama_sampler * const * samplers,size_t count);
    llama_context(const llama_model & model, llama_context_params params,
        uint32_t serial_prediction_rows, bool serial_image_inputs, llama_context_mode mode,
        const std::vector<llama_seq_id> & selected = {},const llama_context * prepared = nullptr);
    bool no_alloc() const;

    //
    // output
    //

    // Make sure enough space is available for outputs.
    // Returns max number of outputs for which space was reserved.
    uint32_t output_reserve(int32_t n_outputs);

    void output_reorder();
    void release_kv_workspaces(bool retiring);

    // map the output row index `i` to batch index
    int64_t output_resolve_row(int32_t i) const;

    // async-copy enabled layer-input tensors (per cparams.output_layer_inp)
    // from backend into host-side embd_layer_inp buffers
    bool extract_layer_inputs(const llm_graph_result * res, size_t token_offset, size_t n_tokens);

    //
    // graph
    //

public:
    uint32_t graph_max_nodes(uint32_t n_tokens) const;

    // can reuse the llm_graph_result instance of the context (for example to update a memory module)
    llm_graph_result * get_gf_res_reserve() const;

    // returns the result of ggml_backend_sched_graph_compute_async execution
    ggml_status graph_compute(ggml_cgraph * gf, bool batched);

    // reserve a graph with a dummy ubatch of the specified size
    ggml_cgraph * graph_reserve(
        uint32_t n_tokens, uint32_t n_seqs, uint32_t n_outputs, const llama_memory_context_i * mctx, bool split_only = false, size_t * sizes = nullptr, bool feature_input = false);

    bool set_sampler(llama_seq_id seq_id, llama_sampler * sampler);

private:
    bool attach_group_execution_shared(std::unique_ptr<llama_context_memory> & workspace,
        std::shared_ptr<llama_kv_stream_slot_projection> projection,std::shared_ptr<llama_memory_phase_owner> owner,
        llama_memory_work_phase phase,uint32_t profile,uint64_t selection_revision);
    bool attach_group_execution_impl(std::unique_ptr<llama_context_memory> & workspace,
        std::shared_ptr<llama_kv_stream_slot_projection> projection,llama_memory_phase_owner & owner,
        llama_memory_work_phase phase,uint32_t profile,uint64_t selection_revision,bool shared_roles,
        const std::function<std::shared_ptr<llama_memory_phase_owner>()> & acquire_owner);
    llama_context_memory_create_result quote_mtp_group(const llama_batch & batch,
        const std::vector<llama_memory_phase_cache_identity> & sources,
        llama_memory_phase_cache_identity bounded_identity,llama_memory_work_phase phase,
        uint64_t id,size_t capacity,llama_context_group_plan & output,llama_context & auxiliary,
        const std::vector<llama_memory_phase_cache_identity> & auxiliary_sources);
    llama_context_memory_create_result quote_dflash_group(const llama_batch & batch,
        const std::vector<llama_memory_phase_cache_identity> & sources,
        llama_memory_phase_cache_identity bounded_identity,llama_memory_work_phase phase,
        uint64_t id,size_t capacity,llama_context_group_plan & output,llama_context & draft);
    bool measure_dflash_workload(const llama_batch & batch,
        const std::vector<llama_memory_phase_cache_identity> & sources,
        llama_memory_phase_cache_identity destination,llama_memory_work_phase phase,
        uint64_t id,llama_context_group_workload_quote & output);
    llm_graph_result * get_gf_res_prev();
    ggml_cgraph * graph_build_reserve(uint32_t tokens, uint32_t sequences, uint32_t outputs,
        const llama_memory_context_i * memory, bool feature_input, const llama_ubatch * native_batch = nullptr);
    bool measure_workspace_impl(const llama_ubatch * native_batch, uint32_t tokens, uint32_t sequences,
        uint32_t outputs, bool managed_full_attention, std::vector<size_t> & sizes);

    llm_graph_params graph_params(
                        llm_graph_result * res,
                      const llama_ubatch & ubatch,
            const llama_memory_context_i * mctx,
                          llm_graph_type   gtype) const;

    llm_graph_cb graph_get_cb() const;

    // ggml_backend_sched copy callback, copies only the experts used by MUL_MAT_ID and updates the MoE cache
    static bool sched_copy_experts(ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst, ggml_cgraph * graph, void * user_data);

    // disable auto fused ops (Flash Attention, Gated Delta Net) whose op lands on a device
    // that differs from the layer it belongs to (usually due to missing backend support)
    void resolve_fused_ops(const llama_memory_context_i * mctx, uint32_t n_seqs);

    // Create and attach arena workspaces from phase-major scheduler measurements.
    bool prepare_compute_arenas(const std::vector<size_t> & measurements, size_t n_phases);
    bool publish_mtp_kv(const llama_ubatch & ubatch, const llm_graph_result & graph);
    // Snapshot committed target sources after their writes and before submitting any native or streamed reader.
    bool prepare_shared_kv_read();
    // Complete native readers before releasing physical pins. A failed drain retains the closed frame.
    bool finish_shared_kv_read() noexcept;

    // TODO: read/write lora adapters and cvec
    size_t state_write_data(llama_io_write_i & io);
    size_t state_read_data (llama_io_read_i  & io);

    size_t state_seq_write_data(llama_io_write_i & io, llama_seq_id seq_id, llama_state_seq_flags flags);
    size_t state_seq_read_data (llama_io_read_i  & io, llama_seq_id seq_id, llama_state_seq_flags flags);

    //
    // members
    //

    const llama_model & model;

    llama_cparams cparams;
    const float * mtp_visual_hidden = nullptr;

    llama_adapter_cvec_ptr  cvec;
    llama_adapter_loras_ptr loras;

    llama_cross cross; // TODO: tmp for handling cross-attention - need something better probably

    llama_moe_cache_ptr moe_cache;

    // decode output (2-dimensional array: [n_outputs][n_vocab])
    buffer_view<float> logits = {nullptr, 0};

    // embeddings output (2-dimensional array: [n_outputs][n_embd])
    // populated only when pooling_type == LLAMA_POOLING_TYPE_NONE
    buffer_view<float> embd = {nullptr, 0};

    // hidden state required by the nextn layers (2-dimensional array: [n_outputs][n_embd])
    // populated only when cparams.embeddings_nextn is enabled and the model graph
    // sets llm_graph_result::t_h_nextn
    buffer_view<float> embd_nextn = {nullptr, 0};

    // host buffers for output layer input embeddings, per layer
    // populated when cparams.output_layer_inp[il] is true
    std::vector<buffer_view<float>> embd_layer_inp;
    std::vector<int32_t> embd_batch_idxs; // extracted index -> original batch index

    struct sampling_info {
        // !samplers.empty() to check if any samplers are active
        std::map<llama_seq_id, llama_sampler *> samplers;

        buffer_view<float>       logits     = {nullptr, 0};
        buffer_view<llama_token> sampled    = {nullptr, 0};
        buffer_view<float>       probs      = {nullptr, 0};
        buffer_view<llama_token> candidates = {nullptr, 0};

        std::vector<uint32_t> logits_count;
        std::vector<uint32_t> probs_count;
        std::vector<uint32_t> candidates_count;

        // optimization
        std::vector<llama_token> token_ids_full_vocab;
    };

    sampling_info sampling;

    // sequence embeddings output (map of [n_embd] vectors)
    // populated only when pooling_type != LLAMA_POOLING_TYPE_NONE
    std::map<llama_seq_id, std::vector<float>> embd_seq;

    // reuse the batch_allocr to avoid unnecessary memory allocations
    std::unique_ptr<llama_batch_allocr> balloc;

    uint32_t n_input_tensors = 0; // number of tensors marked as input during the last graph reserve
    uint32_t n_outputs = 0; // number of actually-used outputs in the current ubatch or last logical batch

    std::vector<int32_t> output_ids; // map batch token positions to ids of the logits and embd buffers

    struct swap_info {
        uint32_t i0;
        uint32_t i1;
    };

    std::vector<swap_info> output_swaps;

    ggml_backend_t backend_cpu = nullptr;
    // Selected contexts share the non-executing metadata context's initialized queues and library handles.
    std::vector<std::shared_ptr<ggml_backend>> backends;
    std::unique_ptr<llama_context_memory_loan> serial_cache;
    std::unique_ptr<llama_context_memory_loan> publication_stage;
    std::unique_ptr<llama_context_memory_loan> recurrent_storage;
    // Memory consumers may drain backend work during teardown, including constructor-failure unwinding.
    llama_memory_ptr memory;
    llama_memory_kv_resources kv_resources;

    // The scheduler is declared after the arenas and backends so it is destroyed first.
    std::vector<llama_compute_arena_binding> compute_arenas;
    ggml_backend_sched_ptr sched;
    // Destroy coordinated ownership before the scheduler, including constructor-failure unwinding.
    std::unique_ptr<llama_context_memory> compute_memory;
    // A serial child can replan the parent's grants between target decode calls.
    uint64_t compute_memory_graph_revision = 0;
    llama_compute_workspace_plan serial_recurrent_workspace_plan;
    bool choose_serial_recurrent_placement(llama_memory_text_phase phase);
    llama_recurrent_placement_state serial_placement;
    llama_recurrent_placement_choice serial_placement_choice;
    llama_memory_text_phase serial_placement_phase = llama_memory_text_phase::unspecified;
    uint64_t serial_placement_generation = 0, serial_placement_workload = 0;
    uint64_t serial_placement_rollbacks = 0, serial_placement_prefix_rows = 0;
    struct serial_recurrent_quote {
        llama_recurrent_representation representation = llama_recurrent_representation::dense_device;
        llama_compute_workspace_plan workspace;
        size_t state_bytes = 0, publication_bytes = 0;
        bool supported = false;
    };
    std::array<std::unique_ptr<serial_recurrent_quote>,3> serial_recurrent_quotes;
    bool serial_recurrent_cost(const serial_recurrent_quote & quote,const llama_memory_recurrent & current,
        llama_memory_text_phase phase,llama_recurrent_placement_plan & cost,
        const llama_compute_workspace_plan * current_workspace = nullptr) const;
    // Validated source context outlives this MTP context; no cross-context ownership cycle.
    llama_context * mtp_target_ctx = nullptr;
    llama_context * serial_target_ctx = nullptr;
    bool kv_read_frame_active = false;
    bool serial_feature_producer = false;
    bool serial_feature_images = false;
    std::vector<int32_t> serial_feature_layers;
    struct serial_feature_row {
        llama_token token;
        llama_pos position;
        llama_seq_id sequence;
    };
    std::vector<serial_feature_row> serial_feature_rows;
    struct serial_feature_source {
        uint32_t slot;
        uint64_t request_epoch,cache_id,generation;
        size_t tokens;
    };
    std::vector<serial_feature_source> serial_feature_sources;
    struct serial_feature_image_row {
        bool has_embd;
        size_t offset;
        std::array<llama_pos,GGML_MROPE_SECTIONS> position;
    };
    std::vector<serial_feature_image_row> serial_feature_image_rows;
    std::vector<float> serial_feature_image_values;
    size_t serial_feature_image_width = 0;
    void clear_serial_features();

    llama_compute_reserve_state sched_reserve_state;

    // state of sched_copy_experts, reset before each graph compute
    struct copy_experts_info {
        const ggml_tensor *  ids = nullptr;
        std::vector<int32_t> ids_data;
        std::vector<bool>    used;

        void reset() {
            ids = nullptr;
            ids_data.clear();
            used.clear();
        }
    };

    copy_experts_info copy_experts;

    // training
    ggml_opt_context_t opt_ctx = nullptr;

    ggml_threadpool_t threadpool       = nullptr;
    ggml_threadpool_t threadpool_batch = nullptr;

    ggml_abort_callback abort_callback      = nullptr;
    void *              abort_callback_data = nullptr;

    std::vector<std::pair<ggml_backend_t, ggml_backend_set_n_threads_t>> set_n_threads_fns;

    // pointers and buffer types used for the compute buffer of each backend
    std::vector<ggml_backend_t>             backend_ptrs;
    std::vector<ggml_backend_buffer_type_t> backend_buft;
    std::vector<size_t>                     backend_buf_exp_size; // expected buffer sizes

    // Separate arenas give batches with and without outputs distinct CUDA graph cache keys.
    std::array<llm_graph_result_ptr, 2> gf_res_prev;
    llm_graph_result_ptr gf_res_reserve;

    llm_graph_result * gf_res_prev_active = nullptr;

    // host buffer for the model output (logits and embeddings)
    ggml_backend_buffer_ptr buf_output;

    // keep copies of the per-sequence memory on the device
    std::map<llama_seq_id, llama_memory_buffers> mem_storage;

    bool has_evaluated_once = false;

    // env: LLAMA_GRAPH_REUSE_DISABLE
    bool graph_reuse_disable = false;

    // perf
    mutable int64_t t_start_us  = 0;
    mutable int64_t t_load_us   = 0;
    mutable int64_t t_p_eval_us = 0;
    mutable int64_t t_eval_us   = 0;

    mutable int64_t t_compute_start_us = 0;
    mutable int64_t n_queued_tokens    = 0;

    mutable int32_t n_p_eval = 0; // number of tokens in eval calls for the prompt (with batch size > 1)
    mutable int32_t n_eval   = 0; // number of eval calls

    mutable int32_t n_reused = 0; // number of times the previous graph was reused
    bool measurement_only = false;
    bool group_initializing = false;
    const llama_context * group_target = nullptr;
    bool group_restore_failed = false;
    std::vector<llama_seq_id> group_selected;
    double placement_elapsed_ms = 0, placement_expected_ms = 0;
    uint64_t placement_steps = 0;
    struct group_execution_binding;
    std::unique_ptr<group_execution_binding> group_execution;
    std::weak_ptr<llama_kv_stream_slot_table> group_source_table;

};

// Own only the selected execution context, parked native roles and one retained device parent.
// Request queues, samplers and response cursors stay with the server.
class llama_context_group {
public:
    // Reserve canonical host addresses before accepting requests; commit/register rows on demand.
    LLAMA_API static std::unique_ptr<llama_context_group> create(const llama_model & model,llama_context_params params);
    LLAMA_API static std::unique_ptr<llama_context_group> create(const llama_model & model,llama_context_params params,
        std::shared_ptr<llama_kv_stream_slot_table> table);
    LLAMA_API ~llama_context_group();
    // The caller retains model weights. Declare the shared child before allocating the parent.
    LLAMA_API bool prepare_shared_mtp(const llama_model & model,llama_context_params params);
    LLAMA_API bool prepare_dflash(const llama_model & model,llama_context_params params,uint32_t prediction_rows);
    // Necessary native state-bank bound only; complete workload admission remains required.
    LLAMA_API bool selected_state_limit(uint32_t maximum,uint32_t & output) const;
    // Borrow the retained parent only while all selected states are parked.
    LLAMA_API ggml_backend_buffer_t prepare_vision_parent();
    LLAMA_API bool quote_vision(const std::vector<size_t> & bytes,llama_context_memory_create_result & result) const;
    LLAMA_API bool lend_vision(const std::vector<size_t> & bytes,std::vector<ggml_backend_memory_lease_t> & output);
    // Retained encoder leases reject retirement and keep text admission closed.
    LLAMA_API bool release_vision();
    LLAMA_API bool activate(const llama_kv_stream_selection & selection,const std::vector<llama_kv_stream_slot_handle> & handles,
        const llama_batch & representative,llama_memory_work_phase phase,uint32_t profile,uint64_t selection_revision,
        llama_context_memory_create_result * result = nullptr);
    // Save selected roles before retiring their GPU grants; failed retirement keeps the owner closed.
    LLAMA_API bool park();
    // A parked native checkpoint can enter any supported provider at the next activation.
    LLAMA_API bool set_recurrent_placement(llama_recurrent_representation representation);
    // Discard selected native state after failure; reset those request namespaces before reuse.
    LLAMA_API bool discard() noexcept;
    LLAMA_API llama_context * context() const noexcept;
    LLAMA_API llama_context * auxiliary_context() const noexcept;
    LLAMA_API llama_context * metadata_context() const noexcept;
    LLAMA_API llama_context * auxiliary_metadata_context() const noexcept;
    LLAMA_API std::shared_ptr<llama_kv_stream_slot_table> source_table() const noexcept;
    LLAMA_API const std::vector<llama_kv_stream_slot_handle> & source_handles() const noexcept;
    // Export only parked sources. Loading starts a new namespace at the destination's reserved addresses.
    LLAMA_API bool save_request(uint32_t slot,llama_context_group_checkpoint & output,bool copy_bytes=true) const;
    // Snapshot selected requests at a completed batch boundary without retiring their device grants.
    LLAMA_API bool snapshot_requests(const std::vector<uint32_t> & slots,
        std::vector<llama_context_group_checkpoint> & output,bool copy_bytes=false) const;
    // Versioned native-endian checkpoint. Caller supplies the actual remaining input bytes.
    LLAMA_API bool write_request(uint32_t slot,llama_io_write_i & output) const;
    LLAMA_API bool read_request(uint32_t slot,llama_io_read_i & input,size_t available);
    LLAMA_API bool write_checkpoint(const llama_context_group_checkpoint & saved,llama_io_write_i & output,bool copy_bytes) const;
    LLAMA_API bool read_checkpoint(uint32_t slot,llama_io_read_i & input,size_t available,llama_context_group_checkpoint & output,bool allow_prefix=false);
    LLAMA_API bool load_request(uint32_t slot,const llama_context_group_checkpoint & saved);
    LLAMA_API bool load_request_prefix(uint32_t slot,const llama_context_group_checkpoint & saved,size_t tokens);
    LLAMA_API bool reuse_request_prefix(uint32_t slot,size_t tokens);
    // A new request retires the old namespace, not its stable canonical address range.
    LLAMA_API bool reset_request(uint32_t slot);
    LLAMA_API bool advance_request(uint32_t slot);
    LLAMA_API size_t parked_payload_bytes() const noexcept;
private:
    llama_context_group();
    bool make_request_checkpoint(uint32_t slot,llama_context_group_checkpoint & output,bool copy_bytes,
        llama_context_group_sequence_state target,llama_context_group_sequence_state auxiliary,bool retain_bounded=false) const;
    bool canonicalize_bounded_state(uint32_t slot,llama_context_group_sequence_state & state) const;
    struct implementation;
    std::unique_ptr<implementation> impl;
};
