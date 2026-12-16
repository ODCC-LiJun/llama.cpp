// recurrent state cases

#include "test-case.h"

#include "test-log.h"
#include "test-util.h"

#include "common.h"

#include <cmath>
#include <cstring>
#include <string>
#include <vector>

// roll back multiple sequences, then replay them in a single batch whose per-seq token count exceeds n_ubatch: each
// seq's replay spans several ubatches while its rollback restore is still pending. Compared against a reference context
// that never advanced past the rollback point and decodes the identical replay batch. Only the first replayed token of
// each seq is compared.
struct case_multi_seq_split_replay : ctx_test {
    test_group group() const override { return TEST_GROUP_RS; }

    const char * name() const override { return "replay"; }

    const char * description() const override {
        return "replay rolled-back sequences in a batch wider than n_ubatch, against a reference context";
    }

    case_result run(model_run & mr) const override {
        const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(mr.model));

        constexpr uint32_t  n_seqs     = 2;
        constexpr uint32_t  n_ubatch   = 16;
        constexpr uint32_t  n_prompt   = 20;
        constexpr uint32_t  n_rollback = 3;
        constexpr uint32_t  n_replay   = 40; // > n_ubatch so each seq spans multiple ubatches
        constexpr llama_pos p0         = n_prompt - n_rollback;

        // both contexts have the same layout, only what they decode differs
        const auto make_ctx_multi = [&]() {
            ctx_opts opts;
            opts.n_ctx      = 512;
            opts.n_batch    = 256;
            opts.n_ubatch   = n_ubatch;
            opts.n_seq_max  = n_seqs;
            opts.n_rs_seq   = 8;
            opts.kv_unified = 0;
            return mr.ctx(opts);
        };

        llama_context_ptr ctx_roll = make_ctx_multi();
        llama_context_ptr ctx_ref  = make_ctx_multi();
        if (!ctx_roll || !ctx_ref) {
            return case_result::fail();
        }

        if (llama_n_rs_seq(ctx_roll.get()) < n_rollback) {
            return case_result::skip("n_rs_seq is too small");
        }

        const auto tok = [&](uint32_t seq, llama_pos pos) {
            return gen_token(n_vocab, (llama_seq_id) seq, pos);
        };

        bool ok = true;

        // keep the anchor at p0 - 1 when rolling back the tail
        for (uint32_t s = 0; s < n_seqs && ok; ++s) {
            ok = ok && decode_gen(ctx_roll.get(), n_vocab, (llama_seq_id) s, 0, (llama_pos) p0 - 1);
            ok = ok && decode_gen(ctx_ref.get(),  n_vocab, (llama_seq_id) s, 0, (llama_pos) p0 - 1);

            ok = ok && decode_gen(ctx_roll.get(), n_vocab, (llama_seq_id) s, (llama_pos) p0 - 1, (llama_pos) n_prompt);
            ok = ok && decode_gen(ctx_ref.get(),  n_vocab, (llama_seq_id) s, (llama_pos) p0 - 1, (llama_pos) p0);

            ok = ok && llama_memory_seq_rm(llama_get_memory(ctx_roll.get()), (llama_seq_id) s, p0, -1);

            // a second partial removal while one is pending must be refused
            ok = ok && !llama_memory_seq_rm(llama_get_memory(ctx_roll.get()), (llama_seq_id) s, p0 - 1, -1);
        }
        CTX_REQUIRE(ok, "the multi-seq prefill / rollback failed");

        // all seqs replay in a single batch
        const auto decode_replay = [&](llama_context * ctx) {
            common_batch batch(ctx);
            for (uint32_t s = 0; s < n_seqs; ++s) {
                for (uint32_t i = 0; i < n_replay; ++i) {
                    const llama_pos pos = p0 + (llama_pos) i;
                    batch.add(tok(s, pos), pos, (llama_seq_id) s, true);
                }
            }
            return llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0;
        };

        ok = decode_replay(ctx_roll.get()) && decode_replay(ctx_ref.get());
        CTX_REQUIRE(ok, "the multi-seq replay decode failed");

        // the first replayed token of each seq reads the state right after the rollback, so its
        //   logits should match; the later tokens are not compared because small state
        //   differences at the start grow with each replayed token
        // random dummy models can still drift up to ~1.7e-5, so the bound is 1e-4
        constexpr float nmse_eps = 1e-4f;

        logits_diff diff;
        for (uint32_t s = 0; s < n_seqs; ++s) {
            const uint32_t i = s*n_replay; // first replayed token of this seq

            const float * l_roll = llama_get_logits_ith(ctx_roll.get(), i);
            const float * l_ref  = llama_get_logits_ith(ctx_ref.get(),  i);
            if (l_roll == nullptr || l_ref == nullptr) {
                TLOG_ERR("%s: missing multi-seq logits at index %u\n", __func__, i);
                return case_result::fail();
            }

            diff.add(l_roll, l_ref, n_vocab);
        }

        CTX_REQUIRE(diff.nmse() <= nmse_eps,
                "multi-seq split replay logits mismatch (max diff " + std::to_string(diff.diff_max) +
                ", nmse " + std::to_string(diff.nmse()) + ", first difference at index " + std::to_string(diff.i_first) + ")");

        TLOG_INF("%s: multi-seq split replay matched (max diff %g, nmse %g)\n", __func__, (double) diff.diff_max, diff.nmse());

        // the replay above can leave the 2 contexts in slightly different states, and the tail
        //   below assumes they start from the same state - so copy the roll state into ref
        for (uint32_t s = 0; s < n_seqs && ok; ++s) {
            std::vector<uint8_t> state;

            ok = ok && get_seq_state(ctx_roll.get(), (llama_seq_id) s, 0, state);
            ok = ok && set_seq_state(ctx_ref.get(),  (llama_seq_id) s, 0, state);

            // do a second round of state save/load to negate any SWA-positioning effects
            if (ok) {
                std::vector<uint8_t> restored;
                ok = ok && get_seq_state(ctx_ref.get(), (llama_seq_id) s, 0, restored);

                // what was loaded into ref must come back out bit-identical
                CTX_REQUIRE(ok && state == restored,
                        "the seq " + std::to_string(s) + " state did not round-trip bit-exact (sizes " +
                        std::to_string(state.size()) + "/" + std::to_string(restored.size()) + ")");

                ok = ok && set_seq_state(ctx_roll.get(), (llama_seq_id) s, 0, restored);
            }
        }
        CTX_REQUIRE(ok, "the multi-seq state copy failed");

        // seq-1-only decodes must be independent of seq 0's content: diverge seq 0
        //   in ctx_ref only, then compare identical seq-1-only continuations
        constexpr uint32_t n_tail = 4;

        {
            common_batch batch_tail(ctx_ref.get());
            for (uint32_t i = 0; i < n_tail; ++i) {
                const llama_pos pos = p0 + (llama_pos) (n_replay + i);
                batch_tail.add(tok(0, pos + 7), pos, 0, false);
            }
            ok = llama_process(ctx_ref.get(), LLAMA_PROCESS_TYPE_DECODE, batch_tail.get()) == 0;
        }

        logits_diff diff_tail;
        for (uint32_t i = 0; i < n_tail && ok; ++i) {
            const llama_pos pos = p0 + (llama_pos) (n_replay + i);
            ok = decode_one(ctx_roll.get(), tok(1, pos), pos, 1) &&
                 decode_one(ctx_ref.get(),  tok(1, pos), pos, 1);
            if (!ok) {
                break;
            }

            const float * l_roll = llama_get_logits_ith(ctx_roll.get(), 0);
            const float * l_ref  = llama_get_logits_ith(ctx_ref.get(),  0);
            if (l_roll == nullptr || l_ref == nullptr) {
                TLOG_ERR("%s: missing tail logits at step %u\n", __func__, i);
                return case_result::fail();
            }

            diff_tail.add(l_roll, l_ref, n_vocab);
        }

        CTX_REQUIRE(ok && diff_tail.nmse() <= 0.0f,
                "a seq-1-only decode leaked the state of seq 0 (nmse " + std::to_string(diff_tail.nmse()) + ")");

        TLOG_INF("%s: seq-1-only decode is independent of seq 0 (max diff %g, nmse %g)\n",
                __func__, (double) diff_tail.diff_max, diff_tail.nmse());

        return case_result::pass();
    }
};

// save a rolled-back single-seq state, restore it into a fresh and into a dirty context, and
// verify exact logit matches on replay
struct case_rollback : ctx_test {
    test_group group() const override { return TEST_GROUP_RS; }

    const char * name() const override { return "rollback"; }

    const char * description() const override {
        return "a rolled-back recurrent state restores into fresh and dirty contexts with identical replay";
    }

    case_result run(model_run & mr) const override {
        const llama_vocab * vocab   = llama_model_get_vocab(mr.model);
        const int           n_vocab = llama_vocab_n_tokens(vocab);

        const auto make_rs_ctx = [&]() {
            ctx_opts opts;
            opts.n_seq_max = 1;
            opts.n_rs_seq  = 8;
            return mr.ctx(opts);
        };

        llama_context_ptr ctx_src = make_rs_ctx();
        llama_context_ptr ctx_dst = make_rs_ctx();
        if (!ctx_src || !ctx_dst) {
            return case_result::fail();
        }

        const uint32_t n_rs_seq = llama_n_rs_seq(ctx_src.get());
        if (n_rs_seq == 0) {
            return case_result::skip("n_rs_seq is disabled");
        }

        constexpr uint32_t n_rollback = 3;
        if (n_rs_seq < n_rollback) {
            return case_result::skip("n_rs_seq is too small");
        }

        llama_tokens tokens;
        if (!mr.has_vocab()) {
            tokens = { 1, 2, 3, 4, 5, 6, 7, 8, 9 };
        } else {
            tokens = common_tokenize(ctx_src.get(), "The quick brown fox jumps over the lazy dog", true);
        }
        if (tokens.empty()) {
            TLOG_ERR("%s: not enough prompt tokens\n", __func__);
            return case_result::fail();
        }
        tokens.resize(n_rs_seq + 1, tokens.back());

        const llama_pos rollback_pos = (llama_pos) tokens.size() - n_rollback;

        // Decode the full prompt on the source, then roll back three positions.
        // Replaying them crosses DSV4's ratio-4 compressor boundary.
        // Rollback leaves the recurrent memory in a snapshot state (rs_idx != 0).
        if (!decode_tokens(ctx_src.get(), tokens)) {
            TLOG_ERR("%s: failed to decode the prompt\n", __func__);
            return case_result::fail();
        }
        if (!llama_memory_seq_rm(llama_get_memory(ctx_src.get()), 0, rollback_pos, -1)) {
            TLOG_ERR("%s: rollback failed\n", __func__);
            return case_result::fail();
        }

        // Save the rolled-back state and restore it into a fresh context.
        common_prompt_checkpoint ckpt;
        ckpt.update_tgt(ctx_src.get(), 0, 0);
        ckpt.load_tgt(ctx_dst.get(), 0, 0);

        // exact match - the same context configuration replaying the same tokens
        constexpr float nmse_eps = 0.0;

        std::vector<std::vector<float>> logits_src_replay(n_rollback);
        for (uint32_t i = 0; i < n_rollback; ++i) {
            const llama_pos pos = rollback_pos + i;
            if (!decode_one(ctx_src.get(), tokens[pos], pos) ||
                !decode_one(ctx_dst.get(), tokens[pos], pos)) {
                TLOG_ERR("%s: replay failed at position %d\n", __func__, pos);
                return case_result::fail();
            }

            const float * logits_src = llama_get_logits_ith(ctx_src.get(), 0);
            const float * logits_dst = llama_get_logits_ith(ctx_dst.get(), 0);
            if (logits_src == nullptr || logits_dst == nullptr) {
                TLOG_ERR("%s: missing replay logits at position %d\n", __func__, pos);
                return case_result::fail();
            }

            logits_src_replay[i].assign(logits_src, logits_src + n_vocab);

            const logits_diff diff = compare_logits(logits_src, logits_dst, n_vocab);
            CTX_REQUIRE(diff.nmse() <= nmse_eps,
                    "replay logits mismatch at position " + std::to_string(pos) + ", nmse " + std::to_string(diff.nmse()));
        }

        // TODO: this test is invalid because RS rollback is only correct once after a ubatch with more than n_rs_seq tokens
        //       this is not the case here. add asserts and guardrails to prevent such attempts
        //if (!llama_memory_seq_rm(llama_get_memory(ctx_src.get()), 0, rollback_pos, -1) ||
        //    !llama_memory_seq_rm(llama_get_memory(ctx_dst.get()), 0, rollback_pos, -1)) {
        //    TLOG_ERR("%s: partial rollback failed\n", __func__);
        //    return case_result::fail();
        //}

        //constexpr llama_state_seq_flags partial_flags = LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY;
        //common_prompt_checkpoint ckpt_partial;
        //ckpt_partial.update_tgt(ctx_src.get(), 0, partial_flags);
        //ckpt_partial.load_tgt(ctx_dst.get(), 0, partial_flags);

        // Repeat the load into a context that already has its own rollback state:
        // groups 1..n_rs_seq hold a different prompt's history, and rs_idx[0] is
        // non-zero at load time. The restore must wipe that state and still match.
        llama_context_ptr ctx_dirty = make_rs_ctx();
        if (!ctx_dirty) {
            return case_result::fail();
        }

        llama_tokens noise = tokens;
        for (auto & tok : noise) {
            tok = (tok + 1) % n_vocab;
            if (tok < 0) {
                tok = 0;
            }
        }
        if (!decode_tokens(ctx_dirty.get(), noise)) {
            TLOG_ERR("%s: failed to decode the dirty prompt\n", __func__);
            return case_result::fail();
        }
        if (!llama_memory_seq_rm(llama_get_memory(ctx_dirty.get()), 0, rollback_pos, -1)) {
            TLOG_ERR("%s: dirty rollback failed\n", __func__);
            return case_result::fail();
        }

        ckpt.load_tgt(ctx_dirty.get(), 0, 0);

        for (uint32_t i = 0; i < n_rollback; ++i) {
            const llama_pos pos = rollback_pos + i;
            if (!decode_one(ctx_dirty.get(), tokens[pos], pos)) {
                TLOG_ERR("%s: dirty replay failed at position %d\n", __func__, pos);
                return case_result::fail();
            }

            const float * logits_dirty = llama_get_logits_ith(ctx_dirty.get(), 0);
            if (logits_dirty == nullptr) {
                TLOG_ERR("%s: missing dirty logits at position %d\n", __func__, pos);
                return case_result::fail();
            }

            const logits_diff diff = compare_logits(logits_src_replay[i].data(), logits_dirty, n_vocab);
            CTX_REQUIRE(diff.nmse() <= nmse_eps,
                    "dirty-ctx logits mismatch at position " + std::to_string(pos) + ", nmse " + std::to_string(diff.nmse()));
        }

        TLOG_INF("%s: recurrent rollback checkpoint restored successfully\n", __func__);

        return case_result::pass();
    }
};

// decode a prompt into seq 0, share its cells with a second sequence, then keep decoding both
struct case_shared_seq_reserve : ctx_test {
    test_group group() const override { return TEST_GROUP_RS; }

    const char * name() const override { return "shared"; }

    const char * description() const override {
        return "sequences sharing cells keep decoding correctly after a seq_cp";
    }

    std::string skip_reason(model_run & mr) const override {
        if (arch_reserves_single_seq(mr.model)) {
            return "the shared-seq batch is a multi-seq graph";
        }

        return ctx_test::skip_reason(mr);
    }

    case_result run(model_run & mr) const override {
        const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(mr.model));

        constexpr uint32_t n_seqs     = 2;
        constexpr uint32_t n_prompt   = 128;
        constexpr uint32_t n_continue = 32;

        ctx_opts opts;
        opts.n_ctx      = 256;
        opts.n_batch    = 256;
        opts.n_ubatch   = 64;
        opts.n_seq_max  = n_seqs;
        opts.kv_unified = 1; // only a unified cache shares cells on seq_cp

        auto ctx = mr.ctx(opts);
        if (!ctx) {
            return case_result::fail();
        }

        if (!decode_gen(ctx.get(), n_vocab, 0, 0, (llama_pos) n_prompt)) {
            TLOG_ERR("%s: prompt decode failed\n", __func__);
            return case_result::fail();
        }

        // this is what llama-batched-bench does for -pps
        llama_memory_seq_cp(llama_get_memory(ctx.get()), 0, 1, -1, -1);

        for (uint32_t i = 0; i < n_continue; ++i) {
            const llama_pos pos = (llama_pos) (n_prompt + i);

            common_batch batch(ctx.get());
            for (uint32_t s = 0; s < n_seqs; ++s) {
                batch.add(gen_token(n_vocab, (llama_seq_id) s, pos), pos, (llama_seq_id) s, true);
            }
            CTX_REQUIRE(llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0,
                    "shared-seq decode failed at step " + std::to_string(i));

            for (uint32_t s = 0; s < n_seqs; ++s) {
                const float * logits = llama_get_logits_ith(ctx.get(), (int) s);
                if (logits == nullptr) {
                    TLOG_ERR("%s: missing shared-seq logits at index %u\n", __func__, s);
                    return case_result::fail();
                }

                bool finite = true;
                for (int t_ = 0; t_ < n_vocab; ++t_) {
                    finite = finite && std::isfinite(logits[t_]);
                }

                CTX_REQUIRE(finite, "non-finite shared-seq logit at step " + std::to_string(i) + ", seq " + std::to_string(s));
            }
        }

        TLOG_INF("%s: shared-seq decode succeeded (%u tokens after seq_cp)\n", __func__, n_continue*n_seqs);

        return case_result::pass();
    }
};

// [TAG_RS_STATE_PLANES] the blob carries the rollback snapshot planes, so a restored
// context can rewind within n_rs_seq tokens of the saved position. Without the plane
// trailer the destination keeps whatever its buffers held (zeros for a fresh context)
// and the replay below diverges immediately.
struct case_rollback_after_restore : ctx_test {
    test_group group() const override { return TEST_GROUP_RS; }

    const char * name() const override { return "rollback-after-restore"; }

    const char * description() const override {
        return "a restored state can be rolled back, and the replay matches a context that stopped there";
    }

    case_result run(model_run & mr) const override {
        const llama_vocab * vocab   = llama_model_get_vocab(mr.model);
        const int           n_vocab = llama_vocab_n_tokens(vocab);

        constexpr uint32_t n_rollback = 3;

        const auto make_rs_ctx = [&]() {
            ctx_opts opts;
            opts.n_seq_max = 1;
            opts.n_rs_seq  = 8;
            return mr.ctx(opts);
        };

        llama_context_ptr ctx_src = make_rs_ctx();
        llama_context_ptr ctx_dst = make_rs_ctx();
        llama_context_ptr ctx_ref = make_rs_ctx();
        if (!ctx_src || !ctx_dst || !ctx_ref) {
            return case_result::fail();
        }

        const uint32_t n_rs_seq = llama_n_rs_seq(ctx_src.get());
        if (n_rs_seq == 0) {
            return case_result::skip("n_rs_seq is disabled");
        }
        if (n_rs_seq < n_rollback) {
            return case_result::skip("n_rs_seq is too small");
        }

        llama_tokens tokens;
        if (!mr.has_vocab()) {
            tokens = { 1, 2, 3, 4, 5, 6, 7, 8, 9 };
        } else {
            tokens = common_tokenize(ctx_src.get(), "The quick brown fox jumps over the lazy dog", true);
        }
        if (tokens.empty()) {
            TLOG_ERR("%s: not enough prompt tokens\n", __func__);
            return case_result::fail();
        }
        tokens.resize(n_rs_seq + 1, tokens.back());

        // the whole prompt goes through one ubatch, so every snapshot plane holds a
        // state that the graph computed in this very decode
        const llama_pos rollback_pos = (llama_pos) tokens.size() - n_rollback;

        std::vector<uint8_t> state;
        if (!decode_tokens(ctx_src.get(), tokens) ||
            !get_seq_state(ctx_src.get(), 0, 0, state)) {
            TLOG_ERR("%s: failed to decode or save the prompt\n", __func__);
            return case_result::fail();
        }

        if (!set_seq_state(ctx_dst.get(), 0, 0, state)) {
            TLOG_ERR("%s: failed to restore the state\n", __func__);
            return case_result::fail();
        }

        // the restored context must still own the snapshots that were exported with it
        if (!llama_memory_seq_rm(llama_get_memory(ctx_dst.get()), 0, rollback_pos, -1)) {
            TLOG_ERR("%s: rollback after restore was refused\n", __func__);
            return case_result::fail();
        }

        // reference: never went past the rollback point
        if (!decode_tokens(ctx_ref.get(), llama_tokens(tokens.begin(), tokens.begin() + rollback_pos))) {
            TLOG_ERR("%s: failed to decode the reference prefix\n", __func__);
            return case_result::fail();
        }

        // the restored plane and the reference state come from the same arithmetic, so
        // the first replayed token must match exactly
        constexpr float nmse_eps = 0.0f;

        for (uint32_t i = 0; i < n_rollback; ++i) {
            const llama_pos pos = rollback_pos + i;
            if (!decode_one(ctx_dst.get(), tokens[pos], pos) ||
                !decode_one(ctx_ref.get(), tokens[pos], pos)) {
                TLOG_ERR("%s: replay failed at position %d\n", __func__, pos);
                return case_result::fail();
            }

            const float * logits_dst = llama_get_logits_ith(ctx_dst.get(), 0);
            const float * logits_ref = llama_get_logits_ith(ctx_ref.get(), 0);
            if (logits_dst == nullptr || logits_ref == nullptr) {
                TLOG_ERR("%s: missing replay logits at position %d\n", __func__, pos);
                return case_result::fail();
            }

            const logits_diff diff = compare_logits(logits_dst, logits_ref, n_vocab);
            CTX_REQUIRE(diff.nmse() <= nmse_eps,
                    "replay after restore mismatch at position " + std::to_string(pos) +
                    ", max diff " + std::to_string(diff.diff_max) + ", nmse " + std::to_string(diff.nmse()));
        }

        TLOG_INF("%s: restored context rolled back %u tokens and replayed them exactly\n",
                __func__, n_rollback);

        return case_result::pass();
    }
};

// [TAG_RS_STATE_PLANES] the rollback planes only hold states the last ubatch computed.
// A ubatch of m tokens writes snapshot slots 0..m-1 when m <= K = n_rs_seq + 1, and
// only slot 0 when m > K (chunked / MMA backends may skip the deeper slots). Deeper
// planes keep states of a different position, so a rollback deeper than the last
// ubatch wrote must be refused instead of silently reading stale data, and a blob
// exported after a short ubatch carries only the still-valid planes and restores
// exactly those.
struct case_rollback_depth_guard : ctx_test {
    test_group group() const override { return TEST_GROUP_RS; }

    const char * name() const override { return "rollback-depth"; }

    const char * description() const override {
        return "rollback beyond the last ubatch's snapshot depth is refused; exported planes match";
    }

    case_result run(model_run & mr) const override {
        const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(mr.model));

        const auto make_rs_ctx = [&]() {
            ctx_opts opts;
            opts.n_seq_max = 1;
            opts.n_rs_seq  = 8;
            return mr.ctx(opts);
        };

        llama_context_ptr ctx     = make_rs_ctx();
        llama_context_ptr ctx_dst = make_rs_ctx();
        if (!ctx || !ctx_dst) {
            return case_result::fail();
        }

        const uint32_t n_rs_seq = llama_n_rs_seq(ctx.get());
        if (n_rs_seq == 0) {
            return case_result::skip("n_rs_seq is disabled");
        }
        const uint32_t K = n_rs_seq + 1;

        // The snapshot contract differs by memory family:
        //  - recurrent (Mamba/GDN): an m-token ubatch writes slots 0..m-1, so the
        //    deepest valid rollback is m-1 tokens (slot m = state before the ubatch
        //    is not kept);
        //  - DSV4 compressed state: the ring keeps the pre-ubatch rows until the
        //    persist copy, so plane m is the ubatch-boundary state and valid - the
        //    deepest valid rollback is min(n_rs_seq, m).
        char arch[64] = {};
        llama_model_meta_val_str(mr.model, "general.architecture", arch, sizeof(arch));
        const bool is_dsv4 = strcmp(arch, "deepseek4") == 0 || strcmp(arch, "deepseek41") == 0;
        const auto valid_after = [&](uint32_t m) -> uint32_t {
            return std::min<uint32_t>(n_rs_seq, is_dsv4 ? m : (m > 0 ? m - 1 : 0));
        };

        llama_memory_t mem     = llama_get_memory(ctx.get());
        llama_memory_t mem_dst = llama_get_memory(ctx_dst.get());

        // The conservative contract of ggml_gated_delta_net applies to the recurrent
        // cache: an ubatch of m > K tokens only guarantees slot 0, so no partial
        // rollback is valid until a later ubatch with m <= K writes its planes again.
        // (DSV4's compressed ring keeps its boundary plane m instead and is checked
        // separately below.)
        if (!is_dsv4) {
            llama_context_ptr ctx_over = make_rs_ctx();
            if (!ctx_over) {
                return case_result::fail();
            }
            if (!decode_gen(ctx_over.get(), n_vocab, 0, 0, (llama_pos) (K + 1))) {
                TLOG_ERR("%s: failed to decode the K+1-token ubatch\n", __func__);
                return case_result::fail();
            }
            llama_memory_t mem_over = llama_get_memory(ctx_over.get());
            CTX_REQUIRE(llama_memory_seq_pos_max(mem_over, 0) == (llama_pos) K,
                        "m > K ubatch did not advance to position K");
            CTX_REQUIRE(!llama_memory_seq_rm(mem_over, 0, (llama_pos) K, -1),
                    "a partial rollback was accepted after an m > K ubatch (reads an unwritten plane)");
            CTX_REQUIRE(llama_memory_seq_pos_max(mem_over, 0) == (llama_pos) K,
                    "a refused rollback after m > K moved the sequence position");
        }

        // one ubatch of K tokens fills every snapshot plane
        if (!decode_gen(ctx.get(), n_vocab, 0, 0, (llama_pos) K)) {
            TLOG_ERR("%s: failed to decode the K-token batch\n", __func__);
            return case_result::fail();
        }
        // a 1-token ubatch leaves valid depth valid_after(1): one token past it is stale
        if (!decode_gen(ctx.get(), n_vocab, 0, (llama_pos) K, (llama_pos) K + 1)) {
            TLOG_ERR("%s: failed to decode the 1-token batch\n", __func__);
            return case_result::fail();
        }
        {
            const llama_pos pos_max = (llama_pos) K;
            const uint32_t  bad_d   = valid_after(1) + 1;
            const llama_pos bad_p0  = pos_max + 1 - (llama_pos) bad_d;
            CTX_REQUIRE(!llama_memory_seq_rm(mem, 0, bad_p0, -1),
                    "rollback past the last ubatch's snapshot depth was accepted (reads a stale plane)");
            CTX_REQUIRE(llama_memory_seq_pos_max(mem, 0) == pos_max,
                    "a refused rollback moved the sequence position");
        }

        // a 3-token ubatch raises the valid depth to valid_after(3)
        if (!decode_gen(ctx.get(), n_vocab, 0, (llama_pos) K + 1, (llama_pos) K + 4)) {
            TLOG_ERR("%s: failed to decode the 3-token batch\n", __func__);
            return case_result::fail();
        }
        const llama_pos pos_max3 = (llama_pos) K + 3;
        const uint32_t  bad_d3   = valid_after(3) + 1;
        const llama_pos bad_p03  = pos_max3 + 1 - (llama_pos) bad_d3;
        CTX_REQUIRE(!llama_memory_seq_rm(mem, 0, bad_p03, -1),
                "rollback beyond the last ubatch's snapshot depth was accepted");
        CTX_REQUIRE(llama_memory_seq_pos_max(mem, 0) == pos_max3,
                "a refused rollback moved the sequence position");

        // the blob exported here carries only the still-valid spare planes
        std::vector<uint8_t> state;
        if (!get_seq_state(ctx.get(), 0, 0, state) ||
            !set_seq_state(ctx_dst.get(), 0, 0, state)) {
            TLOG_ERR("%s: failed to export / restore the state\n", __func__);
            return case_result::fail();
        }
        // the restored context refuses the same stale depth ...
        CTX_REQUIRE(!llama_memory_seq_rm(mem_dst, 0, bad_p03, -1),
                "the restored context accepted a rollback beyond its exported planes");
        CTX_REQUIRE(llama_memory_seq_pos_max(mem_dst, 0) == pos_max3,
                "a refused rollback moved the restored sequence position");

        // The deepest valid depth differs by memory family: a restored dsv4 state
        // exported after a 3-token ubatch still rolls back 3 tokens (m == 3 <= K),
        // while the recurrent export only carries m-1 = 2 planes.
        {
            llama_context_ptr ctx_depth = make_rs_ctx();
            if (!ctx_depth) {
                return case_result::fail();
            }
            if (!set_seq_state(ctx_depth.get(), 0, 0, state)) {
                TLOG_ERR("%s: failed to restore the state for the depth probe\n", __func__);
                return case_result::fail();
            }
            const bool deep_ok = llama_memory_seq_rm(llama_get_memory(ctx_depth.get()), 0,
                                                     pos_max3 + 1 - 3, -1);
            CTX_REQUIRE(deep_ok == is_dsv4,
                    std::string("3-token rollback depth after a 3-token ubatch was ") +
                    (deep_ok ? "accepted" : "refused") + " for " + arch);
        }

        // ... and both roll back 2 tokens (a depth with a valid plane in both layouts)
        CTX_REQUIRE(llama_memory_seq_rm(mem,     0, (llama_pos) K + 2, -1) &&
                    llama_memory_seq_rm(mem_dst, 0, (llama_pos) K + 2, -1),
                "rollback within the snapshot depth was refused");
        CTX_REQUIRE(llama_memory_seq_pos_max(mem,     0) == (llama_pos) K + 1 &&
                    llama_memory_seq_pos_max(mem_dst, 0) == (llama_pos) K + 1,
                "the rollback did not land on the requested position");

        // replaying the two tokens from the in-memory and from the restored plane is bit-identical
        for (llama_pos pos = (llama_pos) K + 2; pos < (llama_pos) K + 4; ++pos) {
            const llama_token tok = gen_token(n_vocab, 0, pos);
            if (!decode_one(ctx.get(),     tok, pos) ||
                !decode_one(ctx_dst.get(), tok, pos)) {
                TLOG_ERR("%s: replay failed at position %d\n", __func__, (int) pos);
                return case_result::fail();
            }
            const float * l_src = llama_get_logits_ith(ctx.get(), 0);
            const float * l_dst = llama_get_logits_ith(ctx_dst.get(), 0);
            if (l_src == nullptr || l_dst == nullptr) {
                TLOG_ERR("%s: missing replay logits at position %d\n", __func__, (int) pos);
                return case_result::fail();
            }
            const logits_diff diff = compare_logits(l_src, l_dst, n_vocab);
            CTX_REQUIRE(diff.nmse() <= 0.0,
                    "replay logits mismatch at position " + std::to_string(pos));
        }

        TLOG_INF("%s: rollback guard held and restored planes replayed exactly\n", __func__);
        return case_result::pass();
    }
};

std::vector<ctx_test_ptr> make_rs_cases() {
    std::vector<ctx_test_ptr> cases;

    cases.push_back(std::make_unique<case_rollback>());
    cases.push_back(std::make_unique<case_rollback_after_restore>());
    cases.push_back(std::make_unique<case_rollback_depth_guard>());
    cases.push_back(std::make_unique<case_multi_seq_split_replay>());
    cases.push_back(std::make_unique<case_shared_seq_reserve>());

    return cases;
}
