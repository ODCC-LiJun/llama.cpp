#pragma once

// KV cache offload client for llama-server
//
// Part of the KV cache offload experiment (see kv-offload-llamacpp-plan.md).
// Implements the compute-node side of the two-level cache:
//   - level 1: in-process slot prefix reuse (native llama-server)
//   - level 2: this module - chunked, chain-hashed KV prefix states stored on
//     a remote storage node (kvoffload/server.py or equivalent)
//
// Design notes:
//   - chunk keys are chained SHA256 over token ids (NOT text): key_i =
//     SHA256(fp || key_{i-1} || pack_u32le(tokens[i*C : (i+1)*C])), so keys
//     are position-dependent, deduplicated and tokenizer-portable.
//   - integrity: sha256 sent via X-KVOF-SHA256 header, verified by the node.
//   - every object carries a v2 descriptor in X-KVOF-Meta (group / kind /
//     block / pos range / dtype) so the node can report per-group stats and
//     reject a fetch that asks for the wrong object class.
//
// Two storage modes, chosen from the model's attention structure:
//
//   mode::chunked  - all layers use paged attention (dense Llama/Qwen2.5/Qwen3,
//                    SWA and compressed-sparse hybrids included). One object per
//                    C-token chunk, restored by range-copying cells.
//
//   mode::opaque   - at least one layer keeps a recurrent state (Mamba / GDN /
//                    KDA hybrids: qwen35, Qwen3-Next, Kimi-Linear/K3). That state
//                    is ONE cell whose position is the end of the sequence, so a
//                    per-chunk export would stamp an end-of-sequence state onto
//                    every chunk (restores "succeed" and then force a full
//                    re-prefill). Instead the whole prefix [0, n) is exported as
//                    one opaque object: convolutions + SSM state + attention KV
//                    travel together, so the restored state is position-exact by
//                    construction. Granularity degrades from C tokens to one
//                    turn's prompt, which is the price of correctness.

#include "llama.h"

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace kvo {

enum class mode {
    off,      // disabled
    chunked,  // paged attention only: one object per chunk
    opaque,   // recurrent layers present: one object per prefix
    tiered,   // v3: hybrid split into global attention chunks + short-lived window state
};

struct config {
    bool                 enabled      = false;
    mode                 m            = mode::off;
    std::string          url;           // base url, e.g. http://127.0.0.1:17801
    std::string          host;
    int                  port         = 0;
    int                  chunk_size   = 256;  // tokens per chunk (chunked mode; probe grid in opaque)
    int                  reserved_seq = -1;   // temp sequence for range export/import
    std::vector<uint8_t> fp;                  // model fingerprint (32 bytes)
    bool                 async_store  = true;  // background PUT of exported chunks
    bool                 prefetch     = true;  // overlap chunk fetch with chunk import
    int                  fetch_workers = 4;    // parallel fetch connections (1 = legacy serial pipeline)
    int                  fetch_batch = 8;      // max chunks per POST /v1/chunks/batch (1 = one GET per chunk;
                                               // effective only with prefetch on, fetch_workers > 1, xdtype off)
    int                  store_workers = 4;    // parallel upload connections / background upload threads (1 = single worker)
    bool                 compress     = true;  // ask the node to compress (off for opaque)

    // P6-B (cross-dtype pool): when on, the fingerprint stops depending on the KV
    // cache dtype and fetches ask the node to transcode to this context's dtype.
    // Default off - the on-disk keys of every existing store stay valid.
    bool                 xdtype       = false;
    std::string          cache_type_k;         // e.g. "f16", "q8_0"
    std::string          cache_type_v;
    uint32_t             n_rot_k      = 0;     // rotation block size in effect here
    uint32_t             n_rot_v      = 0;

    // v2 descriptor fields (sent with every PUT, reported per group by the node)
    std::string          group;                // object group: "attn" or "recr"
    std::string          arch;                 // model architecture name

    // v3 tiered mode (DeepSeek-V4.1 style state separation)
    int                  window_ttl   = 180;   // seconds; recurrent/SWA window state
    int                  replay_tokens = 256;  // bounded replay window on window miss
    // v3.1.4: snapshots at the last K chunk boundaries of a prompt (all RAM-only,
    // short TTL). Every snapshot key covers [0, boundary) only - the prompt tail
    // is never part of the key - so a same-prefix prompt with a different tail
    // still finds a usable snapshot at or below its attention hit position.
    int                  snapshots    = 4;
    bool                 window_ram_only = true; // keep window state off SSD
    bool                 has_recurrent = false;  // dense models have no window sub-cache

    // KVOF v3.1.3：部分内存实现直接拒绝 seq_cp(p0, p1) 的局部范围拷贝
    //（llama_memory_hybrid_idx、llama_kv_cache_dsv4）。这些架构上所有分块
    // 导出/导入路径都会 GGML_ABORT，因此客户端退化为“不卸载”（全量重算），
    // 而不是崩溃。
    bool                 partial_seq_cp_safe = true;
    // KVOF v3.2.0：--rs-snapshots > 0 的 blob 自带全部回滚平面（RSPL/DSPL trailer），
    // v3.1.5 的导出禁令（rs_idx_unsafe）已随合并解除，不再有该字段。

    // KVOF v3.1.4 direct opaque：partial_seq_cp_safe == false 的架构不再只能
    // 全量重算。整序列 blob 的 state_get/state_set（flags = 0）不经过任何
    // seq_cp：导出挂在生成首个 batch 的 pre_decode（此刻 slot 序列恰好覆盖
    // [0, n_prompt)，无生成 token），恢复直接写 slot 序列（state reader 的
    // replace 语义恰好匹配整序列 blob）。对 DSA/DSV4/hybrid-idx 全部安全。
    bool                 opaque_direct = false;

    // KVOF v3.1.5 SWA layout: 模型原始 n_swa（> 0 表示存在 SWA 子缓存，与
    // swa_full 无关）。SWA 模型的输出逐字一致性要求 restore 侧 alive 布局与
    // baseline 完全一致（alive 集合 + idx↔pos 映射），因此 SWA 模型的 attn
    // chunk 只允许在 prompt 边界导出（kvo_export_tiered_attn_chunks）。
    int                  n_swa_model  = 0;
    // 本进程的 SWA 缓存几何指纹串（与 fp_src 里的 swageom 相同）。
    // restore miss 时随 INF 日志输出，便于跨进程比对两侧几何。
    std::string          swa_geom;

    // KVOF v3.2.0 历史平面：上下文用 --rs-snapshots N 建时，recurrent/压缩态里
    // 有 (1+N) 份平面（plane d = 末尾往前 d 个 token 的状态）。N > 0 时导出把
    // 最后一个 ubatch 实际写过的有效平面写进 blob trailer
    // （见 src/llama-memory-recurrent.cpp [TAG_RS_STATE_PLANES] / seq_rs_planes），
    // 客户端再为长度 n-d（d = 1..valid_d）的前缀写一个 alias 对象（指向父 blob + 平面号）。恢复端
    // 命中最长前缀后可以顺带回滚 d 个 token，把"只能整段命中"放宽到"尾部 d 个
    // token 以内可复用"，有界重放从整段降到 d。
    int                  rs_snapshots = 0;
};

extern config g_cfg;

// SWA restore diagnosis: when KVOF_SWA_DEBUG != 0, print per-chunk SWA coverage
// at export, per-chunk restored ranges and the post-restore window state
inline bool swa_debug() {
    static const bool v = [] {
        const char * e = getenv("KVOF_SWA_DEBUG");
        return e && atoi(e) != 0;
    }();
    return v;
}

// compute fingerprint + validate url; url empty = disabled.
// cache_type_k/v names are part of the fingerprint: blobs contain raw KV tensor
// rows of that dtype, so a mismatched dtype must never restore.
//
// policy: "auto" | "chunked" | "opaque" | "off"
//   auto    - chunked for paged-attention models, opaque when recurrent layers exist
//   chunked - force chunked; refused (disabled) on a recurrent model, because such
//             a cache hits, restores and still recomputes everything
//   opaque  - force the whole-prefix path
//   off     - never cache
//
// swa_geom: SWA 缓存几何指纹串（n_parallel/n_ubatch/kv_unified/n_ctx）。
// SWA 模型的 restore 输出一致性依赖导出/恢复两侧 alive 布局一致，而 alive
// 布局由缓存容量决定；几何不一致的快照必须不可命中（否则恢复即漂移），
// 故当模型 n_swa > 0 时该串参与 fp_src。dense 模型传空串，fp 不变，
// 存量 store 保持有效。
bool init(const std::string & url, int chunk_size, int reserved_seq,
          const llama_model * model, const std::string & model_path,
          const std::string & cache_type_k, const std::string & cache_type_v,
          bool xdtype, uint32_t n_rot_k, uint32_t n_rot_v,
          bool has_recurrent, bool swa_full, bool kv_unified, int n_rs_seq,
          const std::string & policy, const std::string & swa_geom = "");

void shutdown();

// v2 descriptor attached to an object. block == 0 in opaque mode.
struct chunk_meta {
    int block    = 0;
    int pos0     = 0;
    int pos1     = 0;
    int n_tokens = 0;
};

// chained prefix keys for the complete chunks of `tokens` (chunked mode)
std::vector<std::string> prefix_keys(const std::vector<llama_token> & tokens,
                                     int chunk_size);

// opaque mode: one candidate per prefix length, so a growing conversation can
// resume at the longest prefix that was exported. The set is the chunk grid
// (C, 2C, ...) plus the exact end of the prompt: exports land on prompt ends,
// not necessarily on a chunk boundary.
struct probe {
    int         n_tokens = 0;
    std::string key;
};
std::vector<probe> probe_keys(const std::vector<llama_token> & tokens, int chunk_size);

// key for exactly tokens[0, tokens.size())
std::string whole_key(const std::vector<llama_token> & tokens);

// KVOF v3.2.0 历史平面 alias。导出一个长度 n 的 opaque blob 时，客户端另外为
// n-1 .. n-valid_d 这些前缀写"别名对象"（最多 N 个，对应 blob 里实际携带的
// 有效平面），每个对象只存 {父键, 平面号 d, 父长度}，指向同一个父 blob。
// 别名键由前缀链哈希加域分离标签派生，不会与整段对象键冲突；值为
// {父键, d, 父长度}，恢复时先取父 blob，再回滚 d 个 token。
struct alias_ref {
    std::string parent_key;
    int         plane  = 0; // d: 回滚 token 数，父状态的位置是 L + d
    int         n_parent = 0;
};

bool         is_alias_blob(const std::vector<uint8_t> & blob);
std::string  alias_key(const std::string & prefix_key);

// 为 tokens[0, n-d)（d = 1..max_d）写别名对象。n-d 必须 >= min_len。
// 每写一个别名只是一次小 PUT，父 blob 不重复上传。
int          store_aliases(const std::vector<probe> & probes, int n, int max_d,
                           int min_len, const std::string & parent_key);

// 在 probes（覆盖 tokens 的每一个前缀长度）的尾部 max_d 个长度里找最长的别名命中。
// 命中时 best_len = 前缀长度，ref 给出父 blob 与回滚量。
bool lookup_alias(const std::vector<probe> & probes, int max_d, int & best_len, alias_ref & ref);

bool parse_alias(const std::vector<uint8_t> & blob, alias_ref & ref);

// v3 tiered keyspaces: attention chunks (long TTL) and recurrent window (short TTL)
std::vector<std::string> tiered_attn_keys(const std::vector<llama_token> & tokens, int chunk_size);
std::vector<probe>       tiered_window_probes(const std::vector<llama_token> & tokens);
std::string              tiered_window_key(const std::vector<llama_token> & tokens);

// longest consecutive prefix of `keys` present on the storage node (chunked)
bool lookup_longest(const std::vector<std::string> & keys, int & longest);

// largest probe present, not necessarily at index 0 (opaque). best_tokens = 0 on miss.
// `hits` (optional) receives every matched probe index, so callers can pick a
// chunk-aligned window position instead of blindly taking the longest one.
bool lookup_any(const std::vector<probe> & probes, int & best_tokens,
                std::vector<int> * hits = nullptr);

bool fetch_chunk(const std::string & key, std::vector<uint8_t> & out);
bool store_chunk(const std::string & key, const std::vector<uint8_t> & blob,
                 const chunk_meta & meta = {});

// v3: store a window-state object with short TTL / RAM-only tier metadata.
bool store_window(const std::string & key, const std::vector<uint8_t> & blob,
                  const chunk_meta & meta = {}, int ttl_seconds = 0);

// enqueue a chunk for background upload (async_store = true) or store inline.
// blobs are moved in; drops (queue full) are self-healing: the next export
// pass re-detects missing chunks via lookup and re-stores them.
void store_chunk_async(const std::string & key, std::vector<uint8_t> && blob,
                       const chunk_meta & meta = {});

// One exported object to upload. The job owns the serialized blob (moved in
// from the export buffer; store_chunk reads it by const reference).
struct store_job {
    std::string          key;
    std::vector<uint8_t> blob;
    chunk_meta           meta;
};

// Upload jobs concurrently on up to store_workers threads (one PUT per job on
// the worker's own connection) and block until all finish. Returns the number
// of leading jobs (in order) that succeeded. A failure in the middle does not
// cancel jobs already queued behind it: they may land in the store as well,
// but the count stops at the first failure and the next export re-detects the
// gap via lookup. store_workers == 1 is the previous sequential loop.
int store_chunks_sync(std::vector<store_job> && jobs);

// v3 tiered state I/O. These wrap llama_state_seq_get/set_data_ext with the
// sub-cache selector flags, so a hybrid model's two caches can live in two
// different storage tiers with two different TTLs.
//   kind = "attn" -> LLAMA_STATE_SEQ_FLAGS_ATTN_ONLY
//   kind = "recr" -> LLAMA_STATE_SEQ_FLAGS_RECR_ONLY
//   kind = "swa"  -> LLAMA_STATE_SEQ_FLAGS_SWA_ONLY (iswa: swa sub-cache only,
//                    the base full-attention sub-cache is skipped)
// On a non-hybrid context "attn" means the whole KV cache (recurrent is absent).
bool state_get(llama_context * ctx, llama_seq_id seq, const char * kind,
               std::vector<uint8_t> & out);
bool state_set(llama_context * ctx, llama_seq_id seq, const char * kind,
               const std::vector<uint8_t> & blob);

// counters for the experiment report
struct counters {
    uint64_t store_enqueued = 0;  // chunks handed to the async queue
    uint64_t store_ok       = 0;  // PUTs acknowledged by the node
    uint64_t store_failed   = 0;
    uint64_t store_dropped  = 0;  // queue overflow
    uint64_t fetch_ok       = 0;
    uint64_t fetch_failed   = 0;
    uint64_t store_ms       = 0;  // time spent in PUT (worker thread)
};
counters get_counters();

// overlaps network fetch of chunks [from, to) with their sequential import.
// get(i) blocks until blob i is available; fails on fetch error or stop.
// not thread-safe for concurrent get() calls (single consumer, server loop).
class fetch_pipeline {
public:
    fetch_pipeline(const std::vector<std::string> & keys, int from, int to);
    ~fetch_pipeline();

    bool get(int idx, std::vector<uint8_t> & out);
    void stop();

private:
    struct impl;
    impl * p;
};

} // namespace kvo
