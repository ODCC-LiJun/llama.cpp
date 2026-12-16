#include "kvoffload.h"

#include <nlohmann/json.hpp>

#include <cpp-httplib/httplib.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <deque>
#include <filesystem>
#include <map>
#include <memory>
#include <mutex>
#include <thread>

// ------------------------------------------------------------------ sha256

namespace {

struct sha256_ctx {
    uint32_t state[8];
    uint64_t bitlen;
    uint8_t  data[64];
    uint32_t datalen;
};

constexpr uint32_t K256[64] = {
    0x428a2f98,0x71374491,0xb5c0fbcf,0xe9b5dba5,0x3956c25b,0x59f111f1,0x923f82a4,0xab1c5ed5,
    0xd807aa98,0x12835b01,0x243185be,0x550c7dc3,0x72be5d74,0x80deb1fe,0x9bdc06a7,0xc19bf174,
    0xe49b69c1,0xefbe4786,0x0fc19dc6,0x240ca1cc,0x2de92c6f,0x4a7484aa,0x5cb0a9dc,0x76f988da,
    0x983e5152,0xa831c66d,0xb00327c8,0xbf597fc7,0xc6e00bf3,0xd5a79147,0x06ca6351,0x14292967,
    0x27b70a85,0x2e1b2138,0x4d2c6dfc,0x53380d13,0x650a7354,0x766a0abb,0x81c2c92e,0x92722c85,
    0xa2bfe8a1,0xa81a664b,0xc24b8b70,0xc76c51a3,0xd192e819,0xd6990624,0xf40e3585,0x106aa070,
    0x19a4c116,0x1e376c08,0x2748774c,0x34b0bcb5,0x391c0cb3,0x4ed8aa4a,0x5b9cca4f,0x682e6ff3,
    0x748f82ee,0x78a5636f,0x84c87814,0x8cc70208,0x90befffa,0xa4506ceb,0xbef9a3f7,0xc67178f2,
};

inline uint32_t rotr(uint32_t x, uint32_t n) {
    return (x >> n) | (x << (32 - n));
}

void sha256_transform(sha256_ctx & ctx, const uint8_t * p) {
    uint32_t m[64];
    for (int i = 0; i < 16; i++) {
        m[i] = (uint32_t(p[i*4]) << 24) | (uint32_t(p[i*4+1]) << 16) |
               (uint32_t(p[i*4+2]) << 8) | uint32_t(p[i*4+3]);
    }
    for (int i = 16; i < 64; i++) {
        const uint32_t s0 = rotr(m[i-15], 7) ^ rotr(m[i-15], 18) ^ (m[i-15] >> 3);
        const uint32_t s1 = rotr(m[i-2], 17) ^ rotr(m[i-2], 19) ^ (m[i-2] >> 10);
        m[i] = m[i-16] + s0 + m[i-7] + s1;
    }

    uint32_t a = ctx.state[0], b = ctx.state[1], c = ctx.state[2], d = ctx.state[3];
    uint32_t e = ctx.state[4], f = ctx.state[5], g = ctx.state[6], h = ctx.state[7];

    for (int i = 0; i < 64; i++) {
        const uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
        const uint32_t ch = (e & f) ^ (~e & g);
        const uint32_t t1 = h + S1 + ch + K256[i] + m[i];
        const uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
        const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        const uint32_t t2 = S0 + maj;
        h = g; g = f; f = e; e = d + t1;
        d = c; c = b; b = a; a = t1 + t2;
    }

    ctx.state[0] += a; ctx.state[1] += b; ctx.state[2] += c; ctx.state[3] += d;
    ctx.state[4] += e; ctx.state[5] += f; ctx.state[6] += g; ctx.state[7] += h;
}

void sha256_init(sha256_ctx & ctx) {
    ctx.state[0] = 0x6a09e667; ctx.state[1] = 0xbb67ae85;
    ctx.state[2] = 0x3c6ef372; ctx.state[3] = 0xa54ff53a;
    ctx.state[4] = 0x510e527f; ctx.state[5] = 0x9b05688c;
    ctx.state[6] = 0x1f83d9ab; ctx.state[7] = 0x5be0cd19;
    ctx.bitlen   = 0;
    ctx.datalen  = 0;
}

void sha256_update(sha256_ctx & ctx, const void * vdata, size_t len) {
    const uint8_t * data = (const uint8_t *) vdata;
    ctx.bitlen += (uint64_t) len * 8;
    for (size_t i = 0; i < len; i++) {
        ctx.data[ctx.datalen++] = data[i];
        if (ctx.datalen == 64) {
            sha256_transform(ctx, ctx.data);
            ctx.datalen = 0;
        }
    }
}

void sha256_final(sha256_ctx & ctx, uint8_t out[32]) {
    // Padding must be fully explicit. The previous version left ctx.data[i+1 .. 63]
    // untouched in the "no room for the length" branch, so those six bytes came from
    // whatever the stack happened to hold. The digest was then a function of stack
    // garbage: stable within one build/call pattern, different across compilers.
    // That silently split the fingerprint (a 57-byte input, always in this branch)
    // between MSVC and gcc, so two hosts agreed on every field and still derived
    // different chunk keys.
    uint32_t i = ctx.datalen;
    ctx.data[i++] = 0x80;
    if (i > 56) {
        while (i < 64) {
            ctx.data[i++] = 0x00;
        }
        sha256_transform(ctx, ctx.data);
        i = 0;
    }
    while (i < 56) {
        ctx.data[i++] = 0x00;
    }

    const uint64_t bits = ctx.bitlen;
    for (int j = 0; j < 8; j++) {
        ctx.data[63 - j] = (uint8_t) (bits >> (8 * j));
    }
    sha256_transform(ctx, ctx.data);

    for (int j = 0; j < 8; j++) {
        out[j*4]     = (uint8_t) (ctx.state[j] >> 24);
        out[j*4 + 1] = (uint8_t) (ctx.state[j] >> 16);
        out[j*4 + 2] = (uint8_t) (ctx.state[j] >> 8);
        out[j*4 + 3] = (uint8_t)  ctx.state[j];
    }
}

std::string sha256_hex(const void * data, size_t len) {
    sha256_ctx ctx;
    sha256_init(ctx);
    sha256_update(ctx, data, len);
    uint8_t out[32];
    sha256_final(ctx, out);
    char hex[65];
    for (int i = 0; i < 32; i++) {
        snprintf(hex + i*2, 3, "%02x", out[i]);
    }
    return std::string(hex, 64);
}

// Known-answer test. A wrong digest here is not a wrong checksum, it is a different
// keyspace: every chunk key and the model fingerprint come out of this function, so
// the symptom is "the pool never hits" thousands of lines later, on one host only.
// The lengths straddle the 56-byte padding boundary because that branch is the one
// that was broken, and 57 is exactly the fingerprint length in cross-dtype mode.
static bool sha256_selftest() {
    struct vec { std::string in; const char * want; };
    const std::vector<vec> vecs = {
        { "",                     "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855" },
        { "abc",                  "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad" },
        { std::string(55, 'a'),   "9f4390f8d30c2dd92ec9f095b65e2b9ae9b0a925a5258e241c9f1e910f734318" },
        { std::string(57, 'a'),   "f13b2d724659eb3bf47f2dd6af1accc87b81f09f59f2b75e5c0bed6589dfe8c6" },
        { std::string(64, 'a'),   "ffe054fe7ae0cb6dc65c3af9b61d5209f439851db43d0ba5997337df154668eb" },
        { std::string(119, 'a'),  "31eba51c313a5c08226adf18d4a359cfdfd8d2e816b13f4af952f7ea6584dcfb" },
    };
    for (const auto & v : vecs) {
        const std::string got = sha256_hex(v.in.data(), v.in.size());
        if (got != v.want) {
            fprintf(stderr,
                    "kv offload: sha256 self-test FAILED at len %zu: got %s want %s\n",
                    v.in.size(), got.c_str(), v.want);
            return false;
        }
    }
    return true;
}

std::string to_hex(const uint8_t * data, size_t len) {
    std::string s;
    s.reserve(len * 2);
    char buf[3];
    for (size_t i = 0; i < len; i++) {
        snprintf(buf, 3, "%02x", data[i]);
        s += buf;
    }
    return s;
}

// ------------------------------------------------------------------ client

std::mutex g_cli_mutex;

httplib::Client & client() {
    // guarded by g_cli_mutex; single connection reused across calls
    static httplib::Client * cli = nullptr;
    if (cli == nullptr) {
        cli = new httplib::Client(kvo::g_cfg.host, kvo::g_cfg.port);
        cli->set_connection_timeout(5, 0);
        cli->set_read_timeout(300, 0);
        cli->set_write_timeout(300, 0);
        cli->set_keep_alive(true);
        // cpp-httplib caps response bodies at CPPHTTPLIB_PAYLOAD_MAX_LENGTH (100 MB) by
        // default and fails the request with "Exceeded maximum payload size". A chunk is
        // NOT bounded by 100 MB: a 27B hybrid model writes ~173 MB per 256-token chunk
        // because the recurrent state travels with it. With the default cap such a pool
        // uploads fine and can never be read back. 0 means "no limit".
        cli->set_payload_max_length(0);
    }
    return *cli;
}

// ------------------------------------------------------------------ counters

kvo::counters g_counters;
std::mutex g_counters_mutex;
void store_worker_start();

// -------------------------------------------------- async store (P4, M4/M6)
//
// The server main loop serializes chunk blobs (seq_cp + state get_data, a
// device-to-host copy that has to happen on the main thread anyway) and hands
// them to this queue; a background worker does the network PUT so request
// turnaround and the next task are never blocked by storage bandwidth.

constexpr size_t ASYNC_QUEUE_MAX = 32; // chunks; ~600 MiB worst case at 18.9 MiB/chunk

struct async_item {
    std::string          key;
    std::vector<uint8_t> blob;
    kvo::chunk_meta      meta;
};

struct async_queue {
    std::mutex m;
    std::condition_variable cv;
    std::deque<async_item> q;
    bool stop = false;
    bool started = false;
};

async_queue g_aq;
std::thread g_store_worker;

void store_worker_main() {
    for (;;) {
        async_item item;
        {
            std::unique_lock<std::mutex> lock(g_aq.m);
            g_aq.cv.wait(lock, [] { return g_aq.stop || !g_aq.q.empty(); });
            if (g_aq.q.empty()) {
                return; // stop requested and queue drained
            }
            item = std::move(g_aq.q.front());
            g_aq.q.pop_front();
        }

        const int64_t t0 = ggml_time_us();
        const bool ok = kvo::store_chunk(item.key, item.blob, item.meta);
        const int64_t dt = ggml_time_us() - t0;

        {
            std::lock_guard<std::mutex> lock(g_counters_mutex);
            if (ok) {
                g_counters.store_ok++;
                g_counters.store_ms += (uint64_t) (dt / 1000);
            } else {
                g_counters.store_failed++;
            }
        }
        fprintf(stderr, "kv offload: async store chunk %s (%zu bytes, %s) %s in %.1f ms\n",
                item.key.substr(0, 12).c_str(), item.blob.size(),
                kvo::g_cfg.group.c_str(),
                ok ? "ok" : "FAILED", dt / 1000.0);
    }
}

void store_worker_start() {
    std::lock_guard<std::mutex> lock(g_aq.m);
    if (!g_aq.started) {
        g_store_worker = std::thread(store_worker_main);
        g_aq.started = true;
    }
}

} // namespace

// ------------------------------------------------------------------ public

namespace kvo {

config g_cfg;

static const char * mode_name(mode m) {
    switch (m) {
        case mode::chunked: return "chunked";
        case mode::opaque:  return "opaque";
        case mode::tiered:  return "tiered";
        case mode::off:
        default:            return "off";
    }
}

bool init(const std::string & url, int chunk_size, int reserved_seq,
          const llama_model * model, const std::string & model_path,
          const std::string & cache_type_k, const std::string & cache_type_v,
          bool xdtype, uint32_t n_rot_k, uint32_t n_rot_v,
          bool has_recurrent, bool swa_full, bool kv_unified, int n_rs_seq,
          const std::string & policy,
          const std::string & swa_geom) {
    if (url.empty()) {
        return false;
    }

    // KVOF v3.1.3：分块/分层路径靠 seq_cp(reserved -> slot, i*C, (i+1)*C)
    // 合并各块状态。下列内存实现直接拒绝局部范围：
    //   - llama_memory_hybrid_idx::seq_cp   ("partial seq_cp is not supported")
    //   - llama_kv_cache_dsv4::seq_cp       ("DSV4 only supports full sequence copies")
    //   - llama_kv_cache_dsa -> llama_kv_cache::seq_cp 跨流局部拷贝
    // 另外 state reader 是“替换”目标序列的（llama_kv_cache::state_read_meta
    // 中的 seq_rm(dest, -1, -1)），因此也不能先把所有块塞进同一个临时序列
    // 再一次性拷贝。
    // 架构名取自 src/llama-arch.cpp 中对应内存类型的条目。
    // KVOF v3.1.4：这些架构升级为 opaque_direct（整序列 state blob 直取/直写，
    // 全程不碰 seq_cp），auto/opaque 策略下不再全量重算；显式 chunked/tiered
    // 仍然拒绝（二者本质上都需要局部 seq_cp）。
    // KVOF v3.2.2: qwen4exp used to sit in this list. It no longer needs to:
    // llama_memory_hybrid_idx::seq_cp now accepts a ranged copy of the attention
    // cells together with their indexer keys, which is exactly what the tiered
    // path does per chunk, and the recurrent tail still travels separately in the
    // RECR_ONLY window state. The architectures left here reject the range one
    // level down, either in their own seq_cp or in llama_kv_cache_dsv4's.
    static const char * kPartialSeqCpUnsafe[] = {
        "glm5-next",   // llama_memory_hybrid_idx (DSA + KDA): KDA pool rows span the whole sequence
        "glm-dsa",     // llama_kv_cache_dsa (MLA + indexer)
        "deepseek32",  // llama_kv_cache_dsa
        "deepseek4",   // llama_kv_cache_dsv4
        "deepseek41",  // llama_kv_cache_dsv4
        "dflash",      // DSpark stages use llama_kv_cache_dsv4 internals
    };
    char arch_buf[256] = "unknown";
    llama_model_meta_val_str(model, "general.architecture", arch_buf, sizeof(arch_buf));
    const std::string arch_early = arch_buf;
    bool partial_unsafe = false;
    for (const char * bad : kPartialSeqCpUnsafe) {
        if (arch_early == bad) {
            partial_unsafe = true;
            break;
        }
    }

    // Architecture policy. Four classes of answer:
    //
    //   paged attention (dense / SWA / compressed-sparse) -> chunked, as before.
    //   recurrent hybrid (Mamba, GDN, KDA: qwen35, Qwen3-Next, Kimi-Linear) ->
    //       v2 forced a whole-prefix opaque object, which is position-exact but
    //       costs ~1 GB per turn and cannot survive a changed question.
    //       v3 tiered splits it: attention KV -> long-lived chunked keyspace,
    //       recurrent state -> short-lived window keyspace in RAM. Both must hit
    //       at the same token position for a restore to be usable; a window miss
    //       is repaired by bounded replay of the last N tokens.
    //   policy off -> never cache.
    //
    // "chunked" on a recurrent model is still refused: importing attention cells
    // without the recurrent tail leaves seq_pos_max collapsed and the engine
    // silently re-prefills, which is indistinguishable from a broken store.
    mode m = mode::off;
    if (policy == "off") {
        fprintf(stderr, "%s: KV offload disabled by --kv-arch-policy off\n", __func__);
        fflush(stderr);
        return false;
    }
    if (partial_unsafe) {
        // Memory rejects partial seq_cp: the only viable path is the direct
        // opaque whole-prefix object. An explicit chunked/tiered request cannot
        // be honoured (both need per-range seq_cp merges) - refuse instead of
        // silently degrading to full re-prefill.
        if (policy == "chunked" || policy == "tiered") {
            fprintf(stderr, "%s: KV offload disabled: arch '%s' rejects partial seq_cp "
                    "and --kv-arch-policy %s needs per-range seq_cp merges -- use "
                    "auto/opaque (direct whole-prefix objects)\n",
                    __func__, arch_early.c_str(), policy.c_str());
            fflush(stderr);
            return false;
        }
        m = mode::opaque;
        g_cfg.opaque_direct = true;
        fprintf(stderr, "kv offload: arch '%s' rejects partial seq_cp; using direct "
                "opaque whole-prefix export/restore (state_get/state_set only, "
                "no seq_cp)\n", arch_early.c_str());
    } else if (policy == "tiered") {
        // Explicit override works for both hybrid and dense models; a dense model
        // simply has no window tier and behaves like chunked.
        m = mode::tiered;
    } else if (has_recurrent) {
        if (policy == "chunked") {
            fprintf(stderr, "%s: KV offload disabled: this model has recurrent "
                    "(linear-attention) layers and --kv-arch-policy chunked cannot "
                    "represent them -- use auto/tiered/opaque, or the cache will hit, "
                    "restore a state from the wrong position and recompute anyway\n",
                    __func__);
            fflush(stderr);
            return false;
        }
        m = (policy == "opaque") ? mode::opaque : mode::tiered;
    } else {
        m = (policy == "opaque") ? mode::opaque : mode::chunked;
    }

    // 纯 recurrent 架构（Mamba / RWKV：llm_arch_is_recurrent 为 true）使用
    // llama_memory_recurrent。核实结果：llama_memory_has_recurrent() 只对
    // hybrid / hybrid-iswa 返回 true，所以这些模型会落到 chunked/tiered 路径，
    // 而 llama_memory_recurrent::seq_cp 会忽略 p0/p1 整段复制尾部 —— 逐块
    // seq_cp 会静默写入错误状态（不崩）。opaque 路径的整段复制语义恰好匹配，
    // 因此强制走 opaque；显式 chunked 则拒绝，而不是把它们加进
    // partial_seq_cp_safe 黑名单（那会连安全的 opaque 一起禁掉）。
    if (llama_model_is_recurrent(model)) {
        if (policy == "chunked") {
            fprintf(stderr, "%s: KV offload disabled: pure recurrent model cannot "
                    "use --kv-arch-policy chunked (seq_cp ignores the chunk range); "
                    "use opaque/tiered/auto instead\n", __func__);
            fflush(stderr);
            return false;
        }
        m = mode::opaque;
    }

    // KVOF v3.1.5 (B1): every mode except opaque_direct merges ranges with
    // seq_cp(slot <-> scratch). On a per-stream cache (kv_unified == false) the
    // scratch sequence lives in its own stream, so a partial-range copy takes the
    // cross-stream branch and hits
    //   GGML_ASSERT(is_full && "seq_cp() is only supported for full KV buffers")
    // in llama-kv-cache.cpp on the first chunk export. Carving out that extra
    // sequence by bumping n_parallel is not an option either: it changes
    // n_seq_max and therefore size_swa (n_swa * n_seq_max + n_ubatch), which
    // desyncs the SWA alive-cell layout from a server started without offload.
    // Refuse the combination instead of aborting mid-request; opaque_direct
    // writes the slot sequence directly and never needs a scratch id.
    if (!g_cfg.opaque_direct && reserved_seq < 0) {
        if (!kv_unified) {
            fprintf(stderr, "%s: KV offload disabled: mode '%s' merges ranges with seq_cp "
                    "through a scratch sequence, which requires --kv-unified (a non-unified "
                    "per-stream cache asserts on partial seq_cp); start with --kv-unified, or "
                    "use --kv-arch-policy opaque on an architecture that supports direct "
                    "whole-prefix objects\n", __func__, mode_name(m));
        } else {
            fprintf(stderr, "%s: KV offload disabled: mode '%s' needs a scratch sequence, but "
                    "this memory has recurrent layers (so the id must be a real slot) and "
                    "n_parallel is 1 - start with -np 2 or more, or use --kv-arch-policy "
                    "opaque\n", __func__, mode_name(m));
        }
        fflush(stderr);
        return false;
    }

    g_cfg.url         = url;
    g_cfg.m           = m;
    g_cfg.chunk_size  = chunk_size > 0 ? chunk_size : 256;
    g_cfg.reserved_seq = reserved_seq;
    // Recurrent state is fp32 and already high-entropy; zstd on it costs CPU and
    // saves nothing (measured: 8.7% on f16 KV, less on recurrent rows). Keep the
    // opaque group uncompressed and let the chunked group use the node default.
    g_cfg.compress    = (m != mode::opaque);
    g_cfg.group       = (m == mode::opaque) ? "recr" : "attn";

    // Tiered mode owns two keyspaces under one fingerprint:
    //   "attn"  -> fp + "|tiered-attn"  : per-chunk attention state, long TTL
    //   "recr"  -> fp + "|tiered-recr"  : per-prefix recurrent window, short TTL
    // The suffix is applied per-key below (tier_fp()), not to g_cfg.fp, so the
    // legacy chunked/opaque pools keep their exact v1/v2 keys.
    g_cfg.window_ttl      = 180;
    g_cfg.replay_tokens   = 256;
    g_cfg.window_ram_only = true;
    g_cfg.has_recurrent   = has_recurrent;

    // KVOF v3.2.0 (merged): --rs-snapshots > 0 is supported. The rollback planes
    // travel inside the exported blob (recurrent RSPL trailer, dsv4 DSPL trailer)
    // and a restore rewinds with seq_rm instead of forcing plane 0. The v3.1.5
    // export refusal (rs_idx_unsafe) existed only because the blob used to carry
    // a single plane, so it is lifted here.
    if (n_rs_seq > 0) {
        fprintf(stderr, "%s: --rs-snapshots %d: rollback planes travel in the exported blob, "
                "exports enabled\n", __func__, n_rs_seq);
        fflush(stderr);
    }

    // parse http://host:port
    const std::string prefix = "http://";
    std::string rest = url;
    if (rest.rfind(prefix, 0) == 0) {
        rest = rest.substr(prefix.size());
    } else if (rest.rfind("https://", 0) == 0) {
        fprintf(stderr, "%s: https is not supported for kv offload, disabling\n", __func__);
        return false;
    }
    const auto colon = rest.rfind(':');
    if (colon == std::string::npos) {
        g_cfg.host = rest;
        g_cfg.port = 80;
    } else {
        g_cfg.host = rest.substr(0, colon);
        g_cfg.port = atoi(rest.substr(colon + 1).c_str());
    }
    if (g_cfg.host.empty() || g_cfg.port <= 0) {
        fprintf(stderr, "%s: invalid kv offload url '%s', disabling\n", __func__, url.c_str());
        return false;
    }

    // model fingerprint: canonical string of architecture-relevant fields
    if (!sha256_selftest()) {
        // Refuse to run rather than derive keys from a hash we cannot trust: a bad
        // digest here is indistinguishable from a healthy server that never hits.
        fprintf(stderr, "kv offload: disabling, sha256 implementation is broken\n");
        return false;
    }

    // 架构名已在 init 开头读取（arch_early，policy 解析需要它）；这里直接复用。
    const std::string arch = arch_early;

    // KVOF v3.1.3/v3.1.4：名单检测已提前到 policy 解析之前（见上方
    // kPartialSeqCpUnsafe）。unsafe 且 policy 为 auto/opaque 的架构走
    // opaque_direct（m 已设为 opaque）；显式 chunked/tiered 已被拒绝。
    g_cfg.partial_seq_cp_safe = !partial_unsafe;

    uint64_t file_size = 0;
    try {
        file_size = (uint64_t) std::filesystem::file_size(model_path);
    } catch (...) {}

    // v3.1.3 fingerprint：补上不改变 n_layer/n_head_kv/embedding/vocab/rope/
    // 文件大小、但会改变 KV 与窗口状态的架构特征：SWA 窗口、MTP/nextn 层数、
    // recurrent 标志。版本标记把新 keyspace 与 v3.1.2 的存量隔离。
    // KVOF v3.1.5：版本标记升到 kvof3f3（SWA 模型的 fp 语义变化，见下），
    // 同时把 v3.1.4 及更早的 SWA chunk 从 keyspace 隔离——它们的 alive 布局
    // 取决于导出时的生成长度（释放时导出），restore 侧复现不了，属于已知
    // 漂移源，绝不能命中。
    const std::string fp_src = arch + "|" +
        std::to_string(llama_model_n_layer(model)) + "|" +
        std::to_string(llama_model_n_head_kv(model)) + "|" +
        std::to_string(llama_model_n_embd(model)) + "|" +
        std::to_string(llama_vocab_n_tokens(llama_model_get_vocab(model))) + "|" +
        std::to_string(llama_model_rope_freq_scale_train(model)) + "|" +
        std::to_string(file_size) + "|kvof3f3|" +
        // --swa-full 把 SWA 子缓存容量改成全量，server 侧有效 n_swa 为 0
        //（server-context.cpp 的 n_swa = swa_full ? 0 : model_n_swa）。
        // 必须用同一个有效值参与 fp：否则同一模型带/不带该开关会生成相同
        // key，但 KV 布局不同，跨命中会读到错误状态。n_swa=0 的模型 fp 不变。
        std::to_string(swa_full ? 0 : llama_model_n_swa(model)) + "|" +
        std::to_string(llama_model_n_layer_nextn(model)) + "|" +
        (llama_model_is_recurrent(model) ? "1" : "0") + "|" +
        (xdtype ? std::string("kvof2-xdtype") : cache_type_k + "|" + cache_type_v) +
        // KVOF v3.1.5 SWA layout：SWA（含 swa-full）模型的 alive 布局由缓存
        // 几何决定（size_swa / size_base 依赖 n_parallel、n_ubatch、unified、
        // n_ctx）。restore 侧几何不一致时 alive 布局必然错位，而错位会让
        // attention 的 FP 累加顺序相对 baseline 改变，在低概率分歧位产生
        // 贪婪解码漂移（temperature=0 输出逐字不一致）。把几何纳入 fp：
        // 不一致 -> key 不同 -> miss -> 全量重 prefill，正确性兜底。
        // dense 模型无 SWA 子缓存、无 ring purge，alive 布局恒等，fp 不变，
        // 存量 dense store 全部保持有效。
        (llama_model_n_swa(model) > 0 ? "|swageom:" + swa_geom : "") +
        // Opaque objects hold a different state layout (recurrent cells + full KV)
        // than chunked ones; a separate keyspace keeps the two pools from ever
        // being mistaken for each other. Chunked keeps the v1 string verbatim so
        // every existing store stays valid.
        (m == mode::opaque ? "|opaque" : "") +
        // KVOF v3.2.0/v3.2.2: blobs written with --rs-snapshots > 0 carry the
        // RSPL / DSPL plane trailer; without it a context that expects the trailer
        // (or the reverse) cannot parse the blob. Keep those objects in their own
        // keyspace so an rs=0 store entry never shadows an rs>0 export for good.
        // The count N is deliberately not in the key: a blob carrying fewer valid
        // planes than the reader's N restores cleanly (rs_valid = planes carried).
        (n_rs_seq > 0 ? "|rsplanes" : "");

    sha256_ctx ctx;
    sha256_init(ctx);
    sha256_update(ctx, fp_src.data(), fp_src.size());
    g_cfg.fp.resize(32);
    sha256_final(ctx, g_cfg.fp.data());

    // The fingerprint decides every chunk key, so when two processes disagree about
    // keys the only useful artefact is the pre-hash string. Print input and output on
    // the SAME unbuffered line: stdout is block-buffered under redirection, so pairing
    // a separate stderr line with a later stdout line is unreliable.
    fprintf(stderr, "kv offload: fp_src = %s -> fp = %s\n",
            fp_src.c_str(), to_hex(g_cfg.fp.data(), 8).c_str());

    g_cfg.enabled = true;
    g_cfg.arch         = arch;
    g_cfg.xdtype       = xdtype;
    g_cfg.cache_type_k = cache_type_k;
    g_cfg.cache_type_v = cache_type_v;
    g_cfg.n_rot_k      = n_rot_k;
    g_cfg.n_rot_v      = n_rot_v;
    g_cfg.n_swa_model  = (int) llama_model_n_swa(model);
    g_cfg.swa_geom     = swa_geom;

    fprintf(stdout, "%s: kv offload enabled, mode = %s, group = %s, url = %s, chunk = %d tokens, "
            "reserved_seq = %d, cache_type = %s/%s, n_rot = %u/%u, compress = %s, fp = %s%s\n",
            __func__,
            m == mode::opaque ? "opaque (recurrent layers: whole-prefix objects)"
                              : m == mode::tiered
                                ? "tiered (attention chunks + short-lived recurrent window)"
                                : "chunked (paged attention: per-chunk objects)",
            g_cfg.group.c_str(), url.c_str(), g_cfg.chunk_size, g_cfg.reserved_seq,
            cache_type_k.c_str(), cache_type_v.c_str(), n_rot_k, n_rot_v,
            g_cfg.compress ? "on" : "off (high-entropy state)",
            to_hex(g_cfg.fp.data(), 8).c_str(),
            xdtype ? " (cross-dtype pool: fp excludes cache_type)" : "");
    // stdout is block-buffered when the server log is redirected to a file; without
    // this flush the fingerprint never reaches the log, which is exactly the value
    // you need to compare when two processes disagree about chunk keys.
    fflush(stdout);
    return true;
}

void shutdown() {
    g_cfg.enabled = false;
    {
        std::lock_guard<std::mutex> lock(g_aq.m);
        g_aq.stop = true;
    }
    g_aq.cv.notify_all();
    if (g_store_worker.joinable()) {
        g_store_worker.join();
    }
}

std::vector<std::string> prefix_keys(const std::vector<llama_token> & tokens,
                                     int chunk_size) {
    std::vector<std::string> keys;
    const size_t n_chunks = tokens.size() / (size_t) chunk_size;
    keys.reserve(n_chunks);

    sha256_ctx ctx;
    uint8_t out[32];
    uint8_t prev[32] = {0};
    bool    has_prev = false;

    for (size_t c = 0; c < n_chunks; c++) {
        sha256_init(ctx);
        sha256_update(ctx, g_cfg.fp.data(), g_cfg.fp.size());
        if (has_prev) {
            sha256_update(ctx, prev, 32);
        }
        sha256_update(ctx, tokens.data() + c * chunk_size,
                      sizeof(llama_token) * chunk_size);
        sha256_final(ctx, out);
        keys.push_back(to_hex(out, 32));
        memcpy(prev, out, 32);
        has_prev = true;
    }

    return keys;
}

// ------------------------------------------------------------------ opaque keys
//
// The opaque pool chains per TOKEN, not per chunk: a stored object must be
// addressable at exactly the length it was exported at, and prompts end wherever
// they end. Chunked keys are unaffected (separate keyspace, see init()).
static void chain_step_ex(const std::vector<uint8_t> & fp, uint8_t prev[32],
                          bool & has_prev, const llama_token * tok, uint8_t out[32]) {
    sha256_ctx ctx;
    sha256_init(ctx);
    sha256_update(ctx, fp.data(), fp.size());
    if (has_prev) {
        sha256_update(ctx, prev, 32);
    }
    sha256_update(ctx, tok, sizeof(llama_token));
    sha256_final(ctx, out);
    memcpy(prev, out, 32);
    has_prev = true;
}

static void chain_step(uint8_t prev[32], bool & has_prev, const llama_token * tok, uint8_t out[32]) {
    chain_step_ex(g_cfg.fp, prev, has_prev, tok, out);
}

// v3: derive a keyspace-specific fingerprint. The tier suffix is hashed into a
// fresh 32-byte prefix, so tiered objects can never collide with the legacy
// chunked / opaque pools even though they are derived from one model fp.
static std::vector<uint8_t> tier_fp(const char * kind) {
    std::vector<uint8_t> out(32);
    if (g_cfg.m != mode::tiered) {
        return g_cfg.fp;
    }
    std::string src(reinterpret_cast<const char *>(g_cfg.fp.data()), g_cfg.fp.size());
    src += "|tiered-";
    src += kind;
    sha256_ctx ctx;
    sha256_init(ctx);
    sha256_update(ctx, src.data(), src.size());
    sha256_final(ctx, out.data());
    return out;
}

static std::vector<std::string> tiered_chunk_keys(const std::vector<llama_token> & tokens,
                                                  const std::vector<uint8_t> & fp, int C) {
    std::vector<std::string> keys;
    const size_t n_chunks = tokens.size() / (size_t) C;
    keys.reserve(n_chunks);
    uint8_t prev[32] = {0}, out[32] = {0};
    bool has_prev = false;
    for (size_t c = 0; c < n_chunks; c++) {
        sha256_ctx ctx;
        sha256_init(ctx);
        sha256_update(ctx, fp.data(), fp.size());
        if (has_prev) {
            sha256_update(ctx, prev, 32);
        }
        sha256_update(ctx, tokens.data() + c * C, sizeof(llama_token) * C);
        sha256_final(ctx, out);
        keys.push_back(to_hex(out, 32));
        memcpy(prev, out, 32);
        has_prev = true;
    }
    return keys;
}

std::vector<std::string> tiered_attn_keys(const std::vector<llama_token> & tokens, int C) {
    return tiered_chunk_keys(tokens, tier_fp("attn"), C);
}

std::vector<probe> tiered_window_probes(const std::vector<llama_token> & tokens) {
    std::vector<probe> ps;
    if (tokens.empty()) {
        return ps;
    }
    const auto fp = tier_fp("recr");
    ps.reserve(tokens.size());
    uint8_t prev[32] = {0}, out[32] = {0};
    bool has_prev = false;
    for (size_t i = 0; i < tokens.size(); i++) {
        chain_step_ex(fp, prev, has_prev, &tokens[i], out);
        ps.push_back({(int) i + 1, to_hex(out, 32)});
    }
    return ps;
}

std::string tiered_window_key(const std::vector<llama_token> & tokens) {
    const auto ps = tiered_window_probes(tokens);
    return ps.empty() ? std::string() : ps.back().key;
}

std::string whole_key(const std::vector<llama_token> & tokens) {
    uint8_t prev[32] = {0};
    uint8_t out[32]  = {0};
    bool    has_prev = false;
    for (const auto & t : tokens) {
        chain_step(prev, has_prev, &t, out);
    }
    return has_prev ? to_hex(out, 32) : std::string();
}

std::vector<probe> probe_keys(const std::vector<llama_token> & tokens, int chunk_size) {
    GGML_UNUSED(chunk_size);
    std::vector<probe> ps;
    if (tokens.empty()) {
        return ps;
    }
    ps.reserve(tokens.size());

    uint8_t prev[32] = {0};
    uint8_t out[32]  = {0};
    bool    has_prev = false;

    // Every prefix length, not just the chunk grid: an opaque object is exported at
    // whatever length the sequence happened to end at (prompt + generated tokens),
    // and the next request shares that exact prefix. Probing only at C, 2C, ... would
    // miss every export whose end is not chunk-aligned, which is almost all of them.
    // Cost is one hash per token (already required to chain) and 64 bytes per probe
    // in the lookup body -- ~0.5 MB for an 8k prompt, on the same keep-alive socket.
    for (size_t i = 0; i < tokens.size(); i++) {
        chain_step(prev, has_prev, &tokens[i], out);
        ps.push_back({(int) i + 1, to_hex(out, 32)});
    }
    return ps;
}

// ------------------------------------------------------- v3.2.0 history-plane aliases
//
// An opaque object covers one exact prefix [0, n). Restoring a shorter prefix used to
// be impossible: the stored state is the state at n, and nothing in it knows what the
// state looked like at n-1. A context built with --rs-snapshots N does know: it keeps
// (1+N) planes of its recurrent/compressed state, and plane d IS the state at n-d
// (the engine's own rollout path uses exactly those planes, see
// src/llama-memory-recurrent.cpp [TAG_RS_STATE_PLANES]).
//
// So exporting writes one tiny alias object per *valid* plane (at most N, and only
// the planes the exporting ubatch actually computed) at the prefix lengths
// n-1 .. n-valid_d. See src/llama-memory-recurrent.cpp note_ubatch / seq_rs_planes.
// Each alias is a pointer, not a copy: {parent key, plane d, parent length}. A request
// whose prompt diverges from the parent at n-d probes length n-d, hits the alias,
// fetches the parent blob once, restores it and then rewinds d tokens - the state at
// n-d is then exact by construction, and only d tokens plus the new tail are replayed.
//
// Alias keys are domain-separated ('alias' + the chained prefix hash) so they can never
// overwrite a real whole-prefix object at the same length.
static constexpr uint32_t KVO_ALIAS_MAGIC   = 0x414F564B; // 'KVOA'
static constexpr uint32_t KVO_ALIAS_VERSION = 1;

std::string alias_key(const std::string & prefix_key) {
    std::string src = "kvof-alias-v1|";
    src += prefix_key;
    uint8_t out[32];
    sha256_ctx ctx;
    sha256_init(ctx);
    sha256_update(ctx, src.data(), src.size());
    sha256_final(ctx, out);
    return to_hex(out, 32);
}

static std::vector<uint8_t> alias_blob(const std::string & parent_key, int plane, int n_parent) {
    std::vector<uint8_t> out(4 + 4 + 4 + 4 + parent_key.size());
    uint8_t * p = out.data();
    auto put = [&](uint32_t v) { memcpy(p, &v, sizeof(v)); p += sizeof(v); };

    put(KVO_ALIAS_MAGIC);
    put(KVO_ALIAS_VERSION);
    put((uint32_t) plane);
    put((uint32_t) n_parent);
    memcpy(p, parent_key.data(), parent_key.size());
    return out;
}

bool is_alias_blob(const std::vector<uint8_t> & blob) {
    uint32_t magic = 0;
    if (blob.size() < 16) {
        return false;
    }
    memcpy(&magic, blob.data(), sizeof(magic));
    return magic == KVO_ALIAS_MAGIC;
}

bool parse_alias(const std::vector<uint8_t> & blob, alias_ref & ref) {
    if (!is_alias_blob(blob)) {
        return false;
    }

    uint32_t magic, version, plane, n_parent;
    memcpy(&magic,    blob.data() + 0,  4);
    memcpy(&version,  blob.data() + 4,  4);
    memcpy(&plane,    blob.data() + 8,  4);
    memcpy(&n_parent, blob.data() + 12, 4);

    if (magic != KVO_ALIAS_MAGIC || version != KVO_ALIAS_VERSION) {
        return false;
    }
    if (blob.size() != 16 + 64) {
        return false;
    }

    ref.parent_key.assign((const char *) blob.data() + 16, 64);
    ref.plane    = (int) plane;
    ref.n_parent = (int) n_parent;
    return ref.plane > 0 && ref.n_parent > ref.plane;
}

int store_aliases(const std::vector<probe> & probes, int n, int max_d,
                  int min_len, const std::string & parent_key) {
    if (!g_cfg.enabled || parent_key.empty() || max_d <= 0) {
        return 0;
    }

    int stored = 0;
    for (int d = 1; d <= max_d; d++) {
        const int len = n - d;
        if (len < min_len || len <= 0 || len >= (int) probes.size()) {
            continue;
        }

        const std::string key = alias_key(probes[len - 1].key);
        const auto blob = alias_blob(parent_key, d, n);

        chunk_meta meta;
        meta.block    = 0;
        meta.pos0     = 0;
        meta.pos1     = len;
        meta.n_tokens = len;

        // aliases are pointers: never compress them, keep them out of the async queue
        // so the parent PUT and its aliases are ordered
        if (store_chunk(key, blob, meta)) {
            stored++;
        }
    }
    return stored;
}

bool lookup_alias(const std::vector<probe> & probes, int max_d, int & best_len, alias_ref & ref) {
    best_len = 0;
    if (!g_cfg.enabled || probes.empty() || max_d <= 0) {
        return false;
    }

    // Every prefix length, for the same reason probe_keys() does it: the divergence
    // point between two prompts is arbitrary, and an alias written at length L is
    // exactly the object a request that diverges at L must find. Limiting this to the
    // request's own tail lengths would only work when the new prompt is *shorter*
    // than the parent, which is not the interesting case.
    nlohmann::json req;
    req["mode"] = "any";
    auto & arr = req["hashes"] = nlohmann::json::array();
    std::vector<int> lens;
    lens.reserve(probes.size());
    for (const auto & p : probes) {
        arr.push_back(alias_key(p.key));
        lens.push_back(p.n_tokens);
    }
    if (lens.empty()) {
        return false;
    }

    std::vector<int> hits;
    {
        // fetch_chunk() takes the same client mutex, so the lock must not be held
        // across it: scope the lookup instead of holding it for the whole body
        std::lock_guard<std::mutex> lock(g_cli_mutex);
        auto res = client().Post("/v1/lookup", req.dump(), "application/json");
        if (!res || res->status != 200) {
            return false;
        }

        try {
            auto j = nlohmann::json::parse(res->body);
            if (j.contains("hits")) {
                for (const auto & h : j["hits"]) {
                    hits.push_back(h.get<int>());
                }
            } else {
                const int longest = j.value("longest", 0);
                if (longest > 0 && longest <= (int) lens.size()) {
                    hits.push_back(longest - 1);
                }
            }
        } catch (...) {
            return false;
        }
    }

    if (hits.empty()) {
        return false;
    }

    // Longest prefix wins, but a stale/invalid alias (missing parent blob,
    // malformed pointer, plane deeper than this context can roll back) must not
    // hide a shorter still-valid candidate: validate candidates in descending
    // length order until one passes.
    std::vector<int> cand;
    cand.reserve(hits.size());
    for (int idx : hits) {
        if (idx >= 0 && idx < (int) lens.size() &&
            std::find(cand.begin(), cand.end(), idx) == cand.end()) {
            cand.push_back(idx);
        }
    }
    std::sort(cand.begin(), cand.end(), [&](int a, int b) { return lens[a] > lens[b]; });

    for (int idx : cand) {
        const std::string key = alias_key(probes[lens[idx] - 1].key);
        std::vector<uint8_t> blob;
        kvo::alias_ref cand_ref;
        if (!fetch_chunk(key, blob) || !parse_alias(blob, cand_ref)) {
            continue;
        }
        if (cand_ref.n_parent != lens[idx] + cand_ref.plane) {
            continue;
        }
        // a plane this context does not have would require a wider blob layout than the
        // one this build writes; the state load would fail anyway, but refuse it here so
        // the caller falls back to other candidates instead of a doomed fetch
        if (cand_ref.plane > max_d) {
            continue;
        }
        ref = cand_ref;
        best_len = lens[idx];
        return true;
    }
    return false;
}

bool lookup_longest(const std::vector<std::string> & keys, int & longest) {
    longest = 0;
    if (!g_cfg.enabled || keys.empty()) {
        return false;
    }

    nlohmann::json req;
    req["hashes"] = keys;

    std::lock_guard<std::mutex> lock(g_cli_mutex);
    auto res = client().Post("/v1/lookup", req.dump(), "application/json");
    if (!res || res->status != 200) {
        return false;
    }

    try {
        auto j = nlohmann::json::parse(res->body);
        longest = j.value("longest", 0);
    } catch (...) {
        return false;
    }
    return true;
}

// Opaque mode asks a different question: "which of these prefix lengths do you
// have?", not "how long is the unbroken run from zero". Storage holds one object
// per finished prompt, so the useful answer is the longest one present, and the
// gap below it is expected rather than a sign of a broken pool.
bool lookup_any(const std::vector<probe> & probes, int & best_tokens,
                std::vector<int> * hits_out) {
    best_tokens = 0;
    if (hits_out) {
        hits_out->clear();
    }
    if (!g_cfg.enabled || probes.empty()) {
        return false;
    }

    nlohmann::json req;
    req["mode"] = "any";
    auto & arr = req["hashes"] = nlohmann::json::array();
    for (const auto & p : probes) {
        arr.push_back(p.key);
    }

    std::lock_guard<std::mutex> lock(g_cli_mutex);
    auto res = client().Post("/v1/lookup", req.dump(), "application/json");
    if (!res || res->status != 200) {
        return false;
    }

    try {
        auto j = nlohmann::json::parse(res->body);
        if (j.contains("hits")) {
            for (const auto & h : j["hits"]) {
                const int idx = h.get<int>();
                if (idx >= 0 && idx < (int) probes.size()) {
                    best_tokens = std::max(best_tokens, probes[idx].n_tokens);
                    if (hits_out) {
                        hits_out->push_back(idx);
                    }
                }
            }
        } else {
            // older node: "longest" counts a run from index 0, useless here
            const int longest = j.value("longest", 0);
            if (longest > 0 && longest <= (int) probes.size()) {
                best_tokens = probes[longest - 1].n_tokens;
                if (hits_out) {
                    hits_out->push_back(longest - 1);
                }
            }
        }
    } catch (...) {
        return false;
    }
    return true;
}

// P6-B: when the pool is dtype-agnostic, every fetch states which representation
// this context can restore. The storage node transcodes on demand and echoes the
// rotation it applied. The client checks the response before the body is used:
// sha256 over the returned bytes, then dtype/n_rot against this context's own
// values (see verify_chunk_response below). A node that ignored the request, or
// served a dirty cache entry, is treated as a miss instead of being restored.
static std::string chunk_url(const std::string & key) {
    if (!kvo::g_cfg.xdtype) {
        return "/v1/chunks/" + key;
    }
    return "/v1/chunks/" + key +
        "?ctk=" + kvo::g_cfg.cache_type_k +
        "&ctv=" + kvo::g_cfg.cache_type_v +
        "&nrotk=" + std::to_string(kvo::g_cfg.n_rot_k) +
        "&nrotv=" + std::to_string(kvo::g_cfg.n_rot_v);
}

// "fetch failed at chunk 0" on its own is undiagnosable: a 404 (key not there), a
// 400 (the storage node rejected the dtype request) and a transport error all look
// identical from the caller. Print the status and the node's own error text, capped
// so a full-cache miss storm cannot flood the log.
static void log_fetch_failure(const std::string & url, const httplib::Result & res) {
    static std::atomic<int> n_logged{0};
    if (n_logged.fetch_add(1) >= 5) {
        return;
    }
    if (!res) {
        fprintf(stderr, "kv offload: fetch %s -> no response (%s)\n",
                url.c_str(), httplib::to_string(res.error()).c_str());
    } else {
        std::string body = res->body.substr(0, 300);
        fprintf(stderr, "kv offload: fetch %s -> HTTP %d %s\n",
                url.c_str(), res->status, body.c_str());
    }
    fflush(stderr);
}

// Reject a chunk response before its body reaches state_set. The store echoes
// X-KVOF-SHA256 over the bytes it actually returns, and - for cross-dtype
// requests - the dtype/rotation it transcoded to. Without this check a flipped
// byte, a node that ignored ?ctk=&nrotk=, or a dirty cache entry ("declared
// q4_0, f16 bytes") would be restored silently: state_read only rejects a blob
// when a layer type is outright incompatible, and a wrong rotation or geometry
// can pass both the size and the position checks.
//
// Missing headers count as unverifiable -> miss. Otherwise a node that simply
// omits them would permanently disable verification. DTYPE/NROT are only
// required for xdtype fetches: in a native pool the key itself is dtype-specific
// (cache_type is part of the fingerprint), so the node has nothing to transcode.
static void log_verify_failure(const std::string & key, const char * why,
                               const std::string & detail) {
    static std::atomic<int> n_logged{0};
    if (n_logged.fetch_add(1) >= 5) {
        return;
    }
    const std::string suffix = detail.empty() ? std::string() : " (" + detail + ")";
    fprintf(stderr, "kv offload: fetch %s rejected: %s%s\n", key.c_str(), why, suffix.c_str());
    fflush(stderr);
}

static bool verify_chunk_response(const std::string & key, const httplib::Result & res) {
    const std::string sha = res->get_header_value("X-KVOF-SHA256");
    if (sha.empty()) {
        log_verify_failure(key, "header missing", "X-KVOF-SHA256");
        return false;
    }
    const std::string got = sha256_hex(res->body.data(), res->body.size());
    if (got != sha) {
        log_verify_failure(key, "sha mismatch", got + " != " + sha);
        return false;
    }
    if (!kvo::g_cfg.xdtype) {
        return true;
    }
    const std::string dt = res->get_header_value("X-KVOF-DTYPE");
    if (dt.empty()) {
        log_verify_failure(key, "header missing", "X-KVOF-DTYPE");
        return false;
    }
    const std::string want_dt = kvo::g_cfg.cache_type_k + "/" + kvo::g_cfg.cache_type_v;
    if (dt != want_dt) {
        log_verify_failure(key, "dtype mismatch", dt + " != " + want_dt);
        return false;
    }
    const std::string nr = res->get_header_value("X-KVOF-NROT");
    if (nr.empty()) {
        log_verify_failure(key, "header missing", "X-KVOF-NROT");
        return false;
    }
    const std::string want_nr =
        std::to_string(kvo::g_cfg.n_rot_k) + "/" + std::to_string(kvo::g_cfg.n_rot_v);
    if (nr != want_nr) {
        log_verify_failure(key, "nrot mismatch", nr + " != " + want_nr);
        return false;
    }
    return true;
}

bool fetch_chunk(const std::string & key, std::vector<uint8_t> & out) {
    if (!g_cfg.enabled) {
        return false;
    }

    const std::string url = chunk_url(key);
    std::lock_guard<std::mutex> lock(g_cli_mutex);
    auto res = client().Get(url.c_str());
    if (!res || res->status != 200) {
        log_fetch_failure(url, res);
        return false;
    }
    if (!verify_chunk_response(key, res)) {
        return false;
    }

    out.assign(res->body.begin(), res->body.end());
    return true;
}

// Per-thread connection for the parallel fetcher. httplib::Client is not
// thread-safe and the shared client() is mutex-guarded, so going through it
// would serialise the downloads again — defeating the point of N workers.
static httplib::Client & client_tls() {
    thread_local std::unique_ptr<httplib::Client> cli;
    if (!cli) {
        cli.reset(new httplib::Client(kvo::g_cfg.host, kvo::g_cfg.port));
        cli->set_connection_timeout(5, 0);
        cli->set_read_timeout(300, 0);
        cli->set_write_timeout(300, 0);
        cli->set_keep_alive(true);
        cli->set_payload_max_length(0);   // see client(): chunks are not 100 MB-bounded
    }
    return *cli;
}

bool fetch_chunk_par(const std::string & key, std::vector<uint8_t> & out) {
    if (!kvo::g_cfg.enabled) {
        return false;
    }
    const std::string url = chunk_url(key);
    auto res = client_tls().Get(url.c_str());
    if (!res || res->status != 200) {
        log_fetch_failure(url, res);
        return false;
    }
    if (!verify_chunk_response(key, res)) {
        return false;
    }
    out.assign(res->body.begin(), res->body.end());
    return true;
}

bool state_get(llama_context * ctx, llama_seq_id seq, const char * kind,
               std::vector<uint8_t> & out) {
    if (!ctx) {
        return false;
    }
    // "whole" = flags 0: every sub-cache of the memory implementation travels
    // together (attention KV + recurrent cells + indexers). This is the only
    // kind the opaque_direct path may use: it never needs to be sliced, so it
    // never touches seq_cp and is safe on partial-seq_cp-rejecting memories.
    llama_state_seq_flags flags = 0;
    if (strcmp(kind, "recr") == 0) {
        flags = LLAMA_STATE_SEQ_FLAGS_RECR_ONLY;
    } else if (strcmp(kind, "swa") == 0) {
        // KVOF v3.1.5: swa sub-cache only. On llama_kv_cache_iswa the base
        // (full-attention) sub-cache has swa_type NONE and skips states under
        // PARTIAL_ONLY (== SWA_ONLY), so this flag selects exactly the SWA ring
        // cells. Diagnostic channel only - the server does not export SWA ring
        // states (a partial ring cannot be made bit-identical to a fresh prefill,
        // see kvo_restore_tiered), but it is the only way to inspect the ring.
        flags = LLAMA_STATE_SEQ_FLAGS_SWA_ONLY;
    } else if (strcmp(kind, "whole") != 0) {
        flags = LLAMA_STATE_SEQ_FLAGS_ATTN_ONLY;
    }
    const size_t sz = llama_state_seq_get_size_ext(ctx, seq, flags);
    if (sz == 0) {
        return false;
    }
    out.resize(sz);
    return llama_state_seq_get_data_ext(ctx, out.data(), sz, seq, flags) == sz;
}

bool state_set(llama_context * ctx, llama_seq_id seq, const char * kind,
               const std::vector<uint8_t> & blob) {
    if (!ctx || blob.empty()) {
        return false;
    }
    llama_state_seq_flags flags = 0;
    if (strcmp(kind, "recr") == 0) {
        flags = LLAMA_STATE_SEQ_FLAGS_RECR_ONLY;
    } else if (strcmp(kind, "swa") == 0) {
        flags = LLAMA_STATE_SEQ_FLAGS_SWA_ONLY;
    } else if (strcmp(kind, "whole") != 0) {
        flags = LLAMA_STATE_SEQ_FLAGS_ATTN_ONLY;
    }
    return llama_state_seq_set_data_ext(ctx, blob.data(), blob.size(), seq, flags) == blob.size();
}

// KVOF v3.2.0 (merged): no rs_idx export ban. --rs-snapshots > 0 blobs carry the
// rollback planes (RSPL / DSPL trailers), and the restore path rewinds through
// seq_rm instead of forcing plane 0.
static bool export_allowed() {
    return true;
}

// A chunk key is a prefix hash, so one key has exactly one native representation.
// The store answers 400 "content/key conflict" when the key exists with different
// bytes - a re-export after a cross-dtype transcode, a re-run with a different
// batch split, a restored-then-re-exported prefix. That is not a failure: the
// object is already in the pool and every reader gets the stored one. Treating it
// as an error turns repeat exports into a retry storm and, with the async store
// queue, can make a whole run look like it failed to export.
static bool put_ok(const std::string & key, const httplib::Result & res) {
    if (!res) {
        return false;
    }
    if (res->status == 200) {
        return true;
    }
    if (res->status == 400 && res->body.find("content/key conflict") != std::string::npos) {
        static std::atomic<int> n_logged{0};
        if (n_logged.fetch_add(1) < 5) {
            fprintf(stderr, "kv offload: store %s already present with different bytes "
                    "(content/key conflict), keeping the stored object\n", key.c_str());
            fflush(stderr);
        }
        return true;
    }
    return false;
}

// v3 tiered PUT: per-object descriptor carries tier / TTL / ram_only so the node
// can keep the minute-scale window state out of the persistent SSD pool.
static bool store_tiered(const std::string & key, const std::vector<uint8_t> & blob,
                         const chunk_meta & meta, const char * tier,
                         int ttl_override = 0) {
    if (!g_cfg.enabled || !export_allowed()) {
        return false;
    }
    const bool window = strcmp(tier, "window") == 0;
    nlohmann::json m = {
        {"v",           3},
        {"group",       window ? "recr" : "attn"},
        {"kind",        window ? "window" : "chunked"},
        {"tier",        tier},
        {"block",       meta.block},
        {"pos0",        meta.pos0},
        {"pos1",        meta.pos1},
        {"tokens",      meta.n_tokens},
        {"dtype",       g_cfg.cache_type_k + "/" + g_cfg.cache_type_v},
        {"arch",        g_cfg.arch},
    };
    if (window) {
        // Replay checkpoints outlive the short-lived final window state: they are
        // the only way to rebuild a recurrent cell after a session gap. Default
        // stays window_ttl (backward compatible); callers may extend it.
        m["ttl_seconds"] = ttl_override > 0 ? ttl_override : g_cfg.window_ttl;
        m["ram_only"]    = g_cfg.window_ram_only;
    }
    httplib::Headers headers = {
        {"X-KVOF-Meta", m.dump()},
        {"X-KVOF-SHA256", sha256_hex(blob.data(), blob.size())},
        {"X-KVOF-Compress", window ? "none" : "auto"},
    };
    std::lock_guard<std::mutex> lock(g_cli_mutex);
    auto res = client().Put(("/v1/chunks/" + key).c_str(), headers,
                            (const char *) blob.data(), blob.size(), "application/octet-stream");
    return put_ok(key, res);
}

bool store_chunk(const std::string & key, const std::vector<uint8_t> & blob,
                 const chunk_meta & meta) {
    if (!g_cfg.enabled || !export_allowed()) {
        return false;
    }
    if (g_cfg.m == mode::tiered) {
        return store_tiered(key, blob, meta, "global");
    }

    // v2 descriptor. The node stores it verbatim and reports per-group stats, so a
    // cache that "hits" can always be traced back to which object class it was.
    nlohmann::json m = {
        {"v",      2},
        {"group",  g_cfg.group},
        {"kind",   g_cfg.m == mode::opaque ? "opaque" : "chunked"},
        {"block",  meta.block},
        {"pos0",   meta.pos0},
        {"pos1",   meta.pos1},
        {"tokens", meta.n_tokens},
        {"dtype",  g_cfg.cache_type_k + "/" + g_cfg.cache_type_v},
        {"arch",   g_cfg.arch},
    };

    httplib::Headers headers = {
        {"X-KVOF-Meta", m.dump()},
        {"X-KVOF-SHA256", sha256_hex(blob.data(), blob.size())},
        {"X-KVOF-Compress", g_cfg.compress ? "auto" : "none"},
    };

    std::lock_guard<std::mutex> lock(g_cli_mutex);
    auto res = client().Put(("/v1/chunks/" + key).c_str(), headers,
                            (const char *) blob.data(), blob.size(), "application/octet-stream");
    return put_ok(key, res);
}

bool store_window(const std::string & key, const std::vector<uint8_t> & blob,
                  const chunk_meta & meta, int ttl_seconds) {
    return store_tiered(key, blob, meta, "window", ttl_seconds);
}

void store_chunk_async(const std::string & key, std::vector<uint8_t> && blob,
                       const chunk_meta & meta) {
    if (!g_cfg.enabled) {
        return;
    }
    if (!g_cfg.async_store) {
        const int64_t t0 = ggml_time_us();
        const bool ok = store_chunk(key, blob, meta);
        std::lock_guard<std::mutex> lock(g_counters_mutex);
        if (ok) {
            g_counters.store_ok++;
            g_counters.store_ms += (uint64_t) ((ggml_time_us() - t0) / 1000);
        } else {
            g_counters.store_failed++;
        }
        return;
    }

    store_worker_start();
    {
        std::lock_guard<std::mutex> lock(g_aq.m);
        if (g_aq.q.size() >= ASYNC_QUEUE_MAX) {
            std::lock_guard<std::mutex> cl(g_counters_mutex);
            g_counters.store_dropped++;
            fprintf(stderr, "kv offload: store queue full, dropping chunk %s (will be re-exported)\n",
                    key.substr(0, 12).c_str());
            return;
        }
        g_aq.q.push_back({key, std::move(blob), meta});
        {
            std::lock_guard<std::mutex> cl(g_counters_mutex);
            g_counters.store_enqueued++;
        }
    }
    g_aq.cv.notify_one();
}

counters get_counters() {
    std::lock_guard<std::mutex> lock(g_counters_mutex);
    return g_counters;
}

// ------------------------------------------------------------------ fetch pipeline

struct fetch_pipeline::impl {
    std::vector<std::string> keys;
    int from = 0;
    int to   = 0;
    int workers = 1;

    std::vector<std::thread> ths;
    std::mutex m;
    std::condition_variable cv;
    std::map<int, std::vector<uint8_t>> ready; // idx -> blob (bounded)
    int  failed = -1;   // first failed index
    bool stop   = false;
    std::atomic<int> cursor { 0 };  // shared work cursor for the parallel fetcher
    int  n_done = 0;                // workers that have exited (get() fallback)

    static constexpr int DEPTH = 2;   // serial pipeline depth
    int depth_max() const { return workers > 1 ? std::max(workers * 3, 8) : DEPTH; }

    // serial producer: one connection, at most DEPTH blobs buffered
    void run() {
        for (int i = from; i < to && !stop; i++) {
            // wait until the consumer drains below the pipeline depth
            {
                std::unique_lock<std::mutex> lock(m);
                cv.wait(lock, [this] {
                    return stop || failed >= 0 || (int) ready.size() < DEPTH;
                });
            }
            if (stop || failed >= 0) {
                return;
            }

            std::vector<uint8_t> blob;
            if (!fetch_chunk(keys[i], blob)) {
                std::lock_guard<std::mutex> lock(m);
                failed = i;
                cv.notify_all();
                return;
            }
            {
                std::lock_guard<std::mutex> lock(m);
                ready.emplace(i, std::move(blob));
            }
            cv.notify_all();
        }
    }

    // parallel producer: N workers, each with its own connection, pulling from
    // a shared cursor. The consumer still imports in order, so restore order
    // (and therefore correctness) is unchanged — only the fetch wall time moves.
    void run_parallel() {
        cursor.store(from);
        const int dmax = depth_max();
        for (int w = 0; w < workers; w++) {
            ths.emplace_back([this, dmax] {
                for (;;) {
                    const int i = cursor.fetch_add(1);
                    if (i >= to) {
                        break;
                    }
                    {
                        std::unique_lock<std::mutex> lock(m);
                        cv.wait(lock, [this, dmax] {
                            return stop || failed >= 0 || (int) ready.size() < dmax;
                        });
                        if (stop || (failed >= 0 && failed <= i)) {
                            break;
                        }
                    }

                    std::vector<uint8_t> blob;
                    if (!fetch_chunk_par(keys[i], blob)) {
                        std::lock_guard<std::mutex> lock(m);
                        if (failed < 0 || i < failed) {
                            failed = i;
                        }
                        cv.notify_all();
                        break;
                    }
                    {
                        std::lock_guard<std::mutex> lock(m);
                        ready.emplace(i, std::move(blob));
                    }
                    cv.notify_all();
                }
                // a worker that exits must never leave the consumer waiting forever
                {
                    std::lock_guard<std::mutex> lock(m);
                    n_done++;
                }
                cv.notify_all();
            });
        }
    }
};

fetch_pipeline::fetch_pipeline(const std::vector<std::string> & keys, int from, int to) {
    p = new impl;
    p->keys = keys;
    p->from = from;
    p->to   = to;
    p->workers = std::max(1, g_cfg.fetch_workers);
    if (g_cfg.prefetch && from < to) {
        if (p->workers > 1) {
            p->run_parallel();
        } else {
            p->ths.emplace_back([ip = p] { ip->run(); });
        }
    } else {
        p->to = from; // pass-through mode: get() fetches synchronously
    }
}

fetch_pipeline::~fetch_pipeline() {
    if (p == nullptr) {
        return;
    }
    stop();
    delete p;
    p = nullptr;
}

void fetch_pipeline::stop() {
    if (p == nullptr) {
        return;
    }
    {
        std::lock_guard<std::mutex> lock(p->m);
        p->stop = true;
    }
    p->cv.notify_all();
    for (auto & t : p->ths) {
        if (t.joinable()) {
            t.join();
        }
    }
    p->ths.clear();
}
bool fetch_pipeline::get(int idx, std::vector<uint8_t> & out) {
    if (p->from >= p->to) {
        // pass-through mode (prefetch disabled)
        if (idx < p->from || idx >= (int) p->keys.size()) {
            return false;
        }
        return fetch_chunk(p->keys[idx], out);
    }
    std::unique_lock<std::mutex> lock(p->m);
    p->cv.wait(lock, [&] {
        return p->ready.count(idx) || (p->failed >= 0 && p->failed <= idx)
               || p->stop || (p->workers > 1 && p->n_done >= p->workers);
    });
    auto it = p->ready.find(idx);
    if (it == p->ready.end()) {
        return false;
    }
    out = std::move(it->second);
    p->ready.erase(it);
    lock.unlock();
    p->cv.notify_all(); // wake the producer if it hit the depth limit
    return true;
}

} // namespace kvo
