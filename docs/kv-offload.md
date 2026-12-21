# KV Cache Offload

`llama-server` can store the KV cache of a finished prompt on an external storage node and
restore it in a later session, process, backend or machine. A restored prefix is not
re-evaluated, so the prefill cost of a long system prompt is paid once instead of once per
session.

The storage node is a plain HTTP key/value service that treats every object as opaque bytes;
all model semantics (prefix chunking, state encoding, dtype) live in the client. Any service
implementing the endpoints below works; a reference Python implementation lives in the
`kv-offload-suite` repository (`store/kvoffload/server.py`).

## Usage

```bash
llama-server -m model.gguf -c 8192 \
    --kv-offload http://127.0.0.1:17801 \
    --kv-chunk-size 256 \
    --kv-arch-policy auto
```

| option | default | description |
|---|---|---|
| `--kv-offload URL` | — | storage node base URL, empty = disabled (`-kvo`/`-nkvo` are the unrelated `offload_kqv` flag) |
| `--kv-chunk-size N` | 256 | tokens per chunk (also the replay unit) |
| `--kv-arch-policy P` | `auto` | `auto`, `chunked`, `opaque`, `tiered` or `off` |
| `--kv-offload-sync-store` | off | upload inline instead of in the background (A/B benchmarking) |
| `--kv-offload-no-prefetch` | off | disable overlapping fetch with import (A/B benchmarking) |
| `--kv-fetch-workers N` | 4 | parallel fetch connections during restore, 1..64 (1 = legacy single-connection, depth-2 serial pipeline) |
| `--kv-fetch-batch N` | 8 | max chunks per `POST /v1/chunks/batch` round trip, 1..64 (1 = one GET per chunk). Batches are balanced across the `--kv-fetch-workers` connections; only used when prefetch is on, `--kv-fetch-workers > 1` and `--kv-offload-xdtype` is off |
| `--kv-store-workers N` | 4 | parallel upload connections for exported chunks, 1..64 (also the number of background upload threads when async store is on; 1 = previous single worker) |
| `--kv-offload-xdtype` | off | dtype-agnostic pool: ask the node to transcode on fetch |
| `--kv-window-ttl N` | 180 | seconds before a tiered recurrent/window state expires |
| `--kv-replay-tokens N` | 256 | tokens replayed on a tiered window miss (0 = no replay) |
| `--kv-snapshots N` | 4 | tiered mode: window snapshots at the last N chunk boundaries (0..64) |
| `--rs-snapshots N` | 0 | recurrent rollback planes per sequence; `N > 0` exports history planes + aliases |

When recurrence is present and `--kv-unified` is on, the **last slot's sequence** is reserved
as the scratch sequence (the server does not bump `n_seq_max`, so `size_swa` is unchanged).
This requires `n_parallel >= 2`: with `-np 1` there is no free slot sequence to reserve and
non-direct offload initialization is refused (exit with an explicit message).

## Object keys

Keys are derived from the token ids, so equal prefixes share keys without any registration:

```
h_0 = SHA256(fp || token_0)
h_i = SHA256(fp || h_{i-1} || token_i)
key = hex(h_i)          // covers tokens [0, i+1)
```

`fp` is a 32-byte fingerprint over the model (arch, layer/head/embd/vocab counts, rope scale,
file size, effective SWA window / geometry, nextn layers, recurrent flag), the KV cache
type, plus domain markers for `opaque` mode and for `--rs-snapshots > 0` blobs (whose plane
trailer cannot be parsed by an rs=0 context or vice versa). Changing any of them invalidates
the whole prefix tree instead of silently restoring a blob that `state_read_data()` would
reject. Rotation block sizes are not part of the key; cross-dtype fetches pass them as
query parameters and a mismatch is rejected by the store/reader.

## Modes

`chunked` — models whose layers all use paged attention. One object per `N`-token chunk;
restore copies each chunk's cells into its position range. The cache can be truncated at any
chunk boundary.

`tiered` — v3: recurrent (linear-attention) hybrids. Attention KV is stored per chunk
(`|tiered-attn`, long-lived "global"); the recurrent/SWA window state is stored per prefix
(`|tiered-recr`, `--kv-window-ttl`, RAM only). Both must hit at the same position for a
restore to land; a window miss is repaired by bounded replay of up to
`--kv-replay-tokens` tokens from the previous chunk boundary.

`opaque` — whole-prefix object. The direct variant is used automatically for architectures
that reject partial `seq_cp` (native deepseek4/deepseek41, DSA):
`state_get` at DONE_PROMPT / `state_set` on restore, no scratch copy. Pure recurrent
architectures (Mamba/RWKV) are also routed to opaque (non-direct whole-prefix copy).
Position-exact by construction, granularity one prompt. Forcing `--kv-arch-policy opaque`
on a recurrent hybrid selects the legacy whole-prefix path (local `seq_cp` through the
scratch sequence at the end of generation); it does not write history-plane aliases.

`--kv-arch-policy auto` picks between them: `partial_seq_cp`-unsafe architectures →
`opaque` (direct); models with recurrent layers → `tiered`; paged attention → `chunked`.
`llama_memory_seq_rs_planes()` reports the per-sequence valid rollback depth of the hybrid
recurrent sub-cache or native dsv4 compressed state (0 for paged-only caches / without
`--rs-snapshots`).
Forcing `chunked` on a recurrent model is refused rather than silently degrading, because the
failure mode (a hit with no speedup) is harder to diagnose than an error.

### History planes (`--rs-snapshots N`)

With `--rs-snapshots N > 0` the context keeps `(1+N)` snapshot planes per sequence (plane d
= state d tokens before the tail). Whole-state blobs carry the **valid** planes (the ones
the exporting ubatch actually computed) in an `RSPL` (recurrent) / `DSPL` (dsv4 compressed
state) trailer appended after the opaque payload, and the client writes up to that many
80-byte `KVOA` alias objects pointing at the parent blob plus a plane index. A restore that
matches an alias rewinds with `seq_rm(L, -1)` and replays only the suffix; a rollback deeper
than the valid planes in the blob is refused and recomputes. Aliases are written for tiered
hybrid contexts (`has_recurrent`, non-SWA) and direct-opaque exports; the legacy whole-prefix
opaque path, native `llama_kv_cache_dsv4` and SWA hybrids keep whole objects without
aliases. Without the option the blob is byte-compatible with the old format. See
`docs/dsv4-history-planes.md`. Memory grows with `N` (`(1+N)` planes per sequence, no
built-in cap), and tiered hybrid exports serialize the whole prompt state per prompt.

## Endpoints

| call | purpose |
|---|---|
| `PUT /v1/chunks/{key}` | store an object; idempotent, `X-KVOF-Meta`/`X-KVOF-SHA256`/`X-KVOF-Compress` headers |
| `GET /v1/chunks/{key}` | fetch an object; `?ctk=&ctv=&nrotk=&nrotv=` asks for a transcode |
| `POST /v1/chunks/batch` | fetch up to 64 native objects as one streamed response (optional; older nodes return 404 and the client falls back to one `GET` per chunk) |
| `POST /v1/lookup` | `{"hashes": [...], "mode": "prefix"\|"any"}` → longest hit |

`POST /v1/chunks/batch` takes `{"keys": ["<hex>", ...]}` and answers `200` with
`Transfer-Encoding: chunked` and `X-KVOF-Batch: 1`. The stream is a sequence of
`K <index> <len> <sha256hex>\n` headers, each followed by exactly `<len>` raw bytes, and
terminated by `E\n`; each frame's SHA-256 covers the bytes actually returned, like `GET`.
A missing key is a clean `404` before the stream starts; malformed requests are `400` and
oversized requests `413`. The client retries per-chunk `GET` when the endpoint is absent
or answers before any frame is delivered, and rejects the whole restore when a frame fails
verification or the stream is truncated.

`mode=prefix` returns the longest consecutive run from index 0 (chunked mode).
`mode=any` returns the largest stored prefix length among the given keys (opaque / alias
mode, where gaps between stored prefixes are normal).

Failures are non-fatal: a lookup timeout is treated as a miss, a failed fetch drops that chunk
and everything after it, and a full upload queue drops objects that the next export pass
re-detects as missing.

## Limitations

- Recurrent models only export at the prompt boundary; every turn writes the whole prefix's
  attention chunks plus a small window state. The benefit grows with model size and falls
  with prefill speed (small models on fast GPUs can be net negative).
- Cross-machine restore is bandwidth-bound: on 1 GbE the transfer costs more than the recompute
  it saves.
- Only the plain text path is covered; multimodal input and speculative decoding
  (`ctx_dft`) bypass the cache.
- The storage node holds raw model state. Run it on a trusted network; this patch does not add
  authentication.
- SHA-256 uses a scalar unrolled core on all builds and an x86 SHA-NI core where the compiler
  supports function target attributes (GCC/Clang on x86-64; MSVC builds stay scalar). Both
  cores pass a known-answer self-test at startup; the model fingerprint and batch-frame
  parser (when batching is active) are also self-tested and disable offload on failure.
- Batch fetch requires prefetch on, `--kv-fetch-workers > 1` and xdtype off; otherwise the
  client logs `batch fetch disabled` and uses one `GET` per chunk. A restart with a different
  batch split is safe: chunk keys are content prefixes, not request identifiers.
