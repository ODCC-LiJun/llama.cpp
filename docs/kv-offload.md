# KV Cache Offload

`llama-server` can store the KV cache of a finished prompt on an external storage node and
restore it in a later session, process, backend or machine. A restored prefix is not
re-evaluated, so the prefill cost of a long system prompt is paid once instead of once per
session.

The storage node is a plain HTTP key/value service that treats every object as opaque bytes;
all model semantics (prefix chunking, state encoding, dtype) live in the client. Any service
implementing the three endpoints below works; a reference Python implementation lives in the
`kv-offload-suite` repository (`store/kvoffload/server.py`).

## Usage

```bash
llama-server -m model.gguf -c 8192 \
    --kv-offload http://127.0.0.1:17801 \
    --kv-chunk-size 256
```

| option | default | description |
|---|---|---|
| `--kv-offload URL` | — | storage node base URL, empty = disabled |
| `--kv-chunk-size N` | 256 | tokens per chunk |
| `--kv-offload-sync-store` | off | upload inline instead of in the background (A/B benchmarking) |
| `--kv-offload-no-prefetch` | off | disable overlapping fetch with import (A/B benchmarking) |
| `--kv-fetch-workers N` | 1 | parallel fetch connections during restore |
| `--kv-offload-xdtype` | off | dtype-agnostic pool: ask the node to transcode on fetch |
| `--kv-arch-policy P` | `auto` | `auto`, `chunked`, `opaque` or `off` |

Enabling offload costs one extra sequence id (`n_parallel` is bumped by one) which is used as
the scratch sequence for range export/import.

## Object keys

Keys are derived from the token ids, so equal prefixes share keys without any registration:

```
h_0 = SHA256(fp || token_0)
h_i = SHA256(fp || h_{i-1} || token_i)
key = hex(h_i)          // covers tokens [0, i+1)
```

`fp` is a 32-byte fingerprint over the model (arch, layer/head/embd/vocab counts, rope scale,
file size) and the KV cache type plus rotation block size. Changing any of them invalidates the
whole prefix tree instead of silently restoring a blob that `state_read_data()` would reject.

## Modes

`chunked` — models whose layers all use paged attention. One object per `N`-token chunk;
restore copies each chunk's cells into its position range. The cache can be truncated at any
chunk boundary.

`opaque` — models with recurrent (linear-attention) layers. Such a layer keeps one state cell
pinned to the end of the sequence, so a per-chunk export would stamp an end-of-sequence state
onto every chunk: the cache hits, the restore succeeds, and the server then re-evaluates the
whole prompt anyway because the restored position lies ahead of the prefix. Instead the whole
prefix `[0, n)` is exported as a single object, which is position-exact by construction.
Granularity degrades from `N` tokens to one prompt.

`--kv-arch-policy auto` picks between them by probing the context
(`llama_memory_has_recurrent`). Forcing `chunked` on a recurrent model is refused rather than
silently degrading, because the failure mode (a hit with no speedup) is harder to diagnose than
an error.

## Endpoints

| call | purpose |
|---|---|
| `PUT /v1/chunks/{key}` | store an object; idempotent, `X-KVOF-Meta`/`X-KVOF-SHA256`/`X-KVOF-Compress` headers |
| `GET /v1/chunks/{key}` | fetch an object; `?ctk=&ctv=&nrotk=&nrotv=` asks for a transcode |
| `POST /v1/lookup` | `{"hashes": [...], "mode": "prefix"\|"any"}` → longest hit |

`mode=prefix` returns the longest consecutive run from index 0 (chunked mode).
`mode=any` returns the largest stored prefix length among the given keys (opaque mode, where
gaps between stored prefixes are normal).

Failures are non-fatal: a lookup timeout is treated as a miss, a failed fetch drops that chunk
and everything after it, and a full upload queue drops objects that the next export pass
re-detects as missing.

## Limitations

- Recurrent models can only be cached per prompt, and every turn writes the whole prefix again.
  The benefit therefore grows with model size (state transfer is roughly constant) and can be
  negative on small models.
- Cross-machine restore is bandwidth-bound: on 1 GbE the transfer costs more than the recompute
  it saves.
- Only the plain text path is covered; multimodal input and speculative decoding
  (`ctx_dft`) bypass the cache.
- The storage node holds raw model state. Run it on a trusted network; this patch does not add
  authentication.
