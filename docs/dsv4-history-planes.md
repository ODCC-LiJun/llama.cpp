# 历史平面导出与有界回滚（recurrent / DSV4 轨迹）

状态：合并分支 `kv-offload-v2`（v3.2.2 合并 `kvof/dsv4-hist`，解除 v3.1.5 的
`--rs-snapshots` 导出禁令）。实现文件：`src/llama-memory-recurrent.*`、
`src/llama-kv-cache-dsv4.*`、`src/models/delta-net-base.cpp`、
`ggml/src/ggml-cuda/ggml-cuda.cu`、`tools/server/server-context.cpp`、
`tools/server/kvoffload.*`。

验证环境：
- 单元测试：1.25（CUDA，RTX 4090 D 48G，Linux）`test-llama-context --models ... -j 4`
  → **137 passed, 0 failed**；本机 CPU → 135 passed, 2 skipped, 0 failed。
- 端到端夹具：`micro-qwen4exp-bpe.gguf`（hybrid：attention + recurrent）。
- 真实模型：`Qwen4-35B-A3B-Q4_K_M.gguf`（`qwen4exp`，CUDA MMA 路径）。

---

## 0. 结论

| 能力 | 状态 | 证据 |
| --- | --- | --- |
| 把 (1+N) 个历史平面写进 seq state blob | 已实现 | `RSPL` / `DSPL` trailer，§2.2 |
| 跨进程导出全部**有效**平面 + 当前平面 | 已实测 | 母线 micro 导 3/8 平面（Qwen4 导 3/8），§5 |
| 回滚深度 ≤ 有效平面深度时别名命中，只重放尾部 | 已实测 | C 命中 1283 → 重放 3 token；Qwen4 命中 1289 → 重放 1 token |
| 回滚深度 > 有效平面深度 | 不写别名，安全退化 | B（delta 6 > 3）走 tiered window 恢复 1280，重放 6；无陈旧平面被读 |
| 零重放（0 token） | **做不到** | §6.1：下界是 n−L，恢复只能落在导出时写过的平面上 |

一句话：**历史平面可以导、可以恢复、可以跨进程；但只有导出那一批 ubatch 实际算出的
平面是有效的（valid depth）。别名只写到有效深度，更深的回退交给 tiered 有界重放，
绝不会读到未初始化/陈旧的平面。**

---

## 1. 背景

KVOF v3 的三条既有路径在 DSV4/DSA 类架构上不成立（`seq_cp` 不支持任意区间、
per-seq stream、state 读取是 replace 语义），因此 v3.1.4 起对它们使用 **direct opaque**：
DONE_PROMPT 时 `state_get(slot.id, flags=0)` 导出整段状态，恢复时
`state_set(slot.id, "whole", blob)`。代价是只认导出时的长度，prompt 多一个 token 就整段作废。

`--rs-snapshots N` 让上下文（recurrent 子缓存 / dsv4 压缩态）保留 `(1+N)` 份平面：
平面 d 是"末尾往前 d 个 token"的状态。v3.1.5 曾因"平面号不在 blob 里、blob 只带平面 0"
而拒绝 `--rs-snapshots > 0` 的导出；v3.2.0 把平面写进 blob 后解除了该限制。

---

## 2. 数据结构

### 2.1 上下文内的 (1+N) 平面与有效深度

**recurrent 子缓存**（`src/llama-memory-recurrent.h/.cpp`）

- 每个 seq 一个 tail cell；R/P/S 三组张量第 2 维是平面，布局 `(1 + n_rs_seq)`：
  `plane_off = p*size + src_row`。
- plane 0 是当前状态；plane d 是末尾往前 d 个 token 的状态。
- 每个 seq 记录：
  - `rs_idx[seq]`：待消费的回滚平面号（单次使用：`state_read` 置 0，下一个 ubatch 的
    `s_copy` / `reset_rs_idx_for_ubatches` 消费后也归 0）；
  - `rs_valid[seq]`：最近一个 ubatch 实际写入的平面数（有效深度）。
- 有效深度公式（`note_ubatch`）：
  ```
  K = n_rs_seq + 1
  valid = (1 <= m <= K) ? m - 1 : 0        // m = 本 ubatch 中该 seq 的 token 数
  seq_rs_planes(seq) = (rs_valid[seq] > rs_idx[seq])
                       ? min(n_rs_seq, rs_valid[seq] - rs_idx[seq]) : 0
  ```
- 为什么不是 `m-1` 无条件成立：`ggml_gated_delta_net` 的快照契约（`ggml/include/ggml.h`）
  只保证 `m <= K` 时写满 slot 0..m-1；`m > K` 时只保证 slot 0，chunked/MMA 后端
  不写 slot 1..K-1。实现里 `src/models/delta-net-base.cpp::build_recurrent_attn` 与
  `ggml/src/ggml-cuda/ggml-cuda.cu::ggml_cuda_try_gdn_cache_fusion` 都按
  `n_written = m > K ? 1 : min(m, K)` 做 scatter，避免把未初始化 slot 搬进 cache。

**DSV4 压缩态**（`src/llama-kv-cache-dsv4.h/.cpp`）

- `llama_dsv4_comp_state` 的张量第 3 维为 `n_stream*(1+n_rs_seq)`，plane p 的 stream
  索引是 `p*n_stream + s0 + s`。
- 同样维护 `rs_idx` / `rs_valid`；`note_ubatch` 累加每 seq token 数后
  `rs_valid[seq] = min(n_rs_seq, n_tok[seq])`（DSV4 平面 m 就是"处理到第 m 个 token"的
  边界态，有效深度即 `min(N, m)`）。
- `seq_rm` 局部回滚守卫：`rollback > seq_rs_planes(seq)` 或 `rs_idx[seq] != 0` 时返回 false。

**公开查询 API**：`llama_memory_seq_rs_planes(ctx, seq)`（`include/llama.h`，
`src/llama-context.cpp`）。对 hybrid / hybrid_iswa 的 recurrent 子缓存返回其有效回滚深度；
对 native `llama_kv_cache_dsv4` 返回压缩态有效深度（`min(n_rs_seq, m) - pending base`）；
纯 paged 缓存（dense/SWA）或未开 `--rs-snapshots` 返回 0。native dsv4 仍不写别名（见 §6.4），
该返回值用于 spec 回滚守卫等直接 API 调用者。

### 2.2 blob 布局

在原有 opaque blob 之后**追加**两段 trailer；`n_rs_seq == 0` 时不写任何字节，
默认配置的 blob 与旧格式字节一致、旧 blob 仍可恢复。

```
+----------------------------------------+
| 既有 opaque 数据（layer / stream ...） |
+----------------------------------------+
| 'RSPL' | ver | n_planes | n_rows       |   recurrent 平面 trailer
|   p=1..n_planes: 每层 r_type,r_row,r[p]; s_type,s_row,s[p] |
+----------------------------------------+
| 'DSPL' | ver | n_planes | ns          |   DSV4 压缩态平面 trailer
|   p=1..n_planes: 每层 il, kv[p], score[p] |
+----------------------------------------+
```

- `RSPL = 0x4C505352` v2（`llama-memory-recurrent.cpp`）：`state_write_planes` 导出
  `n_planes = seq_rs_planes(seq)`（而不是无条件 `n_rs_seq`），只写有效平面。写入顺序是
  每个平面 p 先写全部层的 R 行（`r_type,r_row,r[p]`；若该层有 P 则只有 `p_row,p[row]`，
  无 type），再写全部层的 S 行（`s_type,s_row,s[p]`）。
- `DSPL = 0x4C505344` v2（`llama-kv-cache-dsv4.cpp`）：头部第三字段是实际携带的
  `n_planes`（`<= n_rs_seq`），随后是 `ns`；读取端要求 `n_planes <= n_rs_seq` 且
  `ns` 一致。`seq_id < 0`（整缓存）时 `n_planes` 对有 cell 的 seq 取最小值（全空为 0）。
- 两者 version 均从 v1 升到 v2：v1 写入端会打包未写满的槽位（duplicate/stale 行），
  v2 读取端直接拒绝 v1 blob（干净失败 → 全量重算），避免回滚进垃圾平面。
- `state_read_planes` 返回实际读到的 `n_planes`；`n_planes > n_rs_seq` 抛异常（干净失败）。
- `state_read` 成功后 `set_rs_idx(seq, 0); rs_valid[seq] = n_valid`；异常时 `state_clear`
  后 rethrow。DSV4 `state_read` 也捕获异常并清空本次可能触碰的 raw/压缩行与状态后 rethrow。

### 2.3 别名对象（短前缀指针）

`tools/server/kvoffload.h/.cpp`，`KVOA = 0x414F564B` v1，固定 80 字节：

```
offset 0  : magic 'KVOA'
offset 4  : version = 1
offset 8  : plane d（回滚 token 数）
offset 12 : n_parent（父 blob 的 token 数）
offset 16 : 64 字节 hex 父键
```

- 别名键 = `sha256("kvof-alias-v1|" + 前缀链哈希)`，带域分离，不与同长度整段对象冲突。
- 语义：`alias[L] = { parent: blob@(L+d), plane: d }`，即"父 blob 的平面 d 就是
  tokens[0, L) 的状态"。

---

## 3. 导出流程

入口：`tools/server/server-context.cpp::kvo_store_whole_and_aliases`。

1. 计算有效深度：
   `valid_d = (rs_snapshots > 0 && has_recurrent) ? min(N, llama_memory_seq_rs_planes(ctx_tgt, slot.id)) : 0`。
2. 父 blob 同步落库（若随后要写别名，即使 `async_store` 开着也强制同步，保证顺序）。
3. 仅当 `valid_d > 0`：对 `d = 1..valid_d` 写别名（前缀长度 `n - d`，要求 `>= chunk_size`），
   日志：`exported N history-plane aliases for prefixes n-N..n-1 (valid planes V/R)`。
   比 `valid_d` 更深的平面不在别名里。

两条调用路径：

- `kvo_export_opaque_direct`：`opaque_direct` 架构（native dsv4/dsa 等；qwen4exp 已改走
  tiered）在 DONE_PROMPT 时整段导出（native dsv4 的 `has_recurrent == false` → `valid_d = 0`，
  只写父 blob，无别名）。
- `kvo_export_history_tiered`：tiered 路径的 hybrid 模型（`history_planes_active()` =
  `enabled && rs_snapshots > 0 && has_recurrent && n_swa_model == 0`）在 prompt 边界导出
  whole + 别名；tiered 的 attn chunk / window 对象照常写（`kvo_export_tiered_attn_chunks`
  / `kvo_export_tiered_window`）。
- SWA hybrid 被排除：v3.1.5 实测 SWA alive-cell 布局取决于导出 prompt，whole-state
  恢复会复现导出侧布局而非 fresh baseline 的布局。

---

## 4. 恢复流程

### 4.1 opaque / direct 路径（`kvo_restore_opaque`）

1. `lookup_any(probes, L)` 找整段对象；`lookup_alias(probes, N, alias_len, ref)` 找别名
   （仅 `opaque_direct && rs_snapshots > 0 && has_recurrent`；legacy whole-prefix opaque
   不写别名也不查别名），取更长者。
2. `fetch_chunk(parent_key)` + `state_set(slot.ctx_tgt, slot.id, "whole", blob)`。
3. 别名路径：`seq_rm(slot.id, L, -1)` → `rs_idx` 置为 d，下一个 ubatch 把平面 d 搬成当前平面。

### 4.2 tiered hybrid 路径（`kvo_restore_history_plane`，在 `kvo_restore_tiered` 之前）

1. 同样的 whole / alias 查找，取更长者。
2. `state_set` 后，若是别名：
   ```
   avail  = llama_memory_seq_rs_planes(slot.ctx_tgt, slot.id);
   rolled = alias.plane <= (int) avail && llama_memory_seq_rm(mem, slot.id, L, -1);
   ```
   失败时日志 `history-plane rollback to %d refused (%d valid planes in blob), recomputing`
   清空 seq 并返回 0：`kvo_restore_prefix` 对 `hr >= 0` 直接返回，因此是**全量重算**
   （不会继续尝试 tiered restore）。fetch 失败时内存尚未修改，返回 -1 交给
   tiered restore / 原 in-process 前缀处理。
3. 校验 `pos_max + 1 == L`，然后把 `slot.prompt` 截断到 L，只 prefill 尾部 `tokens[L, n)`。

失败/异常路径：

- 回滚被拒 / 平面数不符 / blob 损坏 → 清空该 seq 并重算，不 ABORT；
- `--rs-snapshots 0` 读到带 trailer 的 blob 或不带 trailer 的配置不符 → 干净失败。

---

## 5. 实测数据

### 5.1 1.25 CUDA，micro-qwen4exp-bpe（`tests/kvof/dsv4-history-planes.py`）

`base = PARA*4 + "X"*48 = 1280` token；A = base + `"答："`（1286），
A2 = A + `"17"`（1288），B = base + `"问："`（1286，LCP(A,B)=1280，delta 6），
C = base + `"答。"`（1286，LCP(A,C)=1283，delta 3）。`--rs-snapshots 8`，chunk 256。

| 场景 | 命中 / 日志 | 恢复位置 | 重放 prompt_n | 参考匹配 |
| --- | --- | --- | --- | --- |
| 导出 A（尾批 m=4） | `exported 3 history-plane aliases for prefixes 1283..1285 (valid planes 3/8)` | — | — | — |
| 整块 A2 | whole hit at 1286 | 1286 | 2 | `dlogp_max = 0.0` match |
| C（delta 3 = 有效深度） | `alias hit at 1283/1286 (parent 1286, rollback 3)` | 1283 | 3 | `dlogp_max = 0.0` match（对照冷 prefill C） |
| B（delta 6 > 有效深度） | 无别名，无 rollback refused；tiered restore 到 1280 | 1280 | 6 | `dlogp_max = 0.0` match（同形冷 prefill B） |
| 损坏 blob / `--rs-snapshots 0` 对照 | 干净失败 / 重算 | — | — | identical |

**关键点**：B 不读任何陈旧平面——别名只写到有效深度 3，delta 6 的别名根本不存在；
恢复走 tiered window 回退到 1280，与冷 prefill B 逐 logprob 一致。

### 5.2 1.25 CUDA，Qwen4-35B-A3B-Q4_K_M（`tests/kvof/qwen4-rs-snapshots.py`）

`--kv-unified -np 2 --rs-snapshots 8 --ngl 999 --kv-chunk-size 256 --kv-replay-tokens 256`；
`base = PARA*18 + "X"*448 = 1280`，prompt = 1290。导出 1290 token 283.9 MiB（2.49 s）。

- A = base + `"答：12345678"`（1290），尾批 m=4 → `valid planes 3/8`，
  别名 `1287..1289`。导出 1290 token 283.9 MiB。
- C = base + `"答：12345679"`（1290，LCP=1289，delta 1）：
  `history-plane alias hit at 1289/1290 (parent 1290, rollback 1, in-process n_past = 0)`，
  `prompt_n = 1`；与同形 split 参考 `dlogp_max = 0.084`（tolerance 1.0）。
- B = base + `"问：87654321"`（1290，LCP=1280，delta 10）：
  无别名、无 rollback refused，`tiered hit window=1280 attn=1280 -> restore 1280`，
  `prompt_n = 10`；与同形 split 参考 `dlogp_max = 0.566`（verdict `diverge`，形状噪声，
  同 top1 17044；参考本身就是 split prefill，避免单发全量 prefill 的形状假阳性）。

### 5.3 单测（`tests/llama-context/cases-rs.cpp`）

- 新增 `rollback-depth`（13 模型组）：
  - 单个 K-token ubatch 后用 1-token ubatch 推进到 `pos_max = K`，回滚超过
    `valid_after(1)` 被拒且 `pos_max` 不变；
  - 再解 3-token ubatch，超过 `valid_after(3)` 的回滚被拒；`get_seq_state`/
    `set_seq_state` 到新 ctx 后越界回滚同样被拒；
  - 随后回滚 2 个 token 成功，两 ctx 逐 token 重放比较 nmse ≤ 0；
  - 另设专项断言：recurrent 在单个 `m = K+1 > K` 的 ubatch 后任何部分回滚都被拒
    （MMA/chunked 快照契约）；dsv4 在 3-token ubatch 后 `min(N, 3) = 3` 深度可回滚
    （与 recurrent 的 m-1 契约区分）。
  - 有效深度按 arch 区分：`deepseek4`/`deepseek41`（dsv4）为 `min(N, m)`；
    其余（hybrid recurrent）为 `m-1`（m ≤ K 时）。
- 1.25 全量：`test-llama-context --models build-cuda/tests/test-models -j 4`
  → **137 passed, 0 failed**（含 `rollback-depth 13`、`rollback-after-restore 13`、
  `rollback 13`、`replay 13`、`shared 20`）。
- 本地 CPU：135 passed, 2 skipped, 0 failed。
- 1.25 GPU 单模型（`-ngl 999 qwen4exp-moe.gguf`）：`rollback-depth`、
  `rollback-after-restore` PASS。

---

## 6. 边界

### 6.1 零重放不可能

状态是"某个确定长度的快照"。恢复只能落在导出时的长度 L（整段）或 L+d 的平面 d 上，
目标长度 n > L 时尾部 n−L 必须重放。`n == L` 时 server 的 `pos_min_thold` 门控会
`do_reset` 触发全量重算（纯策略门控，未改动）。

### 6.2 回退深度受 `--rs-snapshots N` 与尾批大小双重限制

最大名义深度 N 在上下文创建时固定；实际有效深度是导出批的 `min(N, m-1)`（recurrent）
或 `min(N, m)`（dsv4）。`--rs-snapshots` 越大，blob 内平面越多（放大 ≈ 1 + N × 平面占比）。
上下文会把 `n_batch`/`n_ubatch` 抬到至少 `N+2`（`split_equal` 要求
`n_ubatch > n_keep_tail = N+1`），显式过小的 `-ub` 不会把它压回去；若 `n_ctx` 本身不足以
容纳该裕量，上下文创建时会把 `n_rs_seq` 钳到 `n_ubatch-2` 并打警告，而不是在首个 batch
断言崩溃。N 没有上限校验，额外内存约为 `N` 份平面状态。
深度不够的请求不会出错：别名缺省，退化到 tiered window / 全量重算。

### 6.3 CUDA MMA 路径的快照契约

`ggml_gated_delta_net` 在 `m > K` 时只保证 slot 0 有效；旧实现把 `gdn_out` 的
`min(m, K)` 行 scatter 进 cache，MMA 后端下会把未写的 slot 搬进 cache（garbage）。
现已在 graph builder（`src/models/delta-net-base.cpp`）与五个融合后端
（CUDA / Metal / SYCL / WebGPU / Hexagon，均在 `m > K` 时收成只写 1 行）统一为保守
`n_written`，并有 `rollback-depth` 单测兜底。CPU/Vulkan/OpenCL/ARM 等非融合路径本身写满
`min(m, K)` 行，语义不受影响。

### 6.4 native DSV4 / DSA 架构不写别名

`llama_memory_has_recurrent()` 只对 `hybrid` / `hybrid_iswa` 为真；native
`llama_kv_cache_dsv4`（deepseek4 / deepseek41）为假，因此：
- `history_planes_active()` 为假 → 不走 `kvo_export_history_tiered`；
- `valid_d = 0` → `kvo_store_whole_and_aliases` 只写整段 blob（含 `DSPL` trailer），不写别名；
- 恢复只能整段命中。
`llama_kv_cache_dsv4` 内的 `rs_valid`/平面/`seq_rm` 守卫仍保留，`llama_memory_seq_rs_planes`
也返回 dsv4 的有效平面深度（供 spec 回滚守卫使用），并为将来开放 dsv4 别名提供安全前置
（压缩 KV 行按 ratio 分块的过期块限制仍存在）。
同样，legacy whole-prefix opaque 路径（`kvo_export_opaque`，非 direct）不写别名；
别名的写端只在 tiered hybrid 与 opaque_direct 的 `kvo_store_whole_and_aliases`。
`--rs-snapshots` 没有上限校验：每个 seq 额外占用 `N` 份平面内存（recurrent/dsv4 状态），
且 `large N` 会按 `(1+N)` 放大 blob；超出可用内存会在上下文创建/分配时失败。
ctx 同时负责把 `n_batch/n_ubatch` 抬到 `N+2`（上限为 `n_ctx`）；两者装不下时自动把
`n_rs_seq` 钳到 `n_ubatch-2` 并告警。

### 6.5 hybrid + unified 的 scratch 序列

v3.1.5 的 `failed to remove sequence 4` 根因（unified 下 scratch seq 越界）已在
`server-context.cpp` 修复：`kvo_scratch_is_slot = llama_memory_has_recurrent(ctx_tgt)` 为真且
`kv_unified && n_parallel >= 2` 时把**最后一个 slot 序列**留作 scratch
（`reserved_seq = n_parallel - 1`），不增加 `n_seq_max`/`size_swa`。1.25 上 `--kv-unified -np 2` 的 Qwen4 实测正常。

### 6.6 测试覆盖

- `tests/llama-context/cases-rs.cpp`：`rollback-depth`、`rollback-after-restore`、
  `rollback`、`replay`、`shared`。
- `tests/kvof/dsv4-history-planes.py`：整块命中 / 有效深度别名命中（C） / 过深回退（B）/
  损坏 blob / `--rs-snapshots 0` 对照。
- `tests/kvof/qwen4-rs-snapshots.py`：真实 Qwen4-35B-A3B，CUDA MMA，tiered hybrid。

---

## 7. 复现

```bash
# micro 夹具（4 场景）
python tests/kvof/dsv4-history-planes.py \
    --server build-cuda/bin/llama-server \
    --model /mnt/datavol/kvoff/merged-2026-12-16/models/micro-qwen4exp-bpe.gguf \
    --store-script ../suite/store/kvoffload/server.py \
    --out /tmp/dsv4.json

# 真实 Qwen4-35B-A3B（CUDA MMA, tiered hybrid）
python tests/kvof/qwen4-rs-snapshots.py \
    --server build-cuda/bin/llama-server \
    --model /mnt/datavol/.lmstudio/models/lmstudio-community/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-Q4_K_M.gguf \
    --store-script ../suite/store/kvoffload/server.py \
    --chunk 256 --rs-snapshots 8 --ngl 999 --threads 12 \
    --log-dir /tmp/qwen4-rs-snapshots --out /tmp/qwen4-rs.json
```

关键日志（1.25 实跑原文）：

```
kv offload: exported 3 history-plane aliases for prefixes 1283..1285 (valid planes 3/8)
kv offload: history-plane alias hit at 1283/1286 tokens (parent 1286, rollback 3, in-process n_past = 0)
kv offload: restored 1283 tokens from one whole-prefix state (19.7 MiB), memory seq_pos_max = 1282
```
