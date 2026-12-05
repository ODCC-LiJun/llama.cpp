# DSV4 / DSA 类架构：历史平面导出与有界重放回滚

状态：KVOF v3.2.1（`9723d5a` 平面随状态落盘 + `d134e3f` 别名导出与回滚恢复）
构建：`build-dsv4-cpu`，`-DGGML_CUDA=OFF -DHF_ENABLED=OFF -DBUILD_UI=OFF`
验证模型：`E:/models.lmstudio/micro-qwen4exp/micro-qwen4exp-bpe.gguf`（hybrid：attention + recurrent）

---

## 0. 结论

| 能力 | 状态 | 证据 |
| --- | --- | --- |
| 把 (1+N) 个历史平面写进 seq state blob | 可做，已实现 | `RSPL` / `DSPL` trailer，§2.2 |
| 跨进程导出全部平面 + 当前平面 | 可做，已实测 | 8 个平面，`9723d5a` |
| 恢复到"某个历史位置"并只重放尾部 | 可做，已实测 | 别名命中 1013 → 重放 14 token；整块命中 1018 → 重放 2 token |
| 零重放（0 token） | **做不到** | 见 §6.1：下界是 n−L，L 只能是导出时的某个长度 |

一句话：**历史平面可以导、可以恢复、可以跨进程；但"复用"的最小代价是重放 n−L 个尾部 token，实测 2（整块命中）/ 14（别名命中），不是 0。**

---

## 1. 背景：为什么 dsv4/dsa 只能走"整段状态"

KVOF v3 的三条既有路径在 DSV4/DSA 上都不成立：

1. **chunked / tiered**：需要 `seq_cp` 在任意区间上工作。`llama_kv_cache_dsv4::seq_rm` 只支持整段
   （`src/llama-kv-cache-dsv4.cpp:1676`），dsa / hybrid_idx 明确拒绝 partial `seq_cp`
   （`partial_seq_cp_safe == false`）。tiered 的"按 chunk 合并"无法实现。
2. **per-seq stream**：DSV4 强制每个 seq 一个 stream，跨 stream 的拷贝被推迟/禁止，
   逐个 chunk 的 `seq_cp(reserved → slot)` 会写错 stream。
3. **状态读取是 replace 语义**：`state_read` 内部先 `seq_rm(dest, -1, -1)` 再写，
   无法"只导入一段"。

所以唯一可用的是 v3.1.4 的 **direct opaque**：prompt 结束（DONE_PROMPT）时
`state_get(slot.id, flags=0)` 导出整段状态，恢复时 `state_set(slot.id, "whole", blob)`。
代价是它只知道"导出时那个长度"的状态：prompt 只要多一个 token 就整段作废。

`--rs-snapshots N` 改变的就是这一点：它让上下文保留 (1+N) 份平面，其中平面 d 就是
"末尾往前 d 个 token"的状态。历史平面导出/恢复就是把这份信息搬进 blob、搬出 blob。

---

## 2. 数据结构

### 2.1 上下文内的 (1+N) 平面

**recurrent 子缓存**（`src/llama-memory-recurrent.cpp`）

- 每个 seq 一个 tail cell；R/P/S 三组张量的第 2 维是平面，布局为 `(1 + n_rs_seq)`：
  `plane_off = p*size + src_row`（`state_write_planes`，`:889-937`）。
- plane 0 是当前状态；plane d 是最后一个 ubatch 结束位置往前 d 个 token 的状态。
- `seq_rm(seq, p0, -1)` 在 `0 < p0 <= cell.pos` 且 `rollback = cell.pos - p0 + 1 <= n_rs_seq`
  时设置 `rs_idx[seq] = d` 并前移 `cell.pos`（`:198-216`）。这个回滚是**单次使用**的：
  下一次 ubatch 的图把平面 d 搬到当前平面后 `rs_idx` 归零。

**DSV4 压缩态**（`src/llama-kv-cache-dsv4.cpp`）

- `llama_dsv4_comp_state` 的 kv/score 张量是 3 维 `(..., n_stream*(1+n_rs_seq))`，
  plane p 的 stream 索引是 `p*n_stream + s0 + s`。`seq_rm` 把 p0 按 ratio 折算到行号
  （`:1676-1693`）。

### 2.2 blob 布局

在原有的 opaque blob 之后**追加**两段 trailer，`n_rs_seq == 0` 时一个字节都不写，
因此默认配置的 blob 与旧格式字节一致、旧 blob 仍可恢复。

```
+----------------------------------------+
| 既有 opaque 数据（layer / stream ...） |
+----------------------------------------+
| 'RSPL' | ver | n_planes | n_rows       |   recurrent 平面 trailer
|   p=1..n_planes:                        |
|     每层: r_type, r_row, r[p]           |
|           p_row,          p[p]           |
|     每层: s_type, s_row, s[p]           |
+----------------------------------------+
| 'DSPL' | ver | n_rs_seq | ns            |   DSV4 压缩态平面 trailer
|   p=1..n_rs_seq:                        |
|     每层: il, kv[p], score[p]           |
+----------------------------------------+
```

- `RSPL = 0x4C505352` v1（`src/llama-memory-recurrent.cpp:886-887`）：`n_planes = n_rs_seq`，
  `n_rows = 1`（只写 tail cell 一行），每个平面写该 cell 在平面 p 上的 R/P/S 行。
  读取端校验 magic/version、`n_planes == n_rs_seq`、cell 存在、每行的 type/row_size
  （`state_read_planes`），并写回 `plane_off = p*size + dst_row`。
- `DSPL = 0x4C505344` v1（`src/llama-kv-cache-dsv4.cpp:1166-1187`）：`n_rs_seq`、`ns`，
  逐平面逐层写 `il / kv / score`；读取端校验平面数与 `ns` 一致，任一不符抛异常
  （干净失败 → 上层重算，不会 ABORT）。

写入位置：`llama_memory_recurrent::state_write` 在主段之后调用 `state_write_planes`
（`:864-866`），只在 `n_rs_seq > 0` 时；dsv4 压缩态同理。

### 2.3 别名对象（短前缀指针）

`tools/server/kvoffload.h` / `.cpp`，`KVOA = 0x414F564B` v1，固定 80 字节：

```
offset 0  : magic 'KVOA'
offset 4  : version = 1
offset 8  : plane d（回滚 token 数）
offset 12 : n_parent（父 blob 的 token 数）
offset 16 : 64 字节 hex 父键
```

- 别名键 = `sha256("kvof-alias-v1|" + 前缀链哈希)`，带域分离，永远不会和同长度的
  整段对象键冲突。
- 语义：`alias[L] = { parent: blob@(L+d), plane: d }`，即"父 blob 的平面 d 就是
  tokens[0, L) 的状态"。
- 写别名只发 80 字节的 PUT，父 blob 不重复上传。

---

## 3. 导出流程

`tools/server/server-context.cpp:4435-4456`：

1. prompt 处理完，`state_get(slot.id, flags=0)` 得到整段 blob（其中已含全部平面）。
2. 存为整段对象，键 = `tokens[0, n)` 的链哈希。
3. 若 `rs_snapshots > 0 && has_recurrent`：对 `d = 1..N` 写别名，前缀长度 `n-d`，
   要求 `n-d >= chunk_size`（太短的前缀没有复用价值，且会污染键空间）。
   日志：`exported N history-plane aliases for prefixes n-N..n-1`。

门控说明：

- 别名只在 **hybrid（attention + recurrent）** 上写。纯 dsv4 缓存（deepseek4 / deepseek41）
  的压缩 KV 行按 ratio 分块量化，尾部回滚若跨块边界会留下过期块（引擎已知限制），
  因此 dsv4 只保留"整段 + 平面 trailer"，不发布别名。
- `rs_snapshots` 来自 `llama_n_rs_seq(ctx_tgt)`，与 blob 里是否带 trailer 用的是同一个值，
  导出/恢复两侧不一致时会在读取端干净失败而不是读错数据。

---

## 4. 恢复流程

`tools/server/server-context.cpp:3614-3700`：

1. `lookup_any(probes, L)` 找整段对象（probes 覆盖每个前缀长度）。
2. `lookup_alias(probes, N, L_alias, ref)` 找别名，取两者中**更长**的 L（重放更少）。
   - 别名校验：`ref.n_parent == L + ref.plane`、`ref.plane <= N`，不满足直接放弃该候选。
3. `fetch_chunk(parent_key)` 取父 blob。
4. 直接路径 `state_set(slot.ctx_tgt, slot.id, "whole", blob)`——replace 语义，落到的就是
   父状态的位置 `n_parent`。
5. 别名路径再执行 `llama_memory_seq_rm(mem, slot.id, L, -1)`：把 `rs_idx` 置为 `d`，
   下一个 ubatch 的图把平面 d 搬成当前平面。这一步是精确的，因为 blob 里带了全部平面；
   `rs_snapshots == 0` 时永远走不到这里。
   日志：`history-plane alias hit at L/n tokens (parent n_parent, rollback d, ...)`。
6. 只 prefill `tokens[L, n)` 这一段尾部。

失败/异常路径：

- 回滚被拒（`seq_rm` 返回 false）→ `history-plane rollback to L refused, recomputing` →
  清空并整段重算，不 ABORT。
- blob 损坏 / trailer 不符 → 读取端抛异常，`opaque direct state write failed, recomputing`，
  整段重算，输出与全量 prefill 一致（场景 3 实测 identical）。

---

## 5. 实测数据（micro-qwen4exp，CPU，`--rs-snapshots 8`）

prompt：A = 1018 token（导出），A2 = A + "17"（1020），B = 与 A 共享 1013 token 后接不同尾部（1027）。

| 场景 | 命中 | 恢复位置 L | 重放 token | prompt_ms | wall |
| --- | --- | --- | --- | --- | --- |
| 全量基线 A2（无存储） | — | — | 1020 | 2 060 ms | — |
| 全量基线 B（无存储） | — | — | 1027 | 2 170 ms | — |
| 场景 2：A2 整块命中 | `opaque hit at 1018/1020` | 1018 | **2** | 735 ms | 2.31 s |
| 场景 1：B 别名命中 | `history-plane alias hit at 1013/1027 (parent 1018, rollback 5)` | 1013 | **14** | 946 ms | 2.82 s |
| 场景 3：损坏 blob | 无 | 0 | 1020 | — | — |
| 对照：`--rs-snapshots 0` | 无（blob 不带平面） | 0 | 1020 | — | — |

- 场景 3 输出与全量 prefill **完全一致**（`text_matches_gold: true`），日志无 ABORT。
- 场景 1/2 的贪心文本与基线不同，但首 token 的 top-3 logprob 完全一致
  （`same_top1: true`，`dlogp_max: 0.0`，verdict `match`）。原因见 §6.4：dummy 模型的
  logits 近似均匀（top-3 都是 −10.3972），不同 ubatch 切分下 argmax 合法漂移。
  这是测试夹具的性质，不是恢复错误。

放大倍数（同一 prompt：A = 1018 token，`--chunk 128`）：

| 配置 | 存储字节 | 相对基线 | 每平面开销 |
| --- | --- | --- | --- |
| `--rs-snapshots 0`（无平面） | 10,558,584（10.1 MiB） | 1.00× | — |
| `--rs-snapshots 8`（父 blob + 8 别名） | 32,089,608（30.6 MiB） | **3.04×** | ≈ 2.69 MB |

- 别名 8×80 B = 640 B 可忽略，放大全部来自 blob 内的 8 个历史平面：
  `(32,089,608 − 640 − 10,558,584) / 8 ≈ 2.69 MB / 平面`。
- 也就是说这个模型上一份可回退状态的成本约等于 0.25 个 base blob；N 与放大近似线性。

---

## 6. 边界：做不到的部分

### 6.1 零重放不可能

状态是"某个确定长度的快照"。恢复只能落在导出时的长度 L（整段）或 L+d 的平面 d 上，
目标长度 n > L 时尾部 n−L 必须重放，下界就是 n−L。要 0 重放，唯一可能是 n == L，
而这恰好触发 §6.2。

### 6.2 精确同长命中被 server 门控打成全量重算

`tools/server/server-context.cpp:5128` 计算 `pos_min_thold`，`:5187` 判断
`pos_min >= pos_min_thold → do_reset`。实测 A 对 A（1018/1018，日志已打 `opaque hit`）
仍然 `prompt_n = 1018` 全量 prefill：`has_new_tokens == false` 时
`pos_eval = pos_next - 1`，`pos_min == pos_min_thold`，于是 `do_reset`。

这是纯策略门控，不是能力缺失：加一个"本 slot 刚通过 KVOF 恢复、位置正好对齐"的
短路标记（`kvo_exact_hit`）即可。本次没有改门控语义。

### 6.3 回退深度受 `--rs-snapshots N` 限制

平面数量在上下文创建时固定（`llama_n_rs_seq`），最大可回退 N 个 token。
N 越大，blob 里的平面越多（放大 ≈ 1 + N × 平面占比），且 `split_equal(n_ubatch, ..., N+1)`
要求末尾 N+1 个 token 落在同一个 ubatch 里，N 过大影响调度灵活性。

### 6.4 dsv4 压缩 KV 的块量化

DSV4 的 CSA/HCA/LID 行按 ratio 分块（4 / 128 / ...），一个块只有在整块 token 都
处理过之后才稳定。尾部回滚若停在块中间，块里会留下"未来 token"的贡献。因此别名
只在 `has_recurrent`（hybrid）上启用；纯 dsv4 仍用整段 + 平面 trailer。
这条是引擎的已知限制，不是本层的实现选择问题。

### 6.5 真实 hybrid 模型上的 scratch seq 崩溃（未解决）

`Qwen3.5-9B-Q4_K_S`（hybrid，tiered 模式，`--kv-unified` 默认开启）在导出第一个
attention chunk 后 ABORT：

```
E:/WorkBuddy-work/wt-dsv4/common/common.cpp:1648: failed to remove sequence 4 with p0=0, p1=-1
```

根因：unified 模式下 `tools/server/server.cpp:158-161` 不为 scratch seq bump
`n_parallel`（scratch = 4，`n_seq_max = 4`），而 recurrent 子缓存的
`seq_rm` 在 `seq_id >= size` 时直接返回 false（`src/llama-memory-recurrent.cpp:188`），
`common_context_seq_rm` 把它升级成 `GGML_ABORT`（`common/common.cpp:1645-1649`）。
这是 v3.1.5 tiered 路径的既有限制，只在"hybrid + unified + tiered"组合上出现；
micro-qwen4exp 走 direct opaque，不碰 scratch seq，所以没有触发。
本次未修改该路径（会改变 SWA 几何，见 `server.cpp:149-157` 的注释）。

### 6.6 单测覆盖

`tests/llama-context/cases-rs.cpp` 新增 `rollback-after-restore`：n_rs_seq = 8，
decode 9 个 token → 保存 → 恢复到新 ctx → `seq_rm(rollback_pos, -1)` → 重放 3 个 token，
要求与"只 decode 前缀"的参考 ctx 的 nmse ≤ 0。修复前在 qwen4exp-moe 上 FAIL
（`max diff 0.005717, nmse 0.003370`），修复后 PASS。
`rollback|replay|shared` 在 deepseek4-moe / deepseek41-moe / qwen4exp-moe / qwen35-dense /
qwen35moe-moe / kimi-k3-moe 上全过（13 passed / 124 skipped / 0 failed）。

---

## 7. 复现

```bash
# 三场景（场景 1 别名 / 场景 2 整块 / 场景 3 损坏 blob / 对照组）
python tests/kvof/dsv4-history-planes.py --chunk 128 --repeats 3 \
    --out tests/kvof/dsv4-history-planes.json

# 无平面基线（放大倍数分母）
python tests/kvof/dsv4-history-planes.py --chunk 128 --repeats 1 --rs-snapshots 0 \
    --out tests/kvof/dsv4-history-planes-n0.json
```

脚本自起存储节点（`tests/kvof/kvoffload/server.py`），每个 phase 起一个冷 server，
按 phase 截取日志片段（避免读到上一 phase 的行）。

关键日志（本次实跑原文）：

```
kv offload: history planes enabled, 8 rollback snapshots per seq
kv offload: exported 1 opaque object (1018 tokens, 30.6 MiB) in 416.7 ms (sync, ok)
kv offload: exported 8 history-plane aliases for prefixes 1010..1017
kv offload: opaque hit at 1018/1020 tokens (in-process n_past = 0)
kv offload: history-plane alias hit at 1013/1027 tokens (parent 1018, rollback 5, in-process n_past = 0)
kv offload: opaque direct state write failed, recomputing        # --rs-snapshots 0 对照
```

---

## 8. 给白皮书的"可实现上界"建议

可以写成"可实现"的：

- blob 携带全部 (1+N) 平面，跨进程、跨 restart 可用，默认配置字节兼容。
- 短前缀复用：命中平面后只重放 `n−L` 个尾部 token，实测 2 / 14 token；
  放大 ≈ 1 + N × 平面占比，别名本身可忽略。
- 失败路径干净：blob 损坏 / 平面数不符 / 回滚被拒，都退回全量重算，输出与基线一致。

不能写成"可实现"的：

- 零重放（0 token）。下界是 `n−L`，且 `n == L` 会被 server 门控全量重算。
- 任意深度回退。d 受 `--rs-snapshots N` 限制，N 在上下文创建时固定。
- 在纯 DSV4（压缩 KV）上用别名。块量化让尾部回滚不精确，当前只做整段 + 平面。
- 在 hybrid + unified + tiered 上跑通真实模型。scratch seq 越界会 ABORT（§6.5），
  需要单独修 `n_seq_max` 或绕开 scratch seq，属于下一层的工作。
