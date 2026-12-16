#!/usr/bin/env python3
"""KVOF v3.2.0 history-plane rollback: end-to-end verification.

What this checks
----------------
A context built with --rs-snapshots N keeps (1 + N) copies of its recurrent /
compressed state; plane d is the state at (end - d). Those planes now travel
inside the sequence blob ([TAG_RS_STATE_PLANES]) and the client writes one tiny
alias object per prefix length end-1 .. end-N, pointing at the parent blob plus
the plane index.

Scenario 2  prompt A2 = A + 2 tokens: the whole-prefix object at len(A) must hit,
            the context must replay only those 2 tokens, and the first-token
            distribution and generated text must equal a same-shape live
            continuation from that state (no offload restore involved).
Scenario 1  prompt B shares only the first len(base) tokens with prompt A
            (A = base + "答：", B = base + "问：", both 1286 tokens, common
            prefix 1280, delta 6). Only the planes the exporting ubatch actually
            computed are in the blob and only aliases up to that valid depth
            (valid planes = last ubatch tokens - 1 for recurrent state; 3 here)
            are written, so the delta-6 alias does not exist: the restore must
            fall back to the tiered window/attention restore at 1280, replay only
            B's 6-token tail and still match a fresh cold prefill of B exactly.
            A stale sibling plane must never be read (no alias hit, no refusal).
Scenario 1b prompt C = base + "答。" shares 1283 tokens with A (same 1286-token
            total, delta 3 = the exported valid depth): the alias at 1283 must
            hit (parent 1286, rollback 3), the blob must be restored and rewound
            exactly to the last valid plane, only 3 tokens are replayed, and the
            result must match a fresh cold prefill of C exactly.
Scenario 3  the blob on disk is corrupted: the restore must fail cleanly, the
            server must fall back to a full recompute and stay healthy.
Scenario 4  (bonus) the same store read by a context with --rs-snapshots 0 has a
            different blob layout: the load must fail cleanly, not misparse.

Why shape-matched references
----------------------------
The micro fixture has near-uniform logits, and the fused/chunked kernels are not
bit-identical across ubatch splits: a one-shot cold prefill of a prompt differs
from a prefill of a different total length by ~0.1-0.2 nats even on the shared
prefix. The server also splits the last 512 and 4 tokens into their own batches
(upstream checkpoint offsets), so two prompts of different total length get
different ubatch boundaries on their common prefix. Scenario 1 therefore makes
A and B the same total length so the exported prefix and a fresh cold prefill of
B are produced by identical sub-batches; the restored state + replay must then
match the cold prefill exactly. The live (base -> B) reference has different
prefill boundaries for the shared prefix and is checked only against the
measured batch-shape noise floor.

Usage
-----
  python tests/kvof/dsv4-history-planes.py --server build-dsv4-cpu/bin/llama-server.exe \
      --model E:/models.lmstudio/micro-qwen4exp/micro-qwen4exp-bpe.gguf \
      --store-script E:/WorkBuddy-work/2026-10-29-09-21-05/kv-offload/kvoffload/server.py
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import shutil
import subprocess
import sys
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))

PARA = (
    "NVMe 提交队列与完成队列之间靠门铃寄存器同步；主机写门铃表示新命令就绪，"
    "控制器用完成队列写回状态。中断合并把多个完成通知合成一次，避免高速设备"
    "把 CPU 淹没在中断里。多命名空间争用同一介质时，队列仲裁决定公平性。\n"
)


def http_post(url, obj, timeout=1800.0):
    req = urllib.request.Request(url, data=json.dumps(obj).encode("utf-8"),
                                 headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def http_get(url, timeout=5.0):
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r:
            return json.loads(r.read().decode("utf-8"))
    except Exception:
        return None


def wait_health(port, proc, deadline=300.0):
    t0 = time.time()
    while time.time() - t0 < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"server exited early, code={proc.returncode}")
        if http_get(f"http://127.0.0.1:{port}/health"):
            return
        time.sleep(0.5)
    raise RuntimeError("server health timeout")


def ask(port, prompt, n_predict, cache_prompt=True, n_probs=3):
    r = http_post(f"http://127.0.0.1:{port}/completion",
                  {"prompt": prompt, "n_predict": n_predict, "cache_prompt": cache_prompt,
                   "temperature": 0.0, "seed": 1234, "n_probs": n_probs})
    probs = r.get("completion_probabilities") or []
    first = probs[0] if probs else {}
    return r.get("content", ""), r.get("timings", {}), first


def tokenize(port, text):
    r = http_post(f"http://127.0.0.1:{port}/tokenize", {"content": text})
    return list(r.get("tokens", []))


def common_prefix(a, b):
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n


class runner:
    def __init__(self, args):
        self.args = args
        self.store_url = f"http://127.0.0.1:{args.store_port}"
        self.tmp_store_url = f"http://127.0.0.1:{args.store_port + 1}"
        self.tmp_store_root = args.blob_root + "-ref"

    # ---- store helpers ----
    def start_store(self, reset):
        if reset:
            shutil.rmtree(self.args.blob_root, ignore_errors=True)
        log = open(self.args.store_log, "a" if not reset else "w", encoding="utf-8")
        log.write(f"\n==== store ====\n")
        log.flush()
        p = subprocess.Popen([sys.executable, self.args.store_script,
                              "--port", str(self.args.store_port), "--root", self.args.blob_root],
                             stdout=log, stderr=subprocess.STDOUT)
        t0 = time.time()
        while time.time() - t0 < 30:
            if http_get(f"{self.store_url}/v1/stats"):
                return p, log
            time.sleep(0.3)
        raise RuntimeError("store health timeout")

    def start_tmp_store(self):
        shutil.rmtree(self.tmp_store_root, ignore_errors=True)
        log = open(self.args.store_log, "a", encoding="utf-8")
        log.write(f"\n==== temp store ====\n")
        log.flush()
        p = subprocess.Popen([sys.executable, self.args.store_script,
                              "--port", str(self.args.store_port + 1), "--root", self.tmp_store_root],
                             stdout=log, stderr=subprocess.STDOUT)
        t0 = time.time()
        while time.time() - t0 < 30:
            if http_get(f"{self.tmp_store_url}/v1/stats"):
                return p, log
            time.sleep(0.3)
        raise RuntimeError("temp store health timeout")

    @staticmethod
    def _stop_proc(p, log):
        p.terminate()
        try:
            p.wait(timeout=10)
        except subprocess.TimeoutExpired:
            p.kill()
            p.wait(timeout=10)
        log.close()

    # ---- server phase helpers ----
    def _spawn(self, tag, store_url, rs_snapshots):
        log_path = self.args.server_log
        log = open(log_path, "a", encoding="utf-8")
        log.write(f"\n==== phase {tag} ====\n")
        log.flush()
        log_from = os.path.getsize(log_path)
        cmd = [self.args.server, "-m", self.args.model, "--port", str(self.args.port),
               "-c", str(self.args.ctx), "-t", str(self.args.threads), "-ngl", str(self.args.ngl),
               "--no-warmup", "-b", str(self.args.n_batch), "-ub", str(self.args.n_batch)]
        if store_url:
            cmd += ["--kv-offload", store_url, "--kv-chunk-size", str(self.args.chunk),
                    "--kv-offload-sync-store"]
        if rs_snapshots:
            cmd += ["--rs-snapshots", str(rs_snapshots)]
        p = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
        try:
            wait_health(self.args.port, p)
        except Exception:
            p.kill()
            log.close()
            raise
        return p, log, log_path, log_from

    def _finish(self, p, log, log_path, log_from):
        p.terminate()
        try:
            p.wait(timeout=30)
        except subprocess.TimeoutExpired:
            p.kill()
        log.close()
        with open(log_path, "r", encoding="utf-8", errors="replace") as f:
            f.seek(log_from)
            return f.read()

    def run_phase(self, tag, prompt, *, store, rs_snapshots):
        """Fresh server (cold process) + one request."""
        p, log, log_path, log_from = self._spawn(
            tag, self.store_url if store else None, rs_snapshots)
        try:
            t0 = time.time()
            text, timings, first = ask(self.args.port, prompt, self.args.n_predict)
            wall = time.time() - t0
        finally:
            phase_log = self._finish(p, log, log_path, log_from)
        return {"tag": tag, "text": text, "timings": timings, "wall_s": wall,
                "first_prob": first, "log": phase_log}

    def run_cold_clean(self, tag, prompt):
        """Cold run on a throwaway store: same forced batch boundaries as export,
        no stored objects to restore from."""
        sp, slog = self.start_tmp_store()
        try:
            p, log, log_path, log_from = self._spawn(tag, self.tmp_store_url, self.args.rs_snapshots)
            try:
                text, timings, first = ask(self.args.port, prompt, self.args.n_predict)
            finally:
                phase_log = self._finish(p, log, log_path, log_from)
        finally:
            self._stop_proc(sp, slog)
        return {"text": text, "timings": timings, "first_prob": first, "log": phase_log}

    def run_ref(self, tag, first_prompt, second_prompt):
        """Same-shape live continuation: fresh store + fresh server, first request
        with n_predict=1 (state ends exactly at the prompt end), second request
        continues from the in-process cache without any offload restore."""
        sp, slog = self.start_tmp_store()
        try:
            p, log, log_path, log_from = self._spawn(tag, self.tmp_store_url, self.args.rs_snapshots)
            try:
                t1, tim1, _ = ask(self.args.port, first_prompt, 1)
                t0 = time.time()
                text, timings, first = ask(self.args.port, second_prompt, self.args.n_predict)
                wall = time.time() - t0
            finally:
                phase_log = self._finish(p, log, log_path, log_from)
        finally:
            self._stop_proc(sp, slog)
        return {"first_text": t1, "first_timings": tim1, "text": text, "timings": timings,
                "wall_s": wall, "first_prob": first, "log": phase_log}


def grep(log, needle):
    for line in log.splitlines():
        if needle in line:
            return line.strip()
    return None


def parse_alias_line(line):
    """Parse 'exported N history-plane aliases for prefixes lo..hi (valid planes V/R)'."""
    if not line:
        return None
    m = re.search(r"exported (\d+) history-plane aliases for prefixes (\d+)\.\.(\d+) "
                  r"\(valid planes (\d+)/(\d+)\)", line)
    if not m:
        return None
    return {"count": int(m.group(1)), "lo": int(m.group(2)), "hi": int(m.group(3)),
            "valid": int(m.group(4)), "n_rs": int(m.group(5))}


def fidelity(gold_first, rest_first):
    """Compare the first generated token's top-token log-probabilities.

    Same-shape references should agree almost exactly; a wrong state or a wrong
    rollback plane shows up as a large disagreement, not fractions.
    """
    out = {"top1_gold": None, "top1_rest": None, "same_top1": False, "dlogp_max": None,
           "n_common": 0, "verdict": "no-probs"}
    gp = [gold_first] if (gold_first or {}).get("top_logprobs") else []
    rp = [rest_first] if (rest_first or {}).get("top_logprobs") else []
    if not gp or not rp:
        return out

    g_tl = [e for e in (gp[0].get("top_logprobs") or []) if isinstance(e, dict)]
    r_tl = [e for e in (rp[0].get("top_logprobs") or []) if isinstance(e, dict)]
    out["top1_gold"] = (g_tl[0] if g_tl else {}).get("id")
    out["top1_rest"] = (r_tl[0] if r_tl else {}).get("id")
    out["same_top1"] = out["top1_gold"] == out["top1_rest"]

    # A backend may emit entries without a usable logprob (null/missing); keep
    # only the numeric ones so an absent value can never raise or fake a match.
    def _num(v):
        return isinstance(v, (int, float)) and not isinstance(v, bool)

    g_map = {e["id"]: e["logprob"] for e in g_tl
             if e.get("id") is not None and _num(e.get("logprob"))}
    r_map = {e["id"]: e["logprob"] for e in r_tl
             if e.get("id") is not None and _num(e.get("logprob"))}
    common = sorted(set(g_map) & set(r_map))
    out["n_common"] = len(common)
    if common:
        out["dlogp_max"] = max(abs(g_map[i] - r_map[i]) for i in common)
    if out["dlogp_max"] is None:
        out["verdict"] = "no-probs"
    else:
        out["verdict"] = ("match" if (out["same_top1"] and out["dlogp_max"] <= 0.02)
                          else "close" if out["dlogp_max"] <= 0.10 else "diverge")
    return out


def same_restore(ref, res, tol=0.02):
    """Reference and restore must agree: identical text, or same top1 with
    matching top-token log-probs."""
    f = fidelity(ref["first_prob"], res["first_prob"])
    return (res["text"] == ref["text"]) or bool(
        f["same_top1"] and f["dlogp_max"] is not None and f["dlogp_max"] <= tol), f


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--server", default=os.path.join(ROOT, "build-dsv4-cpu", "bin", "llama-server.exe"))
    ap.add_argument("--model", default=r"E:/models.lmstudio/micro-qwen4exp/micro-qwen4exp-bpe.gguf")
    ap.add_argument("--store-script",
                    default=r"E:/WorkBuddy-work/2026-10-29-09-21-05/kv-offload/kvoffload/server.py")
    ap.add_argument("--port", type=int, default=18921)
    ap.add_argument("--store-port", type=int, default=17921)
    ap.add_argument("--ctx", type=int, default=4096)
    ap.add_argument("--n-batch", type=int, default=512)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--ngl", type=int, default=0,
                    help="GPU layers for the fixture runs (default 0 = CPU, the layout the "
                         "fidelity thresholds were calibrated on)")
    ap.add_argument("--chunk", type=int, default=256)
    ap.add_argument("--n-predict", type=int, default=16)
    ap.add_argument("--repeats", type=int, default=4)
    ap.add_argument("--rs-snapshots", type=int, default=8)
    ap.add_argument("--out", default=os.path.join(HERE, "dsv4-history-planes.json"))
    args = ap.parse_args()

    args.blob_root = os.path.join(HERE, "_blob-store")
    args.server_log = os.path.join(HERE, "dsv4-planes-server.log")
    args.store_log = os.path.join(HERE, "dsv4-planes-store.log")
    for p in (args.server_log, args.store_log):
        if os.path.exists(p):
            os.remove(p)

    # base = 1280 tokens (multiple of the 256 chunk at default repeats=4).
    # A and B both add 6 tokens but diverge right after base: A = base + "答：",
    # B = base + "问：". Same total length keeps the server's checkpoint-driven
    # batch boundaries identical, so the exported prefix and a cold prefill of
    # B see identical sub-batches. The exporting tail ubatch has m = 4 tokens,
    # so only m-1 = 3 planes are valid (delta 6 > 3 -> no alias for B).
    base = PARA * args.repeats + "X" * 48
    prompt_a = base + "答："
    prompt_a2 = prompt_a + "17"
    prompt_b = base + "问："
    # C shares base + "答" (1283 tokens) with A and has the same 1286-token total:
    # delta 3 is exactly the valid snapshot depth left by A's last ubatch.
    prompt_c = base + "答。"

    r = runner(args)
    results = {"model": args.model, "rs_snapshots": args.rs_snapshots}

    # ---------------- main store phases ----------------
    store_proc, store_log = r.start_store(reset=True)
    try:
        # token-level lengths/prefix, as the server tokenizes them
        tok_a = tokenize_once(args, prompt_a)
        tok_a2 = tokenize_once(args, prompt_a2)
        tok_b = tokenize_once(args, prompt_b)
        tok_c = tokenize_once(args, prompt_c)
        lcp = common_prefix(tok_a, tok_b)
        delta = len(tok_a) - lcp
        lcp_ac = common_prefix(tok_a, tok_c)
        delta_c = len(tok_a) - lcp_ac
        results["prompt"] = {"n_a": len(tok_a), "n_a2": len(tok_a2), "n_b": len(tok_b),
                             "n_c": len(tok_c),
                             "common_prefix": lcp, "delta": delta,
                             "common_prefix_ac": lcp_ac, "delta_c": delta_c,
                             "same_len_ab": len(tok_a) == len(tok_b),
                             "same_len_ac": len(tok_a) == len(tok_c),
                             "alias_possible": 0 < delta <= args.rs_snapshots,
                             "base_multiple_of_chunk": lcp % args.chunk == 0,
                             "canonical": (lcp % args.chunk == 0 and delta < args.chunk and
                                           0 < delta <= args.rs_snapshots and
                                           len(tok_a) == len(tok_b)),
                             "c_canonical": (0 < delta_c <= args.rs_snapshots and
                                             len(tok_a) == len(tok_c))}
        expected_a_replay = len(tok_a2) - len(tok_a)       # 2
        expected_b_replay = len(tok_b) - lcp               # 6
        expected_c_replay = len(tok_c) - lcp_ac            # 3
        expected_delta_b  = delta
        expected_delta_c  = delta_c

        # -------- export A with planes --------
        exp_a = r.run_phase("export-a", prompt_a, store=True, rs_snapshots=args.rs_snapshots)
        results["export_a"] = {
            "text": exp_a["text"],
            "export_line": grep(exp_a["log"], "opaque object"),
            "alias_line": grep(exp_a["log"], "history-plane aliases"),
            "planes_line": grep(exp_a["log"], "history planes enabled"),
            "timings": exp_a["timings"],
        }
        alias_info = parse_alias_line(results["export_a"]["alias_line"])
        results["export_a"]["alias_info"] = alias_info
        # Valid rollback depth of the export: only this many spare planes are in the
        # blob and only aliases up to this plane are written.
        valid_d = alias_info["valid"] if alias_info else 0
        results["export_a"]["valid_planes"] = valid_d
        alias_interval_ok = (
            alias_info is not None and
            alias_info["n_rs"] == args.rs_snapshots and
            alias_info["count"] == valid_d and
            alias_info["hi"] == len(tok_a) - 1 and
            alias_info["lo"] == len(tok_a) - alias_info["count"])
        results["export_a"]["alias_interval_ok"] = alias_interval_ok
        stats = http_get(f"{r.store_url}/v1/stats") or {}
        results["store_after_export"] = {"objects": stats.get("objects"),
                                        "stored_bytes": stats.get("stored_bytes") or stats.get("bytes")}

        # -------- scenario 2: A + new tail -> whole hit, replay only the new tokens --------
        res_a = r.run_phase("restore-a2", prompt_a2, store=True, rs_snapshots=args.rs_snapshots)
        results["restore_a"] = {
            "text": res_a["text"],
            "hit_line": grep(res_a["log"], "opaque hit at"),
            "expected_replay": expected_a_replay,
            "prompt_n": res_a["timings"].get("prompt_n"),
            "prompt_ms": res_a["timings"].get("prompt_ms"),
            "wall_s": res_a["wall_s"],
            "gate_line": grep(res_a["log"], "gate pos_min"),
            "timings": res_a["timings"],
            "first_prob": res_a["first_prob"],
        }

        # -------- scenario 1: prompt B (shares only len(P) tokens) --------
        res_b = r.run_phase("restore-b", prompt_b, store=True, rs_snapshots=args.rs_snapshots)
        results["restore_b"] = {
            "text": res_b["text"],
            "alias_hit_line": grep(res_b["log"], "history-plane alias hit"),
            "opaque_hit_line": grep(res_b["log"], "opaque hit at"),
            "rollback_refused": grep(res_b["log"], "rollback to"),
            "expected_replay": expected_b_replay,
            "expected_alias": expected_delta_b <= valid_d,
            "prompt_n": res_b["timings"].get("prompt_n"),
            "prompt_ms": res_b["timings"].get("prompt_ms"),
            "wall_s": res_b["wall_s"],
            "gate_line": grep(res_b["log"], "gate pos_min"),
            "timings": res_b["timings"],
            "first_prob": res_b["first_prob"],
        }

        # -------- scenario 1b: prompt C (delta 3 == valid plane depth) --------
        res_cr = r.run_phase("restore-c", prompt_c, store=True, rs_snapshots=args.rs_snapshots)
        results["restore_c"] = {
            "text": res_cr["text"],
            "alias_hit_line": grep(res_cr["log"], "history-plane alias hit"),
            "opaque_hit_line": grep(res_cr["log"], "opaque hit at"),
            "rollback_refused": grep(res_cr["log"], "rollback to"),
            "expected_replay": expected_c_replay,
            "expected_alias": expected_delta_c <= valid_d,
            "prompt_n": res_cr["timings"].get("prompt_n"),
            "prompt_ms": res_cr["timings"].get("prompt_ms"),
            "wall_s": res_cr["wall_s"],
            "gate_line": grep(res_cr["log"], "gate pos_min"),
            "timings": res_cr["timings"],
            "first_prob": res_cr["first_prob"],
        }

        # -------- scenario 4: same store read with planes disabled --------
        # Runs while the store is still intact: a reader built with --rs-snapshots 0
        # must reject the plane-bearing objects cleanly (header/trailer mismatch) and
        # recompute instead of misparsing them.
        res_d = r.run_phase("planes-off", prompt_a2, store=True, rs_snapshots=0)
        results["planes_off"] = {
            "text": res_d["text"],
            "fallback_line": grep(res_d["log"], "recomputing"),
            "prompt_n": res_d["timings"].get("prompt_n"),
            "planes_line": grep(res_d["log"], "history planes enabled"),
        }

        # -------- scenario 3: corrupt every stored blob, expect clean fallback --------
        # Corrupting only the single largest file is vacuous here: earlier phases have
        # exported whole-prefix objects at longer lengths, so the request under test
        # can hit a different, intact object and never exercise the corruption path.
        # Overwrite every blob so each candidate the restore may pick is unreadable;
        # it must fail cleanly and the request must fall back to a full prefill.
        corrupted = corrupt_all_blobs(args.blob_root)
        res_c = r.run_phase("corrupt", prompt_a2, store=True, rs_snapshots=args.rs_snapshots)
        results["corrupt"] = {
            "files": corrupted["files"], "bytes": corrupted["bytes"],
            "text": res_c["text"],
            "fallback_line": grep(res_c["log"], "recomputing"),
            "failed_line": grep(res_c["log"], "state write failed") or
                           grep(res_c["log"], "restore incomplete") or
                           grep(res_c["log"], "fetch failed"),
            "prompt_n": res_c["timings"].get("prompt_n"),
        }
    finally:
        r._stop_proc(store_proc, store_log)

    # ---------------- cold / same-shape reference phases (throwaway stores) ----------------
    cold_a2 = r.run_cold_clean("cold-a2", prompt_a2)
    cold_b = r.run_cold_clean("cold-b", prompt_b)
    cold_c = r.run_cold_clean("cold-c", prompt_c)
    ref_a2 = r.run_ref("ref-a2", prompt_a, prompt_a2)
    ref_b = r.run_ref("ref-b", base, prompt_b)

    results["cold_a2"] = {"text": cold_a2["text"], "first_prob": cold_a2["first_prob"],
                          "timings": cold_a2["timings"]}
    results["cold_b"] = {"text": cold_b["text"], "first_prob": cold_b["first_prob"],
                         "timings": cold_b["timings"]}
    results["cold_c"] = {"text": cold_c["text"], "first_prob": cold_c["first_prob"],
                         "timings": cold_c["timings"]}
    results["ref_a2"] = {"text": ref_a2["text"], "first_prob": ref_a2["first_prob"],
                         "prompt_n": ref_a2["timings"].get("prompt_n"),
                         "cache_n": ref_a2["timings"].get("cache_n"),
                         "timings": ref_a2["timings"]}
    results["ref_b"] = {"text": ref_b["text"], "first_prob": ref_b["first_prob"],
                        "prompt_n": ref_b["timings"].get("prompt_n"),
                        "cache_n": ref_b["timings"].get("cache_n"),
                        "timings": ref_b["timings"]}

    # ---------------- comparisons ----------------
    ok_a, f_ref_a = same_restore(ref_a2, results["restore_a"])
    results["restore_a"]["ref_match"] = ok_a
    results["restore_a"]["ref_fidelity"] = f_ref_a
    results["restore_a"]["cold_fidelity"] = fidelity(cold_a2["first_prob"], results["restore_a"]["first_prob"])

    # Same-shape hard reference: fresh cold prefill of B, identical total length
    # to A so the shared prefix was produced by identical sub-batches.
    ok_b, f_same_b = same_restore(cold_b, results["restore_b"], tol=0.02)
    results["restore_b"]["ref_match"] = ok_b
    results["restore_b"]["ref_fidelity"] = f_same_b
    results["restore_b"]["cold_fidelity"] = fidelity(cold_b["first_prob"], results["restore_b"]["first_prob"])
    # Live (base -> B) reference: different prefill boundaries on the shared
    # prefix. Kept as a bounded batch-shape-noise sanity check, not exact.
    f_live_b = fidelity(ref_b["first_prob"], results["restore_b"]["first_prob"])
    results["restore_b"]["live_ref_fidelity"] = f_live_b
    results["restore_b"]["live_ref_match"] = bool(
        (results["restore_b"]["text"] == ref_b["text"]) or
        (f_live_b["same_top1"] and f_live_b["dlogp_max"] is not None and f_live_b["dlogp_max"] <= 0.25))

    # Same-shape hard reference for the valid-depth alias: C has the same 1286
    # tokens as A, so the shared 1283-token prefix saw identical sub-batches.
    ok_c, f_same_c = same_restore(cold_c, results["restore_c"], tol=0.02)
    results["restore_c"]["ref_match"] = ok_c
    results["restore_c"]["ref_fidelity"] = f_same_c
    results["restore_c"]["cold_fidelity"] = fidelity(cold_c["first_prob"], results["restore_c"]["first_prob"])

    results["corrupt"]["text_matches_cold"] = results["corrupt"]["text"] == cold_a2["text"]
    results["planes_off"]["text_matches_cold"] = results["planes_off"]["text"] == cold_a2["text"]

    # ---------------- report ----------------
    print("\n=============== KVOF v3.2.0 history planes (E2E) ===============")
    p = results["prompt"]
    print(f"prompt tokens      : A={p['n_a']}  A2={p['n_a2']}  B={p['n_b']}  C={p['n_c']}  "
          f"LCP(A,B)={p['common_prefix']} delta={p['delta']}  "
          f"LCP(A,C)={p['common_prefix_ac']} delta_c={p['delta_c']}")
    print(f"export A           : {results['export_a']['export_line']}")
    print(f"aliases            : {results['export_a']['alias_line']} "
          f"(valid_d={results['export_a']['valid_planes']}, interval_ok={results['export_a']['alias_interval_ok']})")
    print(f"scenario 2 (whole) : prompt_n={results['restore_a']['prompt_n']} "
          f"(want {expected_a_replay}) ref_match={ok_a} fidelity={f_ref_a}")
    print(f"  cold sanity      : {results['restore_a']['cold_fidelity']}")
    print(f"scenario 1 (deep)  : delta={expected_delta_b} alias_expected={results['restore_b']['expected_alias']} "
          f"prompt_n={results['restore_b']['prompt_n']} (want {expected_b_replay}) "
          f"ref_match={ok_b} fidelity={f_same_b}")
    print(f"  alias hit        : {results['restore_b']['alias_hit_line']}")
    print(f"  live-ref sanity  : {results['restore_b']['live_ref_fidelity']}")
    print(f"  same-shape cold  : {results['restore_b']['cold_fidelity']}")
    print(f"  gate             : {results['restore_b']['gate_line'] or results['restore_a']['gate_line']}")
    print(f"scenario 1b (alias): delta={expected_delta_c} alias_expected={results['restore_c']['expected_alias']} "
          f"prompt_n={results['restore_c']['prompt_n']} (want {expected_c_replay}) "
          f"ref_match={ok_c} fidelity={f_same_c}")
    print(f"  alias hit        : {results['restore_c']['alias_hit_line']}")
    print(f"  same-shape cold  : {results['restore_c']['cold_fidelity']}")
    print(f"  reference        : ref_a2 prompt_n={results['ref_a2']['prompt_n']}/cache_n={results['ref_a2']['cache_n']} "
          f"ref_b prompt_n={results['ref_b']['prompt_n']}/cache_n={results['ref_b']['cache_n']}")
    print(f"scenario 3 (corrupt): identical={results['corrupt']['text_matches_cold']} "
          f"prompt_n={results['corrupt']['prompt_n']} files={results['corrupt']['files']} "
          f"fallback={results['corrupt']['fallback_line']}")
    print(f"scenario 4 (planes off): identical={results['planes_off']['text_matches_cold']} "
          f"prompt_n={results['planes_off']['prompt_n']} "
          f"fallback={results['planes_off']['fallback_line']}")

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"\nwritten: {args.out}")

    n_a2 = p["n_a2"]
    # reference phases must themselves be shape-matched (construction invariant)
    ref_ok = (results["ref_a2"]["prompt_n"] == expected_a_replay and
              results["ref_b"]["prompt_n"] == expected_b_replay)
    valid_d = results["export_a"]["valid_planes"]
    # fixture invariant: A's exporting tail ubatch has m = 4 tokens, so the
    # recurrent snapshot contract leaves exactly m-1 = 3 valid rollback planes
    # (hard-coded so a regression to "all N planes" cannot move the expectation)
    expected_valid_d = 3
    # An alias exists exactly when its delta fits in the exported valid plane depth.
    b_alias_ok = (results["restore_b"]["alias_hit_line"] is not None) == (expected_delta_b <= valid_d)
    c_alias_ok = (expected_delta_c <= valid_d and results["restore_c"]["alias_hit_line"] is not None)
    ok = (p["canonical"] and p["c_canonical"] and
          results["export_a"]["export_line"] is not None and
          results["export_a"]["alias_line"] is not None and
          results["export_a"]["planes_line"] is not None and
          results["export_a"]["alias_interval_ok"] and
          valid_d == expected_valid_d and
          valid_d >= expected_delta_c and
          results["restore_a"]["hit_line"] is not None and
          results["restore_a"]["prompt_n"] == expected_a_replay and
          results["restore_a"]["ref_match"] and
          b_alias_ok and
          results["restore_b"]["rollback_refused"] is None and
          results["restore_b"]["prompt_n"] == expected_b_replay and
          results["restore_b"]["ref_match"] and
          results["restore_b"]["live_ref_match"] and
          c_alias_ok and
          results["restore_c"]["rollback_refused"] is None and
          results["restore_c"]["prompt_n"] == expected_c_replay and
          results["restore_c"]["ref_match"] and
          ref_ok and
          results["corrupt"]["text_matches_cold"] and
          results["corrupt"]["fallback_line"] is not None and
          results["corrupt"]["prompt_n"] == n_a2 and
          results["planes_off"]["text_matches_cold"] and
          results["planes_off"]["fallback_line"] is not None and
          results["planes_off"]["prompt_n"] == n_a2)
    print(f"replay budget note: B's tail beyond the common prefix is {expected_b_replay} tokens, "
          f"restored at {results['restore_b']['prompt_n']} replayed")
    print("VERDICT:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


def tokenize_once(args, text):
    """One throw-away server just for tokenization."""
    log = open(args.server_log, "a", encoding="utf-8")
    log.write("\n==== phase tokenize ====\n")
    log.flush()
    p = subprocess.Popen([args.server, "-m", args.model, "--port", str(args.port),
                          "-c", str(args.ctx), "-t", str(args.threads), "-ngl", str(args.ngl),
                          "--no-warmup"],
                         stdout=log, stderr=subprocess.STDOUT)
    try:
        wait_health(args.port, p)
        return tokenize(args.port, text)
    finally:
        p.terminate()
        try:
            p.wait(timeout=30)
        except subprocess.TimeoutExpired:
            p.kill()
        log.close()


def corrupt_all_blobs(root):
    """Overwrite every stored .bin with deterministic random bytes, keeping its size."""
    files = 0
    total = 0
    rnd = random.Random(7)
    for dirpath, _dirnames, filenames in os.walk(root):
        for name in sorted(filenames):
            if not name.endswith(".bin"):
                continue
            p = os.path.join(dirpath, name)
            try:
                size = os.path.getsize(p)
            except OSError:
                continue
            with open(p, "wb") as f:
                f.write(bytes(rnd.randrange(256) for _ in range(size)))
            files += 1
            total += size
    return {"files": files, "bytes": total}


if __name__ == "__main__":
    sys.exit(main())
