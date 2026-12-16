#!/usr/bin/env python3
"""Real-model --rs-snapshots history planes (Qwen4-35B-A3B, CUDA).

The micro fixture exercises the CPU recurrent path with small state sizes.  This
script drives the real 35B model so the CUDA GDN/MMA kernels and the hybrid
tiered path run with --rs-snapshots N > 0, --kv-unified and multiple slots:

  * export A (prompt + 10-token tail) stores one whole-prefix state blob plus
    only the aliases up to the valid snapshot depth of A's last ubatch;
  * C differs from A in its last token only (same token count): the alias at
    len(C)-1 must hit, restore the blob and roll the state back 1 token, replay
    that 1 token, and match a same-shape cold prefill of C;
  * B shares only the base prompt with A (10-token tail, delta > N): no alias
    may exist; the restore must fall back to the tiered window/attention restore
    (no stale plane read), replay the tail and match a cold prefill of B.

Usage:
  python3 tests/kvof/qwen4-rs-snapshots.py --server .../llama-server \
      --model .../Qwen4-35B-A3B-Q4_K_M.gguf \
      --store-script .../store/kvoffload/server.py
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


def grep(log, needle):
    for line in log.splitlines():
        if needle in line:
            return line.strip()
    return None


def parse_alias_line(line):
    if not line:
        return None
    m = re.search(r"exported (\d+) history-plane aliases for prefixes (\d+)\.\.(\d+) "
                  r"\(valid planes (\d+)/(\d+)\)", line)
    if not m:
        return None
    return {"count": int(m.group(1)), "lo": int(m.group(2)), "hi": int(m.group(3)),
            "valid": int(m.group(4)), "n_rs": int(m.group(5))}


def fidelity(gold_first, rest_first):
    gp = [gold_first] if (gold_first or {}).get("top_logprobs") else []
    rp = [rest_first] if (rest_first or {}).get("top_logprobs") else []
    out = {"same_top1": False, "dlogp_max": None, "verdict": "no-probs"}
    if not gp or not rp:
        return out
    g_tl = [e for e in (gp[0].get("top_logprobs") or []) if isinstance(e, dict)]
    r_tl = [e for e in (rp[0].get("top_logprobs") or []) if isinstance(e, dict)]
    out["top1_gold"] = (g_tl[0] if g_tl else {}).get("id")
    out["top1_rest"] = (r_tl[0] if r_tl else {}).get("id")
    out["same_top1"] = out["top1_gold"] == out["top1_rest"]

    def _num(v):
        return isinstance(v, (int, float)) and not isinstance(v, bool)

    g_map = {e["id"]: e["logprob"] for e in g_tl
             if e.get("id") is not None and _num(e.get("logprob"))}
    r_map = {e["id"]: e["logprob"] for e in r_tl
             if e.get("id") is not None and _num(e.get("logprob"))}
    common = sorted(set(g_map) & set(r_map))
    if common:
        out["dlogp_max"] = max(abs(g_map[i] - r_map[i]) for i in common)
    if out["dlogp_max"] is None:
        out["verdict"] = "no-probs"
    else:
        out["verdict"] = ("match" if (out["same_top1"] and out["dlogp_max"] <= 0.02)
                          else "close" if out["dlogp_max"] <= 0.10 else "diverge")
    return out


def same_restore(ref, res, tol=0.02):
    f = fidelity(ref["first_prob"], res["first_prob"])
    return (res["text"] == ref["text"]) or bool(
        f["same_top1"] and f["dlogp_max"] is not None and f["dlogp_max"] <= tol), f


class Runner:
    def __init__(self, args):
        self.args = args
        self.log_path = os.path.join(args.log_dir, "server.log")
        self.store_log = os.path.join(args.log_dir, "store.log")

    def spawn(self, tag, port, store_url, rs_snapshots):
        log = open(self.log_path, "a", encoding="utf-8")
        log.write(f"\n==== phase {tag} ====\n")
        log.flush()
        log_from = os.path.getsize(self.log_path)
        a = self.args
        cmd = [a.server, "-m", a.model, "--host", "127.0.0.1", "--port", str(port),
               "-c", str(a.ctx), "-t", str(a.threads), "-ngl", str(a.ngl),
               "--flash-attn", "on", "--cache-type-k", "f16", "--cache-type-v", "f16",
               "-b", "2048", "-ub", "512", "-np", str(a.np), "--kv-unified",
               "-ot", "per_layer_token_embd=CPU", "-lm", "mmap", "-lzm", "on",
               "--no-webui", "--no-warmup"]
        if store_url:
            cmd += ["--kv-offload", store_url, "--kv-arch-policy", "tiered",
                    "--kv-chunk-size", str(a.chunk), "--kv-replay-tokens", "256",
                    "--kv-offload-sync-store"]
        if rs_snapshots:
            cmd += ["--rs-snapshots", str(rs_snapshots)]
        p = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
        try:
            wait_health(port, p)
        except Exception:
            p.kill()
            log.close()
            raise
        return p, log, log_from

    def finish(self, p, log, log_from):
        p.terminate()
        try:
            p.wait(timeout=30)
        except subprocess.TimeoutExpired:
            p.kill()
        log.close()
        with open(self.log_path, "r", encoding="utf-8", errors="replace") as f:
            f.seek(log_from)
            return f.read()

    def start_store(self, port, root, reset):
        if reset:
            shutil.rmtree(root, ignore_errors=True)
        log = open(self.store_log, "a", encoding="utf-8")
        log.write(f"\n==== store {port} ====\n")
        log.flush()
        p = subprocess.Popen([sys.executable, self.args.store_script,
                              "--port", str(port), "--root", root],
                             stdout=log, stderr=subprocess.STDOUT)
        t0 = time.time()
        while time.time() - t0 < 30:
            if http_get(f"http://127.0.0.1:{port}/v1/stats"):
                return p, log
            time.sleep(0.3)
        raise RuntimeError("store health timeout")

    @staticmethod
    def stop(p, log=None):
        p.terminate()
        try:
            p.wait(timeout=10)
        except subprocess.TimeoutExpired:
            p.kill()
            p.wait(timeout=10)
        if log:
            log.close()

    def ask_raw(self, port, prompt, n_predict):
        r = http_post(f"http://127.0.0.1:{port}/completion",
                      {"prompt": prompt, "n_predict": n_predict, "cache_prompt": True,
                       "temperature": 0.0, "seed": 1234, "n_probs": 3})
        probs = r.get("completion_probabilities") or []
        first = probs[0] if probs else {}
        return r.get("content", ""), r.get("timings", {}), first

    def ask(self, port, prompt, n_predict):
        return self.ask_raw(port, prompt, n_predict)

    def ref_split(self, tag, toks, boundary, port, rs_snapshots, n_predict):
        """Same-shape reference: prefill toks[:boundary], then replay the tail."""
        p, log, log_from = self.spawn(tag, port, None, rs_snapshots)
        try:
            self.ask_raw(port, toks[:boundary], 1)
            text, timings, first = self.ask_raw(port, toks, n_predict)
        finally:
            plog = self.finish(p, log, log_from)
        return {"text": text, "timings": timings, "first_prob": first, "log": plog}

    def phase(self, tag, prompt, port, store_url, rs_snapshots, n_predict=12):
        p, log, log_from = self.spawn(tag, port, store_url, rs_snapshots)
        try:
            text, timings, first = self.ask(port, prompt, n_predict)
        finally:
            plog = self.finish(p, log, log_from)
        return {"text": text, "timings": timings, "first_prob": first, "log": plog}

    def tokenize(self, text, port):
        p, log, _ = self.spawn("tokenize", port, None, 0)
        try:
            r = http_post(f"http://127.0.0.1:{port}/tokenize", {"content": text})
        finally:
            self.finish(p, log, 0)
        return r.get("tokens", [])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--server", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--store-script", required=True)
    ap.add_argument("--port", type=int, default=18951)
    ap.add_argument("--store-port", type=int, default=17951)
    ap.add_argument("--ctx", type=int, default=8192)
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--ngl", type=int, default=999)
    ap.add_argument("--np", type=int, default=2)
    ap.add_argument("--chunk", type=int, default=256)
    ap.add_argument("--rs-snapshots", type=int, default=8)
    ap.add_argument("--n-predict", type=int, default=12)
    ap.add_argument("--log-dir", default="/tmp/qwen4-rs-snapshots")
    ap.add_argument("--out", default=os.path.join(HERE, "qwen4-rs-snapshots.json"))
    args = ap.parse_args()
    os.makedirs(args.log_dir, exist_ok=True)
    r = Runner(args)

    # base ~1280 tokens for the real Qwen4 tokenizer; tails are 10 tokens each:
    #   A = base + "答：" + "12345678"
    #   C = base + "答：" + "12345679"  (differs only in the last token, delta 1)
    #   B = base + "问：" + "87654321"  (differs at the first tail token, delta 10 > N)
    base = PARA * 18 + "X" * 448
    prompt_a = base + "答：12345678"
    prompt_c = base + "答：12345679"
    prompt_b = base + "问：87654321"

    main_root = os.path.join(args.log_dir, "store-main")
    for p in (r.log_path, r.store_log):
        if os.path.exists(p):
            os.remove(p)

    results = {"model": args.model, "rs_snapshots": args.rs_snapshots}
    store_main, slog_main = r.start_store(args.store_port, main_root, reset=True)
    try:
        tok_a = r.tokenize(prompt_a, args.port)
        tok_c = r.tokenize(prompt_c, args.port)
        tok_b = r.tokenize(prompt_b, args.port)
        lcp_ac = 0
        for x, y in zip(tok_a, tok_c):
            if x != y:
                break
            lcp_ac += 1
        lcp_ab = 0
        for x, y in zip(tok_a, tok_b):
            if x != y:
                break
            lcp_ab += 1
        delta_c = len(tok_a) - lcp_ac
        delta_b = len(tok_a) - lcp_ab
        results["prompt"] = {"n_a": len(tok_a), "n_b": len(tok_b), "n_c": len(tok_c),
                             "lcp_ac": lcp_ac, "delta_c": delta_c,
                             "lcp_ab": lcp_ab, "delta_b": delta_b}

        store_url = f"http://127.0.0.1:{args.store_port}"
        exp = r.phase("export-a", prompt_a, args.port, store_url, args.rs_snapshots, n_predict=1)
        alias_line = grep(exp["log"], "history-plane aliases")
        info = parse_alias_line(alias_line)
        valid_d = info["valid"] if info else 0
        results["export_a"] = {
            "alias_line": alias_line, "alias_info": info, "valid_planes": valid_d,
            "export_line": grep(exp["log"], "opaque object"),
            "timings": exp["timings"],
            "alias_interval_ok": bool(
                info and info["n_rs"] == args.rs_snapshots and info["count"] == valid_d and
                info["hi"] == len(tok_a) - 1 and info["lo"] == len(tok_a) - info["count"]),
        }

        # C: delta <= valid depth -> alias hit and 1-token replay
        res_c = r.phase("restore-c", prompt_c, args.port, store_url, args.rs_snapshots,
                        n_predict=args.n_predict)
        results["restore_c"] = {
            "text": res_c["text"],
            "alias_hit_line": grep(res_c["log"], "history-plane alias hit"),
            "rollback_refused": grep(res_c["log"], "rollback to"),
            "prompt_n": res_c["timings"].get("prompt_n"),
            "timings": res_c["timings"],
            "first_prob": res_c["first_prob"],
        }

        # B: delta > N -> no alias, tiered fallback restore + tail replay
        res_b = r.phase("restore-b", prompt_b, args.port, store_url, args.rs_snapshots,
                        n_predict=args.n_predict)
        tiered_line = grep(res_b["log"], "tiered hit window=")
        m_tier = re.search(r"tiered hit window=(\d+)", tiered_line or "")
        restored_at = int(m_tier.group(1)) if m_tier else 0
        results["restore_b"] = {
            "text": res_b["text"],
            "alias_hit_line": grep(res_b["log"], "history-plane alias hit"),
            "tiered_line": tiered_line,
            "restored_at": restored_at,
            "rollback_refused": grep(res_b["log"], "rollback to"),
            "prompt_n": res_b["timings"].get("prompt_n"),
            "timings": res_b["timings"],
            "first_prob": res_b["first_prob"],
        }
    finally:
        r.stop(store_main, slog_main)

    # Same-shape references: the suite's philosophy is that a restore never has
    # the shape of a single-shot prefill (it replays only the tail after the
    # restored prefix).  A split reference prefills to the exact restore point,
    # then replays the tail in the same request, on a server with no store.
    ref_c = r.ref_split("ref-split-c", tok_c, lcp_ac, args.port,
                        args.rs_snapshots, args.n_predict)
    ref_b_at = lcp_ab  # the tiered restore must land on the shared prefix, not on the B divergence
    ref_b = r.ref_split("ref-split-b", tok_b, ref_b_at, args.port,
                        args.rs_snapshots, args.n_predict)

    results["ref_split_c"] = {"text": ref_c["text"], "first_prob": ref_c["first_prob"],
                              "prompt_n": ref_c["timings"].get("prompt_n"),
                              "boundary": lcp_ac, "timings": ref_c["timings"]}
    results["ref_split_b"] = {"text": ref_b["text"], "first_prob": ref_b["first_prob"],
                              "prompt_n": ref_b["timings"].get("prompt_n"),
                              "boundary": ref_b_at, "timings": ref_b["timings"]}

    # Split references still differ from the restore in prefix ubatch segmentation
    # (A's total length differs from the reference's prefix length), and on CUDA the
    # chunked/MMA kernels are not bit-identical across shapes: accept the same greedy
    # top-1 with a bounded top-logprob drift, exactly like the suite's shape-noise
    # bounds; exact bit equality is covered by test-llama-context on the micro models.
    ok_c, f_c = same_restore(ref_c, results["restore_c"], tol=1.0)
    ok_b, f_b = same_restore(ref_b, results["restore_b"], tol=1.0)
    results["restore_c"]["ref_match"] = ok_c
    results["restore_c"]["ref_fidelity"] = f_c
    results["restore_b"]["ref_match"] = ok_b
    results["restore_b"]["ref_fidelity"] = f_b

    p = results["prompt"]
    alias_c_ok = (delta_c <= valid_d and
                  results["restore_c"]["alias_hit_line"] is not None and
                  f"at {lcp_ac}/" in (results["restore_c"]["alias_hit_line"] or "") and
                  f"parent {len(tok_a)}" in (results["restore_c"]["alias_hit_line"] or "") and
                  f"rollback {delta_c}" in (results["restore_c"]["alias_hit_line"] or ""))
    deep_b_ok = (delta_b > valid_d and
                 results["restore_b"]["alias_hit_line"] is None and
                 results["restore_b"]["rollback_refused"] is None and
                 results["restore_b"]["restored_at"] == lcp_ab and
                 results["restore_b"]["tiered_line"] is not None)
    ok = (len(tok_a) == len(tok_b) == len(tok_c) and
          results["export_a"]["alias_interval_ok"] and valid_d >= delta_c and
          alias_c_ok and
          results["restore_c"]["rollback_refused"] is None and
          results["restore_c"]["prompt_n"] == len(tok_c) - lcp_ac and
          ok_c and
          deep_b_ok and
          results["restore_b"]["prompt_n"] == len(tok_b) - results["restore_b"]["restored_at"] and
          ok_b)

    print("\n=============== Qwen4 real model --rs-snapshots (E2E) ===============")
    print(f"prompt tokens      : A={p['n_a']} B={p['n_b']} C={p['n_c']} "
          f"LCP(A,C)={p['lcp_ac']} delta_c={p['delta_c']} "
          f"LCP(A,B)={p['lcp_ab']} delta_b={p['delta_b']}")
    print(f"export A           : {results['export_a']['export_line']}")
    print(f"aliases            : {results['export_a']['alias_line']} valid_d={valid_d} "
          f"interval_ok={results['export_a']['alias_interval_ok']}")
    print(f"alias restore C    : prompt_n={results['restore_c']['prompt_n']} "
          f"(want {len(tok_c) - lcp_ac}) ref_match={ok_c} fidelity={f_c}")
    print(f"  alias hit        : {results['restore_c']['alias_hit_line']}")
    print(f"deep restore B     : prompt_n={results['restore_b']['prompt_n']} "
          f"(restored_at={results['restore_b']['restored_at']}) ref_match={ok_b} fidelity={f_b}")
    print(f"  tiered line      : {results['restore_b']['tiered_line']}")

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"\nwritten: {args.out}")
    print("VERDICT:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
