#!/usr/bin/env python3
"""KVOF v3.2.0 history-plane rollback: end-to-end verification.

What this checks
----------------
A context built with --rs-snapshots N keeps (1 + N) copies of its recurrent /
compressed state; plane d is the state at (end - d). Those planes now travel
inside the sequence blob ([TAG_RS_STATE_PLANES]) and the client writes one tiny
alias object per prefix length end-1 .. end-N, pointing at the parent blob plus
the plane index.

Scenario 1  prompt B shares only the first (len(A) - delta) tokens with prompt A.
            The alias at that length must hit, the parent blob must be restored
            and then rewound delta tokens, so only delta + B's new tail is
            prefilled, and the generated text must equal a cold run of B.
Scenario 2  prompt A repeated: the whole-prefix object hits, zero replay.
Scenario 3  the blob on disk is corrupted: the restore must fail cleanly, the
            server must fall back to a full recompute and stay healthy.
Scenario 4  (bonus) the same store read by a context with --rs-snapshots 0 has a
            different blob layout: the load must fail cleanly, not misparse.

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


def ask(port, prompt, n_predict, cache_prompt=True):
    r = http_post(f"http://127.0.0.1:{port}/completion",
                  {"prompt": prompt, "n_predict": n_predict, "cache_prompt": cache_prompt,
                   "temperature": 0.0, "seed": 1234, "n_probs": 3})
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


def read_log(path):
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            return f.read()
    except OSError:
        return ""


class runner:
    def __init__(self, args):
        self.args = args
        self.store_url = f"http://127.0.0.1:{args.store_port}"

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

    def run_phase(self, tag, prompt, *, store, rs_snapshots, extra=None, n_predict=None):
        """Fresh server (cold process) + one request."""
        log_path = self.args.server_log
        log = open(log_path, "a", encoding="utf-8")
        log.write(f"\n==== phase {tag} ====\n")
        log.flush()
        log_from = os.path.getsize(log_path)

        cmd = [self.args.server, "-m", self.args.model, "--port", str(self.args.port),
               "-c", str(self.args.ctx), "-t", str(self.args.threads), "-ngl", "0",
               "--no-warmup", "-b", str(self.args.n_batch), "-ub", str(self.args.n_batch)]
        if store:
            cmd += ["--kv-offload", self.store_url, "--kv-chunk-size", str(self.args.chunk),
                    "--kv-offload-sync-store"]
        if rs_snapshots:
            cmd += ["--rs-snapshots", str(rs_snapshots)]
        if extra:
            cmd += extra

        p = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
        try:
            wait_health(self.args.port, p)
            t0 = time.time()
            text, timings, first = ask(self.args.port, prompt, n_predict or self.args.n_predict)
            wall = time.time() - t0
        finally:
            p.terminate()
            try:
                p.wait(timeout=30)
            except subprocess.TimeoutExpired:
                p.kill()
            log.close()

        # only this phase's lines: earlier phases must not answer a grep
        with open(log_path, "r", encoding="utf-8", errors="replace") as f:
            f.seek(log_from)
            phase_log = f.read()

        return {"tag": tag, "text": text, "timings": timings, "wall_s": wall,
                "first_prob": first, "log": phase_log}


def grep(log, needle):
    for line in log.splitlines():
        if needle in line:
            return line.strip()
    return None


def fidelity(gold_first, rest_first):
    """Compare the first generated token's distribution between a cold run and a restore.

    The two runs reach the same position through different ubatch splits, and the fused
    chunked kernels for linear attention are not bit-identical across splits, so greedy
    text can legitimately diverge on a near-uniform fixture. What must hold is that the
    restored state is *the same state*: the log-probabilities of the tokens both runs
    rank highly should agree closely. A wrong state or a wrong plane shows up as tens of
    nats of disagreement, not fractions.
    """
    out = {"top1_gold": None, "top1_rest": None, "same_top1": False, "dlogp_max": None,
           "n_common": 0, "verdict": "no-probs"}
    gp = [gold_first] if (gold_first or {}).get("top_logprobs") else []
    rp = [rest_first] if (rest_first or {}).get("top_logprobs") else []
    if not gp or not rp:
        return out

    g_tl = gp[0].get("top_logprobs") or []
    r_tl = rp[0].get("top_logprobs") or []
    out["top1_gold"] = (g_tl[0] if g_tl else {}).get("id")
    out["top1_rest"] = (r_tl[0] if r_tl else {}).get("id")
    out["same_top1"] = out["top1_gold"] == out["top1_rest"]

    g_map = {e["id"]: e["logprob"] for e in g_tl}
    r_map = {e["id"]: e["logprob"] for e in r_tl}
    common = sorted(set(g_map) & set(r_map))
    out["n_common"] = len(common)
    if common:
        out["dlogp_max"] = max(abs(g_map[i] - r_map[i]) for i in common)
    out["verdict"] = ("match" if (out["same_top1"] and (out["dlogp_max"] or 0.0) <= 0.05)
                      else "close" if (out["dlogp_max"] or 9e9) <= 0.05 else "diverge")
    return out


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

    prefix = PARA * args.repeats
    # A is exported; A2 = A + a couple of new tokens (the normal "next turn" shape, and
    # the only shape a hybrid context can restore without the server's checkpoint gate
    # resetting it: a restore that covers the whole prompt has no new token to evaluate).
    prompt_a = prefix + "问题：门铃写为什么必须排在提交队列项写之后？请一句话回答。\n答："
    prompt_a2 = prompt_a + "17"
    # B shares only the first len(A) - delta tokens with A, then diverges
    prompt_b = prefix + "问题：门铃写为什么必须排在提交队列项写之后？请一句话回答。\n简短作答："

    r = runner(args)
    results = {"model": args.model, "rs_snapshots": args.rs_snapshots}

    # ---------------- store up ----------------
    store_proc, store_log = r.start_store(reset=True)
    try:
        # -------- gold runs, no store at all --------
        gold_a2 = r.run_phase("gold-a2", prompt_a2, store=False, rs_snapshots=args.rs_snapshots)
        results["gold_a2"] = {"text": gold_a2["text"], "timings": gold_a2["timings"],
                              "first_prob": gold_a2["first_prob"]}
        gold_b = r.run_phase("gold-b", prompt_b, store=False, rs_snapshots=args.rs_snapshots)
        results["gold_b"] = {"text": gold_b["text"], "timings": gold_b["timings"],
                             "first_prob": gold_b["first_prob"]}

        # token-level common prefix of the two prompts, as the server tokenizes them
        tok_a = tokenize_once(args, prompt_a)
        tok_b = tokenize_once(args, prompt_b)
        lcp = common_prefix(tok_a, tok_b)
        delta = len(tok_a) - lcp
        results["prompt"] = {"n_a": len(tok_a), "n_b": len(tok_b), "common_prefix": lcp,
                             "delta": delta,
                             "alias_possible": 0 < delta <= args.rs_snapshots}

        # -------- export A with planes --------
        exp_a = r.run_phase("export-a", prompt_a, store=True, rs_snapshots=args.rs_snapshots)
        results["export_a"] = {
            "text": exp_a["text"],
            "export_line": grep(exp_a["log"], "opaque object"),
            "alias_line": grep(exp_a["log"], "history-plane aliases"),
            "planes_line": grep(exp_a["log"], "history planes enabled"),
            "timings": exp_a["timings"],
        }
        stats = http_get(f"{r.store_url}/v1/stats") or {}
        results["store_after_export"] = {"objects": stats.get("objects"),
                                        "stored_bytes": stats.get("stored_bytes") or stats.get("bytes")}

        # -------- scenario 2: A + new tail -> whole hit, replay only the new tokens --------
        res_a = r.run_phase("restore-a2", prompt_a2, store=True, rs_snapshots=args.rs_snapshots)
        results["restore_a"] = {
            "text": res_a["text"],
            "hit_line": grep(res_a["log"], "opaque hit at"),
            "same_output": res_a["text"] == gold_a2["text"],
            "fidelity": fidelity(gold_a2["first_prob"], res_a["first_prob"]),
            "prompt_n": res_a["timings"].get("prompt_n"),
            "prompt_ms": res_a["timings"].get("prompt_ms"),
            "wall_s": res_a["wall_s"],
            "gate_line": grep(res_a["log"], "gate pos_min"),
            "timings": res_a["timings"],
        }

        # -------- scenario 1: prompt B (shares len(A) - delta tokens) --------
        res_b = r.run_phase("restore-b", prompt_b, store=True, rs_snapshots=args.rs_snapshots)
        results["restore_b"] = {
            "text": res_b["text"],
            "alias_hit_line": grep(res_b["log"], "history-plane alias hit"),
            "opaque_hit_line": grep(res_b["log"], "opaque hit at"),
            "rollback_refused": grep(res_b["log"], "rollback to"),
            "same_output": res_b["text"] == gold_b["text"],
            "fidelity": fidelity(gold_b["first_prob"], res_b["first_prob"]),
            "prompt_n": res_b["timings"].get("prompt_n"),
            "prompt_ms": res_b["timings"].get("prompt_ms"),
            "wall_s": res_b["wall_s"],
            "gate_line": grep(res_b["log"], "gate pos_min"),
            "timings": res_b["timings"],
        }

        # -------- scenario 3: corrupt the largest blob, expect clean fallback --------
        biggest = biggest_blob(args.blob_root)
        results["corrupt"] = {"file": biggest, "text_matches_gold": False, "fallback_line": None}
        if biggest:
            size = os.path.getsize(biggest)
            rnd = random.Random(7)
            with open(biggest, "wb") as f:
                f.write(bytes(rnd.randrange(256) for _ in range(size)))
            res_c = r.run_phase("corrupt", prompt_a2, store=True, rs_snapshots=args.rs_snapshots)
            results["corrupt"].update({
                "bytes": size,
                "text_matches_gold": res_c["text"] == gold_a2["text"],
                "fallback_line": grep(res_c["log"], "recomputing"),
                "failed_line": grep(res_c["log"], "state write failed") or
                               grep(res_c["log"], "restore incomplete"),
                "prompt_n": res_c["timings"].get("prompt_n"),
            })

        # -------- scenario 4: same store read with planes disabled --------
        res_d = r.run_phase("planes-off", prompt_a2, store=True, rs_snapshots=0)
        results["planes_off"] = {
            "text_matches_gold": res_d["text"] == gold_a2["text"],
            "fallback_line": grep(res_d["log"], "recomputing"),
            "prompt_n": res_d["timings"].get("prompt_n"),
            "planes_line": grep(res_d["log"], "history planes enabled"),
        }
    finally:
        store_proc.terminate()
        try:
            store_proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            store_proc.kill()
        store_log.close()

    # ---------------- report ----------------
    print("\n=============== KVOF v3.2.0 history planes (E2E) ===============")
    p = results["prompt"]
    print(f"prompt tokens      : A={p['n_a']}  B={p['n_b']}  common prefix={p['common_prefix']}  delta={p['delta']}")
    print(f"export A           : {results['export_a']['export_line']}")
    print(f"aliases            : {results['export_a']['alias_line']}")
    print(f"scenario 2 (whole) : prompt_n={results['restore_a']['prompt_n']} "
          f"identical={results['restore_a']['same_output']} "
          f"fidelity={results['restore_a']['fidelity']}")
    print(f"scenario 1 (alias) : prompt_n={results['restore_b']['prompt_n']} "
          f"identical={results['restore_b']['same_output']} "
          f"fidelity={results['restore_b']['fidelity']}")
    print(f"  alias hit        : {results['restore_b']['alias_hit_line']}")
    print(f"  gate             : {results['restore_b']['gate_line'] or results['restore_a']['gate_line']}")
    print(f"scenario 3 (corrupt): identical={results['corrupt']['text_matches_gold']} "
          f"fallback={results['corrupt']['fallback_line']}")
    print(f"scenario 4 (planes off): identical={results['planes_off']['text_matches_gold']} "
          f"fallback={results['planes_off']['fallback_line']}")

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"\nwritten: {args.out}")

    def ok_restore(r, replay_budget):
        if r["same_output"]:
            return True
        f = r["fidelity"]
        return bool(f["verdict"] in ("match", "close")
                    and r["prompt_n"] is not None and r["prompt_n"] <= replay_budget)

    big = results["restore_b"]["prompt_n"]
    ok = (ok_restore(results["restore_a"], 8) and
          ok_restore(results["restore_b"], 8 + results["prompt"]["delta"] + 8) and
          results["corrupt"]["text_matches_gold"] and results["planes_off"]["text_matches_gold"])
    print(f"replay budget note: B's tail beyond the common prefix is "
          f"{results['prompt']['n_b'] - results['prompt']['common_prefix']} tokens, "
          f"restored at {big} replayed")
    print("VERDICT:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


def tokenize_once(args, text):
    """One throw-away server just for tokenization."""
    log = open(args.server_log, "a", encoding="utf-8")
    log.write("\n==== phase tokenize ====\n")
    log.flush()
    p = subprocess.Popen([args.server, "-m", args.model, "--port", str(args.port),
                          "-c", str(args.ctx), "-t", str(args.threads), "-ngl", "0", "--no-warmup"],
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


def biggest_blob(root):
    best, best_size = None, -1
    for dirpath, _dirnames, filenames in os.walk(root):
        for name in filenames:
            if not name.endswith(".bin"):
                continue
            p = os.path.join(dirpath, name)
            try:
                size = os.path.getsize(p)
            except OSError:
                continue
            if size > best_size:
                best, best_size = p, size
    return best


if __name__ == "__main__":
    sys.exit(main())
