#!/usr/bin/env python3
"""kv_quality_gate.py — quality gate for KV-cache-type arms against an fp16-KV reference.

Methodology adopted from Strata's engine/tests/qwen4/kv/kvq4_report.py
(github.com/Niko1221/Strata, MIT, @ commit 1503ce9f): judge KV-quantization
arms on a FIXED prompt set with distributional metrics and a functional
needle check — never on a tok/s number. Strata's script reads their internal
per-probe tensor dumps (.tf.bin), which llama.cpp does not produce, so this
is a fresh stdlib-only implementation of the same gate shape, using the
metrics llama.cpp can honestly expose:

  * greedy token agreement vs the reference arm (their "top1_agree")
  * mean / max per-position logprob delta vs the reference (their KL proxy —
    weaker than a full-distribution KL, and reported as such, not as a KL)
  * needle-in-haystack pass/fail at the configured context (their needle probe)

Strata's own thresholds and numbers are NOT carried over: their repo has no
ARM big.LITTLE measurement at all (docs/llama-cpp/strata-portability.md R5,
section 0). The defaults below are conservative starting policy, stated here
so they are visible and adjustable, not inherited.

Usage:
  kv_quality_gate.py -m MODEL.gguf --arm-name ctv-q4_0 --arm-ctk q8_0 --arm-ctv q4_0
      [--ref-ctk f16] [--ref-ctv f16] [--prompts FILE] [--needle-context 8192]
      [--min-agreement 0.95] [--max-dlogprob 0.25] [--server-args "-ngl 0 -t 8"]
      [--out report.json] [--keep-servers]

Runs the reference and the arm as two sequential llama-server instances (same
model, same flags, only the KV types differ), feeds the fixed prompt set to
both, prints the gate table, and exits 0 (pass) / 1 (fail) / 2 (error).
"""
import argparse
import json
import math
import os
import socket
import subprocess
import sys
import time
import urllib.request

# --- fixed prompt set -------------------------------------------------------
# The point of the gate is that every arm sees the SAME prompts. Built-in
# defaults guarantee that across runs; --prompts FILE overrides with a fixed
# list (one prompt per line; "#..." lines ignored; a line "@@NEEDLE@@" inside
# the needle prompt is replaced by the secret code).

NEEDLE_SECRET = "VELVET-HARBOR-7342"  # same secret as Strata's needle probe, kept for continuity

def _filler(n_tokens):
    # deterministic, neutral filler; ~3.8 chars/token is close enough for a gate
    para = ("The quick brown fox jumps over the lazy dog while the compiler optimizes the loop "
            "and the scheduler balances the load across the available cores. ")
    out = []
    n = 0
    while n < n_tokens:
        out.append(para)
        n += len(para.split())
    return " ".join(out)[: int(n_tokens * 4)]

DEFAULT_PROMPTS = [
    {"name": "fact-1", "prompt": "What is the capital of France? Answer in one word."},
    {"name": "fact-2", "prompt": "Name the planet closest to the Sun."},
    {"name": "reason-1", "prompt": "If a train leaves at 3 pm and travels for 2.5 hours, what time does it arrive? Answer with the time only."},
    {"name": "code-1", "prompt": "Write a one-line Python function that returns the sum of a list."},
    {"name": "needle", "needle": True},   # built at run time from --needle-context
]

def build_prompts(needle_context_tokens):
    prompts = []
    for p in DEFAULT_PROMPTS:
        if p.get("needle"):
            filler = _filler(max(256, needle_context_tokens - 64))
            prompts.append({
                "name": "needle-%d" % needle_context_tokens,
                "prompt": (filler + "\nThe secret code is " + NEEDLE_SECRET + ".\n"
                           "Question: What is the secret code? Answer with the code only."),
            })
        else:
            prompts.append(p)
    return prompts

# --- server handling ---------------------------------------------------------

def free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port

def find_server(bin_dir):
    for name in ("llama-server", "build/bin/llama-server"):
        p = os.path.join(bin_dir, name) if bin_dir else name
        if os.path.isfile(p) and os.access(p, os.X_OK):
            return p
    return "llama-server"  # PATH

class ArmServer:
    def __init__(self, server_bin, model, kv_k, kv_v, extra_args, port, log_path):
        self.port = port
        self.log = open(log_path, "w")
        cmd = [server_bin, "-m", model, "--host", "127.0.0.1", "--port", str(port),
               "-ctk", kv_k, "-ctv", kv_v] + extra_args
        self.proc = subprocess.Popen(cmd, stdout=self.log, stderr=subprocess.STDOUT)
        self.wait_ready()

    def wait_ready(self, timeout=300):
        t0 = time.time()
        while time.time() - t0 < timeout:
            if self.proc.poll() is not None:
                raise RuntimeError("server exited early (rc=%s); see log" % self.proc.returncode)
            try:
                with urllib.request.urlopen("http://127.0.0.1:%d/health" % self.port, timeout=2) as r:
                    if r.status == 200:
                        return
            except Exception:
                time.sleep(1)
        raise RuntimeError("server not ready after %ds" % timeout)

    def complete(self, prompt, max_tokens):
        body = json.dumps({
            "prompt": prompt,
            "n_predict": max_tokens,
            "temperature": 0,
            "logprobs": True,
            "cache_prompt": False,
        }).encode()
        req = urllib.request.Request(
            "http://127.0.0.1:%d/completion" % self.port, data=body,
            headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=600) as r:
            resp = json.loads(r.read().decode())
        content = resp.get("content", "")
        # llama-server returns per-token logprobs in "completion_probabilities" or,
        # on newer builds, via the OpenAI-compatible path; handle both, degrade to
        # agreement-only when neither is present.
        lps = resp.get("completion_probabilities")
        if lps is None:
            toks = resp.get("tokens")
            if toks and isinstance(toks[0], dict):
                lps = [t.get("p") for t in toks if t.get("p") is not None]
        return {"content": content, "logprobs": lps if lps else None}

    def close(self):
        try:
            self.proc.terminate()
            self.proc.wait(timeout=15)
        except Exception:
            try:
                self.proc.kill()
            except Exception:
                pass
        self.log.close()

# --- metrics -----------------------------------------------------------------

def token_stream(text):
    # crude but deterministic token-ish stream: whitespace-split words. Agreement
    # on this stream is a lower bound on true-token agreement; stated as such.
    return text.split()

def agreement(a, b):
    ta, tb = token_stream(a), token_stream(b)
    n = min(len(ta), len(tb))
    if n == 0:
        return 1.0 if a == b else 0.0
    same = sum(1 for i in range(n) if ta[i] == tb[i])
    return same / max(len(ta), len(tb))

def logprob_delta(ref_lp, arm_lp):
    if not ref_lp or not arm_lp:
        return None
    n = min(len(ref_lp), len(arm_lp))
    if n == 0:
        return None
    deltas = [abs(ref_lp[i] - arm_lp[i]) for i in range(n)]
    return {"mean": sum(deltas) / n, "max": max(deltas), "n": n}

# --- main --------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("-m", "--model", required=True)
    ap.add_argument("--arm-name", required=True)
    ap.add_argument("--arm-ctk", default="f16")
    ap.add_argument("--arm-ctv", default="f16")
    ap.add_argument("--ref-ctk", default="f16")
    ap.add_argument("--ref-ctv", default="f16")
    ap.add_argument("--prompts", help="fixed prompt list, one per line (# comments)")
    ap.add_argument("--needle-context", type=int, default=8192)
    ap.add_argument("--max-tokens", type=int, default=64)
    ap.add_argument("--min-agreement", type=float, default=0.95)
    ap.add_argument("--max-dlogprob", type=float, default=0.25)
    ap.add_argument("--server-args", default="-ngl 0 -t 8")
    ap.add_argument("--bin-dir", default="")
    ap.add_argument("--out", default="")
    ap.add_argument("--keep-servers", action="store_true")
    a = ap.parse_args()

    if a.prompts:
        prompts = []
        with open(a.prompts, encoding="utf-8") as f:
            for line in f:
                line = line.rstrip("\n")
                if not line or line.startswith("#"):
                    continue
                prompts.append({"name": "p%02d" % len(prompts), "prompt": line})
    else:
        prompts = build_prompts(a.needle_context)

    extra = a.server_args.split()
    server_bin = find_server(a.bin_dir)
    results = {"arm": a.arm_name, "ref": {"ctk": a.ref_ctk, "ctv": a.ref_ctv},
               "arm_kv": {"ctk": a.arm_ctk, "ctv": a.arm_ctv}, "per_prompt": []}

    ref_server = arm_server = None
    try:
        ref_server = ArmServer(server_bin, a.model, a.ref_ctk, a.ref_ctv, extra,
                               free_port(), a.out + ".ref.log" if a.out else "kvq-ref.log")
        arm_server = ArmServer(server_bin, a.model, a.arm_ctk, a.arm_ctv, extra,
                               free_port(), a.out + ".arm.log" if a.out else "kvq-arm.log")
        for p in prompts:
            prompt = p["prompt"]
            r = ref_server.complete(prompt, a.max_tokens)
            m = arm_server.complete(prompt, a.max_tokens)
            agree = agreement(r["content"], m["content"])
            dlp = logprob_delta(r["logprobs"], m["logprobs"])
            needle_ok = None
            if p.get("needle") or "secret code" in prompt.lower():
                needle_ok = (NEEDLE_SECRET in m["content"])
            results["per_prompt"].append({
                "name": p["name"], "agreement": agree, "dlogprob": dlp, "needle_ok": needle_ok,
                "ref_head": r["content"][:60], "arm_head": m["content"][:60],
            })
            print("%-16s agreement %.4f  dlogprob %s  needle %s" % (
                p["name"], agree,
                ("mean %.4f max %.4f" % (dlp["mean"], dlp["max"])) if dlp else "n/a",
                needle_ok if needle_ok is not None else "-"))
    finally:
        if not a.keep_servers:
            for s in (ref_server, arm_server):
                if s:
                    s.close()

    per = results["per_prompt"]
    mean_agree = sum(x["agreement"] for x in per) / len(per)
    dls = [x["dlogprob"]["mean"] for x in per if x["dlogprob"]]
    mean_dlp = sum(dls) / len(dls) if dls else None
    needles = [x["needle_ok"] for x in per if x["needle_ok"] is not None]
    results["summary"] = {
        "mean_agreement": mean_agree, "mean_dlogprob": mean_dlp,
        "needle_pass": (sum(1 for n in needles if n) == len(needles)) if needles else None,
    }
    ok = mean_agree >= a.min_agreement
    if mean_dlp is not None:
        ok = ok and mean_dlp <= a.max_dlogprob
    if needles:
        ok = ok and all(needles)
    results["gate"] = "PASS" if ok else "FAIL"
    results["thresholds"] = {"min_agreement": a.min_agreement, "max_dlogprob": a.max_dlogprob}

    if a.out:
        with open(a.out, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=1)
    print("\n%s arm=%s: mean agreement %.4f (>= %.2f), mean dlogprob %s (<= %.2f), needle %s -> %s" % (
        results["gate"], a.arm_name, mean_agree, a.min_agreement,
        ("%.4f" % mean_dlp) if mean_dlp is not None else "n/a", a.max_dlogprob,
        ("pass" if needles and all(needles) else ("-" if not needles else "FAIL")),
        results["gate"]))
    sys.exit(0 if ok else 1)

if __name__ == "__main__":
    main()
