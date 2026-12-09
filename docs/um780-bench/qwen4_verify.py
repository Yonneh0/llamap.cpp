import json, time, urllib.request

BASE = "http://127.0.0.1:8080"
FILLER = "The quick brown fox jumps over the lazy dog while the rack server hums steadily. "
CODEWORD = "ZEBRAFISH-42-UM780"

def chat(messages, max_tokens):
    body = json.dumps({"messages": messages, "max_tokens": max_tokens, "stream": False}).encode()
    req = urllib.request.Request(BASE + "/v1/chat/completions", data=body,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=900) as r:
        return json.loads(r.read().decode())

def spec_metrics():
    txt = urllib.request.urlopen(BASE + "/metrics", timeout=30).read().decode()
    out = {}
    for l in txt.splitlines():
        l = l.strip()
        if l.startswith("llamacpp:spec_decode_num"):
            k, v = l.rsplit(None, 1)
            out[k] = float(v)
    return out

def make_ctx(reps, needle=None, pos=0.0):
    text = " ".join([FILLER] * reps)
    if needle:
        words = text.split( " ")
        idx = int(len(words) * pos)
        words[idx:idx] = [needle]
        text = " ".join(words)
    return text

results = {}
t_start = time.time()

code = urllib.request.urlopen(BASE + "/health", timeout=10).getcode()
results["health"] = code
print("HEALTH", code)

ctx = make_ctx(950)
r = chat([{"role": "user", "content": ctx + "\nReply with OK only."}], 1)
t = r.get("timings", {})
pp = t.get("prompt_n", 0) / max(t.get("prompt_ms", 1), 1) * 1000
results["prefill"] = {"prompt_tokens": t.get("prompt_n"), "prompt_tps": round(pp, 1)}
print("PREFILL", json.dumps(results["prefill"]))

needle = "The secret codeword is " + CODEWORD + ". Remember it well."
for depth, pos in (("q25", 0.25), ("q75", 0.75)):
    ctx = make_ctx(1400, needle, pos)
    r = chat([{"role": "user", "content": ctx + "\nWhat is the secret codeword? Answer with the codeword only."}], 200)
    ans = r["choices"][0]["message"]["content"]
    ok = CODEWORD in ans
    results["needle_" + depth] = {"pass": ok}
    print("NEEDLE_" + depth, "PASS" if ok else "FAIL", ans.strip()[:60])

msgs = [
    {"role": "system", "content": "You are a precise agent. Answer using only the facts given."},
    {"role": "user", "content": "Fact sheet: cluster ALPHA has 3 compute engines. Cluster BETA has 5 compute engines. Cluster GAMMA has 7 compute engines."},
    {"role": "assistant", "content": "Understood. I have recorded the engine counts for ALPHA, BETA, and GAMMA."},
    {"role": "user", "content": "How many compute engines does BETA have? Answer with the number only."},
]
r = chat(msgs, 64)
a1 = r["choices"][0]["message"]["content"].strip()
msgs.append({"role": "assistant", "content": a1})
msgs.append({"role": "user", "content": "What is the total number of engines across all three clusters? Answer with the number only."})
r = chat(msgs, 64)
a2 = r["choices"][0]["message"]["content"].strip()
ok = ("5" in a1) and ("15" in a2)
results["agentic"] = {"pass": ok}
print("AGENTIC", "PASS" if ok else "FAIL", a1[:20], a2[:20])

DOMAINS = {
    "math": "Janet has 3 rows of 12 apples. She gives 5 apples to each of her 2 friends. How many apples does she have left? Think step by step.",
    "code": "Write a Python function fizzbuzz(n) that returns a list of strings from 1 to n using fizz, buzz, fizzbuzz rules. Include the full code.",
    "prose": "Write a detailed description of how a GPU inference server works. Be thorough.",
}
pre = spec_metrics()
for name, prompt in DOMAINS.items():
    r = chat([{"role": "user", "content": prompt}], 192)
    t = r.get("timings", {})
    tps = t.get("predicted_n", 0) / max(t.get("predicted_ms", 1), 1) * 1000
    post = spec_metrics()
    dd = post.get("llamacpp:spec_decode_num_draft_tokens_total", 0) - pre.get("llamacpp:spec_decode_num_draft_tokens_total", 0)
    da = post.get("llamacpp:spec_decode_num_accepted_tokens_total", 0) - pre.get("llamacpp:spec_decode_num_accepted_tokens_total", 0)
    dr = post.get("llamacpp:spec_decode_num_drafts_total", 0) - pre.get("llamacpp:spec_decode_num_drafts_total", 0)
    pre = post
    al = 1 + da / dr if dr else 0
    results["domain_" + name] = {"tps": round(tps, 1), "al": round(al, 2), "acc": round(da / dd, 3) if dd else 0}
    print("DOMAIN", name, round(tps, 1), "AL", round(al, 2), "acc", round(da / dd, 3) if dd else 0)

results["total_s"] = round(time.time() - t_start, 1)
print("SUMMARY_JSON")
print(json.dumps(results))
