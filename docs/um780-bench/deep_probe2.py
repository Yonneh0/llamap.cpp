import json, sys, time, urllib.request
BASE = "http://127.0.0.1:8080"
FILLER = "The quick brown fox jumps over the lazy dog while the rack server hums steadily. "
TARGET = int(sys.argv[1]) if len(sys.argv) > 1 else 2000
MAXGEN = int(sys.argv[2]) if len(sys.argv) > 2 else 1024
TAIL = "\n\nUsing everything above purely as a style reference, write a very long, detailed essay of at least two thousand words on the complete history of computation, from abaci to quantum computers. Do not summarize and do not stop early."
def chat(messages, max_tokens):
    body = json.dumps({"messages": messages, "max_tokens": max_tokens, "stream": False}).encode()
    req = urllib.request.Request(BASE + "/v1/chat/completions", data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=1500) as r:
        return json.loads(r.read().decode())
def spec():
    txt = urllib.request.urlopen(BASE + "/metrics", timeout=30).read().decode()
    out = {}
    for l in txt.splitlines():
        l = l.strip()
        if l.startswith("llamacpp:spec_decode_num"):
            k, v = l.rsplit(None, 1)
            out[k] = float(v)
    return out
need = TARGET // 10
text = (FILLER + " ") * need
pre = spec()
t0 = time.time()
r = chat([{"role": "user", "content": text + TAIL}], MAXGEN)
wall = time.time() - t0
t = r.get("timings", {})
pp = t.get("prompt_n", 0) / max(t.get("prompt_ms", 1), 1) * 1000
tg = t.get("predicted_n", 0) / max(t.get("predicted_ms", 1), 1) * 1000
post = spec()
dd = post.get("llamacpp:spec_decode_num_draft_tokens_total", 0) - pre.get("llamacpp:spec_decode_num_draft_tokens_total", 0)
da = post.get("llamacpp:spec_decode_num_accepted_tokens_total", 0) - pre.get("llamacpp:spec_decode_num_accepted_tokens_total", 0)
dr = post.get("llamacpp:spec_decode_num_drafts_total", 0) - pre.get("llamacpp:spec_decode_num_drafts_total", 0)
fin = r.get("choices", [{}])[0].get("finish_reason")
print(json.dumps({"target": TARGET, "prompt_n": t.get("prompt_n"), "prefill_tps": round(pp, 1), "gen_n": t.get("predicted_n"), "decode_tps": round(tg, 1), "al": round(1 + da / dr, 2) if dr else 0, "acc": round(da / dd, 3) if dd else 0, "finish": fin, "wall_s": round(wall, 1)}))
