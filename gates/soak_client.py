#!/usr/bin/env python3
"""One soak cycle against the candidate: mixed-concurrency burst or an 8x determinism probe (campaign soak_client.py)."""
import argparse, json, sys, threading, time, urllib.request

SHORT = "Briefly explain why the sky is blue during the day."
MEDIUM = ("Operating systems rely on several cooperating mechanisms to keep memory usage "
          "correct and efficient. Paging divides virtual address space into fixed-size pages "
          "and maps them onto physical frames through page tables that the hardware walks on "
          "every access. A translation lookaside buffer caches recent translations so most "
          "references never reach memory. When physical frames run out, the pager evicts cold "
          "pages to swap and reloads them on demand. Allocation, reference counting, copy-on-write "
          "and lazy zero-fill all build on these primitives. Explain how these pieces interact.")

def chat(url, model, prompt, max_tokens, timeout=600):
    body = json.dumps({"model": model, "messages": [{"role": "user", "content": prompt}],
                       "max_tokens": max_tokens, "temperature": 0}).encode()
    req = urllib.request.Request(url + "/v1/chat/completions", data=body,
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    try:
        r = urllib.request.urlopen(req, timeout=timeout)
        data = json.loads(r.read().decode())
        dt = time.time() - t0
        ch = data["choices"][0]
        txt = ch["message"]["content"] or ""
        u = data.get("usage", {})
        return {"ok": True, "dt": round(dt, 3), "text": txt, "finish": ch.get("finish_reason"),
                "out": u.get("completion_tokens"), "in": u.get("prompt_tokens")}
    except Exception as e:
        return {"ok": False, "dt": round(time.time() - t0, 3), "err": str(e)[:160]}

def burst(url, model, jobs):
    res = [None] * len(jobs)
    def fire(i):
        res[i] = chat(url, model, jobs[i][0], jobs[i][1])
    ts = [threading.Thread(target=fire, args=(i,)) for i in range(len(jobs))]
    for t in ts: t.start()
    for t in ts: t.join()
    return res

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--cycle", type=int, required=True)
    ap.add_argument("--golden", action="store_true")
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="Qwen3-30B-A3B-Instruct-2507")
    ap.add_argument("--prompt-file", required=True)
    a = ap.parse_args()
    amp = open(a.prompt_file).read().strip()
    rec = {"cycle": a.cycle, "ts": time.strftime("%T"), "kind": "golden" if a.golden else "burst"}
    bad = 0
    if a.golden:
        res = burst(a.url, a.model, [(amp, 32)] * 8)
        texts = [r.get("text", "") for r in res if r["ok"]]
        fails = sum(1 for r in res if not r["ok"])
        identical = len(texts) == 8 and len(set(texts)) == 1
        rec.update({"n": 8, "fails": fails, "identical": identical, "min_len": min([len(t) for t in texts]) if texts else 0,
                    "lat": [r["dt"] for r in res], "sample": (texts[0][:90] if texts else "")})
        bad = fails + (0 if identical else 1) + (0 if texts and min(len(t) for t in texts) >= 40 else 1)
    else:
        P = [1, 4, 8, 3, 6, 2, 5, 8][a.cycle % 8]
        jobs = []
        for i in range(P):
            p = [SHORT, MEDIUM, amp][(a.cycle + i) % 3]
            mt = [16, 32, 64, 48][(a.cycle + i) % 4]
            jobs.append((p, mt))
        res = burst(a.url, a.model, jobs)
        fails = sum(1 for r in res if not r["ok"])
        empty = sum(1 for r in res if r["ok"] and len(r["text"].strip()) == 0)
        lats = [r["dt"] for r in res if r["ok"]]
        toks = sum(r.get("out", 0) or 0 for r in res if r["ok"])
        rec.update({"P": P, "fails": fails, "empty": empty, "tok": toks,
                    "lat": lats, "max_lat": max(lats) if lats else None})
        bad = fails + empty
    with open(a.out, "a") as f:
        f.write(json.dumps(rec) + "\n")
    print(json.dumps(rec)[:220])
    sys.exit(2 if bad else 0)

if __name__ == "__main__":
    main()
