#!/usr/bin/env python3
"""Fixed-concurrency burst: R rounds of C concurrent greedy requests (short prompt, max_tokens). Reports out-tok/s.
Writes a JSON summary to --out; exit 0 only if every request in every round succeeded."""
import argparse, json, sys, threading, time, urllib.request

def chat(url, model, prompt, max_tokens, timeout=900):
    body = json.dumps({"model": model, "messages": [{"role": "user", "content": prompt}],
                       "max_tokens": max_tokens, "temperature": 0}).encode()
    req = urllib.request.Request(url + "/v1/chat/completions", data=body, headers={"Content-Type": "application/json"})
    t0 = time.time()
    try:
        data = json.loads(urllib.request.urlopen(req, timeout=timeout).read().decode()); dt = time.time() - t0
        u = data.get("usage", {}); ch = data["choices"][0]
        return {"ok": True, "dt": dt, "out": u.get("completion_tokens"), "in": u.get("prompt_tokens"), "text": (ch["message"]["content"] or "")}
    except Exception as e:
        return {"ok": False, "dt": time.time() - t0, "err": str(e)[:160]}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--concurrency", type=int, default=32)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--max-tokens", type=int, default=32)
    ap.add_argument("--prompt", default="Briefly explain why the sky is blue during the day.")
    ap.add_argument("--model", default="Qwen3-30B-A3B-Instruct-2507")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(); recs = []
    for r in range(a.rounds):
        res = [None] * a.concurrency
        def fire(i): res[i] = chat(a.url, a.model, a.prompt, a.max_tokens)
        ts = [threading.Thread(target=fire, args=(i,)) for i in range(a.concurrency)]
        t0 = time.time(); [t.start() for t in ts]; [t.join() for t in ts]; wall = time.time() - t0
        ok = [x for x in res if x["ok"]]; toks = sum(x["out"] or 0 for x in ok)
        rec = {"round": r, "wall": wall, "ok": len(ok), "fails": a.concurrency - len(ok), "out_tokens": toks,
               "tok_s": toks / wall if wall else 0.0,
               "p50_lat": sorted(x["dt"] for x in ok)[len(ok) // 2] if ok else None}
        recs.append(rec)
        print(f"round {r}: {len(ok)}/{a.concurrency} ok, {toks} tok in {wall:.1f}s = {rec['tok_s']:.1f} tok/s", flush=True)
    good = [x for x in recs if x["fails"] == 0]
    summary = {"concurrency": a.concurrency, "rounds": a.rounds, "max_tokens": a.max_tokens, "per_round": recs,
               "tok_s_best": max((x["tok_s"] for x in good), default=None),
               "tok_s_median": sorted(x["tok_s"] for x in good)[len(good) // 2] if good else None,
               "fails_total": sum(x["fails"] for x in recs)}
    json.dump(summary, open(a.out, "w"), indent=1)
    print("SUMMARY", json.dumps({k: summary[k] for k in ("tok_s_median", "tok_s_best", "fails_total")}))
    sys.exit(0 if summary["fails_total"] == 0 else 2)

if __name__ == "__main__":
    main()
