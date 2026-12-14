"""M15 G-R R2' verdict — probe p50 vs the M11 client-side anchor band."""
import json
import sys

ANCHOR = 28.99  # M11 A/B graph-on, client-side streaming accounting
d = json.load(open(sys.argv[1]))
p50 = d.get("decode_ms_per_tok_p50")
ok = bool(p50 and p50 <= ANCHOR * 1.10 and d.get("requests") == 10
          and d.get("errors") == 0 and d.get("total_tokens") == 1280)
d["m15_gr_r2"] = {"ok": ok, "anchor": ANCHOR, "band_max": round(ANCHOR * 1.10, 2),
                  "verdict": "PASS" if ok else "FAIL"}
json.dump(d, open(sys.argv[1], "w"), indent=1)
print(f"G-R R2': p50={p50} band<={ANCHOR * 1.10} -> "
      f"{'PASS' if ok else 'FAIL'}")
sys.exit(0 if ok else 1)
