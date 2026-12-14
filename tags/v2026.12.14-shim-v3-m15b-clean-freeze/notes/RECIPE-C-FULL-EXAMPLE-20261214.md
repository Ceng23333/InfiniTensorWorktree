# FULL EXAMPLE — Recipe C post-integration (productive entry, one observe end-to-end)

# 2026-12-14 · tj-112 · shim-v3 · driver md5 58c5757d… · companion to
# notes/QUICKSTART-shimming-generic-20261214.md (Recipe C).
# Provenance: stage outputs are RECORDED (the 2026-12-14 09:31 GENERIC observe,
# artifacts/gg/ggm2_20261214/ggm2_ob1.out + probe json; the CPU check ran live
# during the GG-M3 ladder, artifacts/gg/ni_cpu_check_20261214.json). The one
# line marked [post-integration] is deterministic on this surface (dense =
# complete) — the first live post-ladder observe will capture it verbatim.

## 0. The command (the whole example is this one invocation)

```bash
source /private/zenghua/worktrees-xstream-20261207/env_v3.sh
cd /private/zenghua/worktrees-xstream-20261207/shim-v3
INFINITORCH_M15_TP_CAPTURE=1 INFINITORCH_M15_TP_GENERIC=1 \
  bash tests/shim_tp4_observe.sh
```

The driver internally: preflight (pkill + ht-smi tenant check, fail-closed) →
server up (`--model-backend shim`, TP4 cards 0–3; workers run the GENERIC
startup: rope assert → 36-graph capture → parity probe) → R-H′ proofs →
probe (10 req) → diag + sanity re-check → **NI ledger audit** → autohelix
request doc.

## 1. The run transcript (recorded 09:31:51–09:35:25 +08; wall = server
#    bring-up incl. the generic startup capture, ~3m30s)

```text
== preflight 09:31:51
preflight clean
== server up 09:31:56 tp=4 trace=0
== R-H' genuine-4-rank proofs 09:34:42
proofs OK: mem(0-3)=[10099, 10099, 10099, 10099] mem(4-7)=[863, 863, 863, 863] ranks=[0, 1, 2, 3]
== probe 09:34:42
diag_served_model=Qwen3-8B
diag_requests=10
diag_errors=0
diag_total_tokens=1280
##autohelix[shim_tp4_decode_ms_tok=17.4648]
diag_decode_p90_ms=17.5874
diag_tp=4
diag_ranks_live=4
diag_capture=1
diag_kernel_bound=0
diag_arm=fallback
diag_ni_rows=0                       # [post-integration] THE Recipe C line:
                                     # dense surface complete → 0 rows expected
SHIMTP4_OBSERVE_DONE rc=0 09:35:25
```

Server-log gate lines from the same run (the GENERIC startup, all 4 ranks):
`TP_GENERIC rank=N: G-A rope-table assert OK p=0/1/127/255/4095 win=4096` →
`G-B startup capture done graphs=36 win=4096 wall=0.3s` → `G-C probe
p=8/96/128 tok_match=True` → `G-C parity probe done matches=3/3`; every decode
step `branch=generic`; 0 capture/lazy lines in traffic.

## 2. What the integration left behind (the ledger)

```bash
ls logs/shimtp4/ni_ledger_<TAG>.jsonl     # armed by default (md5 58c5757d driver)
# diag says 0 rows; the read-back for the record:
/opt/conda/bin/python - <<'EOF'
from infinitorch.ni import summarize
rows = summarize("logs/shimtp4/ni_ledger_<TAG>.jsonl")
print(rows)        # → []  (the clean-surface proof; the M15 "0 declines" discipline)
EOF
```

## 3. When rows > 0 — reading a real structured decline

A row is a real NI signal caught on the path. Read it with the same tool;
the fields are the whole story (real historical example, from the G-R rerun's
ledger — `artifacts/m15/m15_gr_20261212/m15_ni_ledger.jsonl`):

```json
{"surface": "engine", "op": "moe", "kind": "feature", "cls": "",
 "reason": "MoE not implemented on the captured engine",
 "hint": "captured_tp serves dense Qwen3 only; MoE models are declined at ATTACH …"}
```

```bash
/opt/conda/bin/python - <<'EOF'
from infinitorch.ni import summarize
for r in summarize("logs/shimtp4/ni_ledger_<TAG>.jsonl"):
    print(r["surface"], r["op"], "hits=%d" % r["hits"], "| hint:", r["hint"])
EOF
# diag_ni_rows > 0 is DIAGNOSTIC — the observe still reports its verdict;
# the row tells you WHICH surface/op declined and WHAT TO BUILD (hint).
```

## 4. The CPU-only validation (recorded live 2026-12-14, DURING the ladder —
#    no cards, no server, measured phases untouched)

```bash
source /private/zenghua/worktrees-xstream-20261207/env_v3.sh
cd /private/zenghua/worktrees-xstream-20261207
/opt/conda/bin/python shim-v3/tests/gg_ni_cpu_check.py
```

```json
{
 "stages": [
  {"stage": "machinery", "ok": true, "surface": "device", "op": "cpu",
   "kind": "feature", "ledger_roundtrip": "throw → row → deduped summary OK"},
  {"stage": "serve_surface", "ok": true, "flip_intact": true,
   "bare_torch_import": false,
   "bridge_ops_used": ["cat", "silu"],
   "bridge_ops_unsanctioned": [],
   "ni_class_ops": 0}
 ],
 "verdict": "PASS — NI machinery live on host; served model file: flip intact, 0 NI-class bridge ops → serve-run ledger must read diag_ni_rows=0"
}
```

Interpretation: stage 1 proves the ledger machinery end-to-end on this host;
stage 2 proves the SERVED FILE is surface-complete (0 NI-class ops) — which
is WHY `diag_ni_rows=0` is the expected record on every productive observe.

## 5. Raw evidence index

- observe transcript + probe jsons: `artifacts/gg/ggm2_20261214/` (driver outs
  `ggm2_ob{1,2,3}.out` — recorded pre-integration; `diag_ni_rows` line above is
  the integrated addition, deterministic per §4 stage 2)
- CPU check artifact: `artifacts/gg/ni_cpu_check_20261214.json`
- integrated driver: `tests/shim_tp4_observe.sh` (md5 `58c5757d…`)
- real-throws ledgers (other surfaces): `artifacts/m12/m12_moe_ni_gate_20261211/`
  (241 rows — the Qwen3-MoE 30B worked example), `artifacts/m14/m14_cp_backend_gate_20261212/m14_ni_ledger.jsonl`
  and `artifacts/m15/m15_gr_20261212/m15_ni_ledger.jsonl` (attach declines)
