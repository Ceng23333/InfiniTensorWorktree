#!/usr/bin/env python
"""Mock-engine test for tests/m11_cp_tp4_server.py -- CPU only, no GPU touched.

Exercises the pure-python parts of the CP-TP4 served server before its first
unattended run: thread/rank orchestration (_stream_captured/_stream_eager), span
bookkeeping (warm_to), parity verdict, per-request accounting + flags (lazy
builds, EOS handling, votes), fail-closed path, stats document, ht-smi parser,
and the real HTTP surface (health / admin / v1 endpoints) with 4 stub ranks.
"""
import importlib.util
import json
import os
import sys
import threading
import time
import urllib.request

SRV = "/private/zenghua/worktrees-xstream-20261207/shim-v3/tests/m11_cp_tp4_server.py"
os.environ["EVAL_CP_TP4_LATENCY_OUT"] = "/tmp/m11_mock_latency.json"
os.environ["CP_TP4_IGNORE_EOS"] = "1"
sys.argv = ["m11_cp_tp4_server.py", "0"]        # port unused unless we start HTTPServer

import torch  # noqa: E402

spec = importlib.util.spec_from_file_location("srv", SRV)
srv = importlib.util.module_from_spec(spec)
spec.loader.exec_module(srv)

# ---- no device access from this test ----
torch.cuda.set_device = lambda dev=None: None
torch.cuda.memory_reserved = lambda dev=None: 0
srv.os.kill = lambda pid, sig: None             # fail-closed path must not kill the test

FAILS = []


def check(name, cond, extra=""):
    print(("PASS " if cond else "FAIL ") + name + ("  " + str(extra) if extra else ""), flush=True)
    if not cond:
        FAILS.append(name)


_SB = threading.Barrier(4)
_SL = threading.Lock()
STATE = {"eos_at": None, "raise_rank": None}


def nxt(tok, s):
    return (tok * 7 + s * 13) % 1000 + 5


def lg_of(t):
    """(1, V) logits whose argmax is token t -- a real token id, never index 0."""
    x = torch.full((1, 151946), -1.0)
    x[0, t] = 1.0
    return x


class Stub:
    L = 36
    _SPAN_BARRIER = _SB            # what the server's fail path looks up on type(models[r])

    def __init__(self, r):
        self.rank, self.torch_dev, self._gat_hi, self.gat = r, "cuda:%d" % (4 + r), -1, {}
        self.gA, self.gB, self.gC = [None] * self.L, [None] * self.L, None
        self.prefills = 0

    def _build_attn_graphs(self, hi):
        if hi <= self._gat_hi:            # module contract: early return BEFORE the barrier
            return
        _SB.wait()
        if STATE.get("raise_in_build_rank") == self.rank:
            raise RuntimeError("stub rank died inside span build")
        with _SL:
            if hi <= self._gat_hi:
                _SB.wait()
                return
            for si in range(self._gat_hi + 1, hi + 1):
                for li in range(self.L):
                    self.gat[(li, si)] = object()
                    time.sleep(0.0002)
            self._gat_hi = hi
        _SB.wait()

    def prefill(self, ids):
        self.prefills += 1
        time.sleep(0.005)
        return lg_of(nxt(ids[-1], len(ids))), {"len": len(ids)}

    def seed_cache(self, caches):
        return caches["len"]

    def forward(self, toks, caches):
        s = caches["len"]
        caches["len"] += 1
        time.sleep(0.0005)
        t = nxt(toks[0], s)
        if STATE.get("diverge_eager"):          # negative test: eager path off by one
            t += 1
        if STATE["eos_at"] is not None and s == STATE["eos_at"]:
            t = 151643
        return lg_of(t)

    def decode_step(self, tok, s):
        if s > self._gat_hi:
            self._build_attn_graphs(min(s + srv.GAT_SPAN, srv.MAXLEN - 1))
        if STATE["raise_rank"] == self.rank and s == STATE.get("raise_at"):
            raise RuntimeError("stub rank failure")
        time.sleep(0.0005)
        t = nxt(tok, s)
        if STATE["eos_at"] is not None and s == STATE["eos_at"]:
            t = 151643
        return lg_of(t)


class StubTok:
    def __call__(self, prompt):
        return {"input_ids": [1 + (i * 3) % 900 for i in range(len(prompt))]}

    def decode(self, toks):
        return "<%d toks>" % len(toks)


srv.models = [Stub(r) for r in range(4)]
srv.TOK = StubTok()

# ---- 1. span bookkeeping: warm covers the target, boundaries advance by GAT_SPAN+1 ----
t0 = time.perf_counter()
w = srv.warm_to(200)
check("warm covers target", w["positions_covered"] >= 200, (w["positions_covered"], w["gat_hi"]))
check("warm graphs = positions x layers", w["attn_graphs_per_rank"] == [w["positions_covered"] * 36] * 4, w["attn_graphs_per_rank"])
check("warm zero fallbacks", not any(w["attn_eager_fallbacks_per_rank"]), w["attn_eager_fallbacks_per_rank"])
check("warm ranks agree", len({m._gat_hi for m in srv.models}) == 1)
w2 = srv.warm_to(200)                              # idempotent no-op
check("warm idempotent", w2["positions_covered"] == w["positions_covered"] and w2["per_rank"][0]["spans"] == 0)

# ---- 2. parity probe (identical stub streams) ----
p = srv.parity_probe("t", [1, 2, 3, 4], 16, False)
check("parity bitwise", p["bitwise_vs_eager_tokens"] is True and p["votes_match"] is True and p["steps_compared"] == 15, p["captured_tokens"][:4])
STATE["eos_at"] = 6                                # both streams emit EOS at s=6 (honoured)
p = srv.parity_probe("t-eos", [1, 2, 3, 4], 16, False)
check("parity with EOS stop (short steps)", p["bitwise_vs_eager_tokens"] is True and 0 < p["steps_compared"] < 15, p["steps_compared"])
check("parity stream is real (non-degenerate tokens)", len(set(p["captured_tokens"])) >= 3 and p["captured_tokens"][-1] == 151643, p["captured_tokens"])
STATE["eos_at"] = None
STATE["diverge_eager"] = True                     # NEGATIVE: the gate must be able to fail
p = srv.parity_probe("t-diverge", [1, 2, 3, 4], 16, False)
STATE["diverge_eager"] = None
check("parity gate FAILS on divergent eager stream", p["bitwise_vs_eager_tokens"] is False, p["first"] if "first" in p else "")

# ---- 3. request accounting ----
srv.REQS.clear()
toks, P = srv._generate("abcd", 32, True)
r = srv.REQS[-1]
check("request tokens", len(toks) == 32 and r["nsteps"] == 31 and r["gen_tokens"] == 32 and P == 4, (len(toks), r["nsteps"]))
check("request votes", r["votes_match"] is True)
check("request decode metric", isinstance(r["decode_ms_per_tok"], float) and r["decode_ms_per_tok"] > 0, r["decode_ms_per_tok"])
check("request no lazy build (warmed)", r["lazy_positions"] == 0, r["lazy_positions"])
toks, P = srv._generate("x" * 400, 32, True)       # positions 400..430 -> beyond the warmed 262
r = srv.REQS[-1]
check("lazy build flagged", r["lazy_positions"] > 0 and r["votes_match"] is True, (r["lazy_positions"], P))
check("lazy boundaries = decode_step contract", all(m._gat_hi == min(400 + srv.GAT_SPAN, srv.MAXLEN - 1) for m in srv.models), [m._gat_hi for m in srv.models])

# ---- 4. EOS semantics (prompt "ab": decode steps at s = 2, 3, ...; EOS produced at s = 7) ----
STATE["eos_at"] = 7
srv.REQS.clear()
toks, P = srv._generate("ab", 32, True)
r = srv.REQS[-1]
check("ignore_eos suppresses EOS", r["eos_suppressed"] == 1 and r["gen_tokens"] == 32, (r["eos_suppressed"], r["gen_tokens"]))
srv.REQS.clear()
toks, P = srv._generate("ab", 32, False)
r = srv.REQS[-1]
check("eos honoured when not ignored", r["stopped_early"] is True and r["gen_tokens"] == 7, r["gen_tokens"])
STATE["eos_at"] = None

# ---- 5. fail closed: one rank raises -> request errors, co-ranks do not hang ----
srv.REQS.clear()
STATE.update(raise_rank=2, raise_at=5)
t0 = time.perf_counter()
try:
    srv._generate("ab", 32, True)
    check("fail-closed raises", False)
except RuntimeError as e:
    check("fail-closed raises", True, "in %.1fs" % (time.perf_counter() - t0))
check("fail-closed recorded", len(srv.REQS) == 1 and "error" in srv.REQS[0], srv.REQS[0].get("error", "")[:90])
check("fail-closed fast (barrier aborted)", time.perf_counter() - t0 < 60, "%.1fs" % (time.perf_counter() - t0))
STATE.update(raise_rank=None, raise_at=None)

# ---- 5b. fail closed when a rank dies INSIDE a span build: co-ranks are parked on the
#          module's class-level span barrier (threading.Barrier, NO timeout). The server's
#          fail path must break that barrier too, or it hangs until JOIN_TIMEOUT (1 h). ----
srv.REQS.clear()
STATE["raise_in_build_rank"] = 1
t0 = time.perf_counter()
try:
    srv._generate("q" * 500, 16, True)            # first step s=500 > _gat_hi -> span build
    check("fail-closed on death in span build", False)
except RuntimeError:
    check("fail-closed on death in span build", True, "in %.1fs" % (time.perf_counter() - t0))
check("span-build death recorded", len(srv.REQS) == 1 and "error" in srv.REQS[0], srv.REQS[0].get("error", "")[:90])
check("span-build death fast (no 1h hang)", time.perf_counter() - t0 < 60, "%.1fs" % (time.perf_counter() - t0))
STATE["raise_in_build_rank"] = None
# the real server exits after this; the test re-syncs the stubs and fits a fresh span barrier
_himax = max(m._gat_hi for m in srv.models)
for m in srv.models:
    m._gat_hi = _himax
    m.gat = {(li, si): object() for si in range(_himax + 1) for li in range(Stub.L)}
_SB = threading.Barrier(4)
Stub._SPAN_BARRIER = _SB

# ---- 6. arena guard + stats document + ht-smi parser ----
srv.REQS.clear()
try:
    srv._generate("y" * (srv.MAXLEN - 5), 32, True)
    check("arena guard", False)
except ValueError:
    check("arena guard", True, srv.REQS[-1].get("error", "")[:80])
srv.REQS.clear()
srv._generate("abcd", 8, True)
d = srv.stats_doc()
json.dumps(d)
check("stats doc serialisable", d["request_count"] == 1 and d["server"]["attn_graphs_per_rank"][0] == len(srv.models[0].gat), d["decode_ms_per_tok_p50"])
gm = srv.gpu_mem_mib()
check("ht-smi parser", isinstance(gm, dict) and len(gm) == 8 and all("used_mib" in v for v in gm.values()), {k: v["used_mib"] for k, v in (gm or {}).items()})

# ---- 7. real HTTP surface with the stub engine ----
hs = srv.HTTPServer(("127.0.0.1", 0), srv.Handler)
port = hs.server_address[1]
threading.Thread(target=hs.serve_forever, daemon=True).start()
B = "http://127.0.0.1:%d" % port


def post(path, obj, timeout=60):
    req = urllib.request.Request(B + path, data=json.dumps(obj).encode(), headers={"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(req, timeout=timeout).read())


def get(path):
    return json.loads(urllib.request.urlopen(B + path, timeout=30).read())


h = get("/health")
check("http health", h["status"] == "ok" and h["tp"] == 4 and h["devices"] == [4, 5, 6, 7])
wj = post("/admin/warm", {"positions": srv.models[0]._gat_hi + 67})
check("http warm ok + parity", wj["ok"] is True and len(wj["probes"]) >= 1 and wj["positions_covered"] > wj["target"] - 66, (wj["target"], wj["positions_covered"]))
post("/admin/begin", {"cell": "mock_cell"})
c = post("/v1/completions", {"prompt": "hello", "max_tokens": 12})
check("http completions", c["usage"]["completion_tokens"] == 12 and c["usage"]["prompt_tokens"] == 5 and c["choices"][0]["finish_reason"] == "length", c["usage"])
cc = post("/v1/chat/completions", {"messages": [{"role": "user", "content": "hello!"}], "max_tokens": 4, "temperature": 0})
check("http chat", cc["usage"]["completion_tokens"] == 4 and cc["usage"]["prompt_tokens"] == 6, cc["usage"])
s = get("/admin/stats")
check("http stats cell-scoped", s["cell"] == "mock_cell" and s["request_count"] == 2 and s["total_gen_tokens"] == 16 and s["parity"], (s["cell"], s["request_count"], s["total_gen_tokens"]))
try:
    post("/v1/completions", {"prompt": "z" * 9000, "max_tokens": 8})
    check("http arena guard -> 400", False)
except urllib.error.HTTPError as e:
    check("http arena guard -> 400", e.code == 400, e.code)
# the REAL client contract: OpenAI SDK client -> ChatCompletion -> evalscope's own parser
# (attempt 1 of the column was rejected here: usage.total_tokens missing)
from openai import OpenAI                                       # noqa: E402
from evalscope.models.utils.openai import (                     # noqa: E402
    model_output_from_openai, chat_choices_from_openai)
cli = OpenAI(base_url=B + "/v1", api_key="EMPTY", max_retries=0)
c = cli.chat.completions.create(model="m", messages=[{"role": "user", "content": "hello!"}], max_tokens=4, temperature=0)
o = model_output_from_openai(c, chat_choices_from_openai(c, []))
check("http response passes evalscope's parser", o.usage.output_tokens == 4 and o.usage.input_tokens == 6
      and o.usage.total_tokens == 10 and len(o.choices) == 1, o.usage)
hs.shutdown()
srv.dump_metrics()
check("latency json written", os.path.exists("/tmp/m11_mock_latency.json"))

print("\nMOCKTEST", "ALL PASS" if not FAILS else "FAILED: %s" % FAILS, " total %.1fs" % (time.perf_counter() - t0), flush=True)
srv.os._exit(0 if not FAILS else 1)              # skip atexit re-dump noise
