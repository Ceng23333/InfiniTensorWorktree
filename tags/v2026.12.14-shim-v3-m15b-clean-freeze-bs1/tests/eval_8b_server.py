"""OpenAI-compatible eval server for campaign legs on Qwen3-8B (greedy only).

Usage: eval_8b_server.py <B|C> <port>
  B — native InfiniLM TP1 static cache
  C — infinitorch shim, PROFILED captured decode (post-L4b/L4c tree)

Endpoints: POST /v1/chat/completions, POST /v1/completions (greedy, n=1).
Each request gets a fresh cache (shim: cache.reset + re-prefill).
"""
import json
import os
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer

ARM = sys.argv[1]
PORT = int(sys.argv[2])
MODEL_DIR = os.environ.get("MODEL_DIR", "/private/zenghua/Qwen3-8B")
LAYERS = int(os.environ.get("SMOKE_LAYERS", "36"))
IDX = 0
MAX_LEN = int(os.environ.get("EVAL_MAX_LEN", "2048"))

import torch as real_torch

LM = None
DECODER = None
MODEL = None
lock = threading.Lock()


def build_arm_c():
    global MODEL, CFGD, shim_mod
    import infinitorch as it
    import infinitorch.nn.modules as _modules
    import infinitorch.hf.models.qwen3 as shim
    shim_mod = shim
    from infinitorch.services.foreign_stream import foreign_stream_attach
    _modules.set_param_dtype(real_torch.bfloat16)
    cfgd = json.load(open(os.path.join(MODEL_DIR, "config.json")))
    scfg = shim.Qwen3Config(hidden_size=cfgd["hidden_size"], intermediate_size=cfgd["intermediate_size"],
                            num_hidden_layers=LAYERS, num_attention_heads=cfgd["num_attention_heads"],
                            num_key_value_heads=cfgd["num_key_value_heads"], head_dim=cfgd["head_dim"],
                            vocab_size=cfgd["vocab_size"], max_position_embeddings=cfgd["max_position_embeddings"],
                            rms_norm_eps=cfgd["rms_norm_eps"], rope_theta=cfgd["rope_theta"],
                            tie_word_embeddings=cfgd.get("tie_word_embeddings", False),
                            attn_implementation="eager")
    model = shim.Qwen3ForCausalLM(scfg)
    paths = {}
    for path, mod in model.named_modules():
        if path:
            paths[path] = mod
    from safetensors import safe_open
    idxp = os.path.join(MODEL_DIR, "model.safetensors.index.json")
    shards = sorted(set(json.load(open(idxp))["weight_map"].values())) if os.path.exists(idxp) else ["model.safetensors"]
    for shard in shards:
        with safe_open(os.path.join(MODEL_DIR, shard), framework="pt", device="cpu") as f:
            for key in f.keys():
                path, _, leaf = key.rpartition(".")
                mod = paths.get(path)
                if mod is None or leaf not in mod._parameters:
                    continue
                tgt = mod._parameters[leaf]
                if getattr(mod, "_w_is_wT", False) and leaf == "weight":
                    tgt.copy_(f.get_tensor(key).t())
                else:
                    tgt.copy_(f.get_tensor(key))
    foreign_stream_attach()
    CFGD = cfgd
    MODEL = model
    print(f"[eval8b-C] weights ready (per-request capture pattern, max_len={MAX_LEN})", flush=True)


def build_arm_b():
    global LM
    from infinilm.llm import LLM
    LM = LLM(model_path=MODEL_DIR, device="mars", tensor_parallel_size=1,
             pipeline_parallel_size=1, max_batch_size=1, max_tokens=512,
             temperature=1.0, top_k=1, top_p=1.0, enable_graph=False,
             cache_type="static", max_cache_len=MAX_LEN, skip_load=False,
             weight_load_mode="async")
    print("[eval8b-B] InfiniLM ready", flush=True)


def build_arm_a():
    global HF
    from transformers import AutoModelForCausalLM, AutoConfig
    cfg = AutoConfig.from_pretrained(MODEL_DIR)
    cfg.num_hidden_layers = LAYERS
    cfg._attn_implementation = "eager"
    HF = AutoModelForCausalLM.from_pretrained(MODEL_DIR, config=cfg,
                                              torch_dtype=real_torch.bfloat16).cuda(IDX).eval()
    print("[eval8b-A] native HF ready", flush=True)


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _json(self, code, obj):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        n = int(self.headers.get("Content-Length", 0))
        req = json.loads(self.rfile.read(n))
        if self.path.endswith("/chat/completions"):
            msgs = req.get("messages", [])
            prompt = ""
            for m in msgs:
                if m.get("role") == "user":
                    prompt = m.get("content", "")
        else:
            prompt = req.get("prompt", "")
        max_new = int(req.get("max_tokens", 512) or 512)
        rid = f"chatcmpl-{time.time_ns()}"
        with lock:
            t0 = time.perf_counter()
            text, ntok = self._generate(prompt, max_new)
            dt = time.perf_counter() - t0
        print(f"[eval8b-{ARM}] gen {ntok} tok in {dt:.1f}s", flush=True)
        resp = {
            "id": rid, "object": "chat.completion", "created": int(time.time()),
            "model": req.get("model", f"qwen3-8b-{ARM}"),
            "choices": [{"index": 0,
                         "message": {"role": "assistant", "content": text},
                         "text": text, "finish_reason": "length"}],
            "usage": {"prompt_tokens": 0, "completion_tokens": ntok, "total_tokens": ntok},
        }
        self._json(200, resp)

    def _generate(self, prompt, max_new):
        global LM
        if ARM == "A":
            import torch as _t
            inp = TOKENIZER(prompt, return_tensors="pt").input_ids.cuda(IDX)
            with _t.no_grad():
                out = HF.generate(inp, max_new_tokens=max_new, do_sample=False,
                                  pad_token_id=TOKENIZER.eos_token_id or 0)
            ntok = out.shape[1] - inp.shape[1]
            return TOKENIZER.decode(out[0, inp.shape[1]:]), int(ntok)
        if ARM == "C":
            # Per-request decoder REBUILD (gate-proven order: prefill ->
            # capture -> steps). Re-prefilling into an already-captured
            # decoder corrupts (captured ic graphs bake allocator addresses).
            import contextlib
            global DECODER
            it_mod = sys.modules["infinitorch"]
            cache = it_mod.memory.StaticKVCache(
                LAYERS, CFGD["num_key_value_heads"], CFGD["head_dim"],
                MAX_LEN, it_mod.dtype.bfloat16, f"mars:{IDX}")
            d = shim_mod.CapturedStaticDecoder(MODEL, cache, device_index=IDX)
            from infinitorch import from_torch
            tok = TOKENIZER(prompt, return_tensors="pt").input_ids.cuda(IDX)
            T = int(tok.shape[1])
            with contextlib.redirect_stdout(open(os.devnull, "w")):
                out = MODEL.forward(input_ids=from_torch(tok), past_key_values=cache, use_cache=True)
            d.capture()
            nxt = int(out.logits.to_torch()[:, -1, :].argmax(-1))
            text = []
            for _ in range(max_new):
                lg = d.step(nxt)
                nxt = int(lg.to_torch().reshape(1, -1).argmax(-1))
                if nxt == TOKENIZER.eos_token_id:
                    break
                text.append(TOKENIZER.decode([nxt]))
            del d, cache
            return "".join(text), len(text)
        else:
            from infinilm.llm.sampling_params import SamplingParams
            sp = SamplingParams(max_tokens=max_new)
            outs = LM.generate(prompts=[prompt], sampling_params=sp, use_tqdm=False)
            o = outs[0].outputs[0]
            return o.text, len(o.token_ids)


TOKENIZER = None
if __name__ == "__main__":
    from transformers import AutoTokenizer
    TOKENIZER = AutoTokenizer.from_pretrained(MODEL_DIR)
    t0 = time.perf_counter()
    if ARM == "A":
        build_arm_a()
    else:
        build_arm_c() if ARM == "C" else build_arm_b()
    print(f"[eval8b-{ARM}] ready in {time.perf_counter()-t0:.0f}s, port {PORT}", flush=True)
    srv = HTTPServer(("127.0.0.1", PORT), Handler)   # single-threaded: ic device context is thread-local
    srv.serve_forever()
