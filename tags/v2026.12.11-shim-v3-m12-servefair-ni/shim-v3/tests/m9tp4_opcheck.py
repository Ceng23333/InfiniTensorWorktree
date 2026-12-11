#!/usr/bin/env python
"""cp-tp4 iter-2 pre-check v2 (S3-class diagnostic, no gate/budget cost).

v1 result: P1 (qh-wide arena layout) PASS; strided-view bmm (P2-P4) NOT
tensor-bitwise vs the repeat_interleave path. v2 quantifies the deltas and
adds a qh-major arena variant (P5) whose operand view keeps standard
batched-GEMM strides. Acceptance gates are TOKEN-level (in-run
bitwise_vs_eager + C2 reference stream), so ulp-scale deltas may still be
acceptable — this probe measures them.

Shapes: Qwen3-8B rank shard qh=8, kvh=2, HD=128, bf16, card 4,
kv_len probes S=5 and S=300.

  P1  arena row layout: slot h == kv row h//G (repeat_interleave semantics).
  P2  K operand: permute view (S_max,qh,HD)->(1,qh,S,HD) vs baseline build:
      values equal / scores max|diff| / scores bitwise.
  P3  V operand: probs @ Vview vs probs @ Vbase: out max|diff| / bitwise.
  P4  full attention: baseline _attn_eager math vs L-attnvec math:
      probs bitwise / out max|diff| / out bitwise.
  P5  qh-major arena (qh,S_MAX,HD): append 2 slice-writes, K view
      (qh,:s+1,:)[None] -> scores/out vs baseline: bitwise + max|diff|.

Writes JSON verdict to $SUITE/probes/opcheck_iter2.json (exit 0 iff all PASS).
"""
import json
import os
import sys

import torch

W = "/private/zenghua/worktrees-xstream-20261207/shim-v3"
SUITE = W + "/leg-campaign/cp-tp4"
DEV = 4
QH, KVH, HD = 8, 2, 128
G = QH // KVH  # 4
S_MAX = 512
RES = {"schema": "cp-tp4-opcheck-2", "dev": DEV, "qh": QH, "kvh": KVH,
       "hd": HD, "probes": {}}


def dmax(a, b):
    d = (a.float() - b.float()).abs()
    return round(d.max().item(), 8) if d.numel() else 0.0


def main():
    torch.cuda.set_device(DEV)
    out = {}
    ok_all = True
    for S in (5, 300):
        s = S  # kv length BEFORE this step's append (row index)
        r = {}
        torch.manual_seed(1234 + S)
        q = torch.randn(1, 1, QH, HD, dtype=torch.bfloat16, device=DEV) * 0.3
        k = torch.randn(1, 1, KVH, HD, dtype=torch.bfloat16, device=DEV) * 0.3
        v = torch.randn(1, 1, KVH, HD, dtype=torch.bfloat16, device=DEV) * 0.3
        ka = torch.randn(S_MAX, KVH, HD, dtype=torch.bfloat16, device=DEV)
        va = torch.randn(S_MAX, KVH, HD, dtype=torch.bfloat16, device=DEV)
        ka_q = torch.zeros(S_MAX, QH, HD, dtype=torch.bfloat16, device=DEV)
        va_q = torch.zeros(S_MAX, QH, HD, dtype=torch.bfloat16, device=DEV)

        # P1 arena row layout (slot h == kv row h//G)
        ka[s] = k[0, 0]
        ka_q[s] = k[0, 0].repeat_interleave(G, dim=0)
        va[s] = v[0, 0]
        va_q[s] = v[0, 0].repeat_interleave(G, dim=0)
        p1 = all(torch.equal(ka_q[s, h], ka[s, h // G]) for h in range(QH))
        p1 = p1 and bool((ka_q[:s] == 0).all().item())
        r["p1_broadcast_append"] = bool(p1)

        # baseline operand build (canonical _attn_eager math, contiguous)
        K = ka[:s + 1].transpose(0, 1)[None]            # (1,kvh,S,HD)
        Kb = K.repeat_interleave(G, dim=1)              # (1,qh,S,HD)
        V = va[:s + 1].transpose(0, 1)[None]
        Vb = V.repeat_interleave(G, dim=1)

        # L-attnvec operands (views of the qh-wide arena)
        Kq = ka_q[:s + 1].permute(1, 0, 2)[None]        # (1,qh,S,HD) strided
        Vq = va_q[:s + 1].permute(1, 0, 2)[None]

        r["p2_values_equal"] = bool(torch.equal(Kb, Kq))
        qq = q.transpose(1, 2)                          # (1,qh,1,HD)
        sc_b = (qq * (HD ** -0.5)).to(torch.bfloat16) @ Kb.transpose(-1, -2)
        sc_v = (qq * (HD ** -0.5)).to(torch.bfloat16) @ Kq.transpose(-1, -2)
        r["p2_scores_bitwise"] = bool(torch.equal(sc_b, sc_v))
        r["p2_scores_max_abs_diff"] = dmax(sc_b, sc_v)
        p2 = bool(torch.equal(Kb, Kq)) and bool(torch.equal(sc_b, sc_v))
        r["p2_kv_view_scores"] = p2

        probs = torch.softmax(sc_b.float(), -1).to(torch.bfloat16)
        o_b = (probs @ Vb).transpose(1, 2).reshape(1, 1, QH * HD)
        o_v = (probs @ Vq).transpose(1, 2).reshape(1, 1, QH * HD)
        r["p3_out_bitwise"] = bool(torch.equal(o_b, o_v))
        r["p3_out_max_abs_diff"] = dmax(o_b, o_v)
        p3 = bool(torch.equal(o_b, o_v))
        r["p3_probs_v_out"] = p3

        # P4 full attention: canonical math vs attnvec math (fresh operands)
        k2 = torch.randn(1, 1, KVH, HD, dtype=torch.bfloat16, device=DEV) * 0.3
        v2 = torch.randn(1, 1, KVH, HD, dtype=torch.bfloat16, device=DEV) * 0.3
        ka2 = torch.randn(S_MAX, KVH, HD, dtype=torch.bfloat16, device=DEV)
        va2 = torch.randn(S_MAX, KVH, HD, dtype=torch.bfloat16, device=DEV)
        ka2q = torch.zeros(S_MAX, QH, HD, dtype=torch.bfloat16, device=DEV)
        va2q = torch.zeros(S_MAX, QH, HD, dtype=torch.bfloat16, device=DEV)
        ka2[s] = k2[0, 0]; va2[s] = v2[0, 0]
        ka2q[s] = k2[0, 0].repeat_interleave(G, dim=0)
        va2q[s] = v2[0, 0].repeat_interleave(G, dim=0)
        kb = ka2[:s + 1].transpose(0, 1)[None].repeat_interleave(G, dim=1)
        vb = va2[:s + 1].transpose(0, 1)[None].repeat_interleave(G, dim=1)
        sc_b2 = (qq * (HD ** -0.5)).to(torch.bfloat16) @ kb.transpose(-1, -2)
        pr_b = torch.softmax(sc_b2.float(), -1).to(torch.bfloat16)
        o_b2 = (pr_b @ vb).transpose(1, 2).reshape(1, 1, QH * HD)
        kq2 = ka2q[:s + 1].permute(1, 0, 2)[None]
        vq2 = va2q[:s + 1].permute(1, 0, 2)[None]
        sc_v2 = (qq * (HD ** -0.5)).to(torch.bfloat16) @ kq2.transpose(-1, -2)
        pr_v = torch.softmax(sc_v2.float(), -1).to(torch.bfloat16)
        o_v2 = (pr_v @ vq2).transpose(1, 2).reshape(1, 1, QH * HD)
        r["p4_probs_bitwise"] = bool(torch.equal(pr_b, pr_v))
        r["p4_probs_max_abs_diff"] = dmax(pr_b, pr_v)
        r["p4_out_bitwise"] = bool(torch.equal(o_b2, o_v2))
        r["p4_out_max_abs_diff"] = dmax(o_b2, o_v2)
        p4 = bool(torch.equal(pr_b, pr_v)) and bool(torch.equal(o_b2, o_v2))
        r["p4_full_attention"] = p4

        # P5 qh-major arena (qh,S_MAX,HD): operand view keeps batched-GEMM
        # strides (batch stride S_MAX*HD, row stride HD)
        ka5 = torch.zeros(QH, S_MAX, HD, dtype=torch.bfloat16, device=DEV)
        va5 = torch.zeros(QH, S_MAX, HD, dtype=torch.bfloat16, device=DEV)
        ka5[:KVH, s] = k[0, 0]                          # slots 0,1 <- k[0]
        ka5[KVH:, s] = k[0, 1]                          # slots 4,5,6,7 <- k[1]
        # general form: head h reads kv h//G -> two slice writes suffice
        va5[:KVH, s] = v[0, 0]
        va5[KVH:, s] = v[0, 1]
        K5 = ka5[:, :s + 1, :][None]                    # (1,qh,S,HD) strided
        V5 = va5[:, :s + 1, :][None]
        r["p5_values_equal"] = bool(torch.equal(Kb, K5))
        sc_5 = (qq * (HD ** -0.5)).to(torch.bfloat16) @ K5.transpose(-1, -2)
        r["p5_scores_bitwise"] = bool(torch.equal(sc_b, sc_5))
        r["p5_scores_max_abs_diff"] = dmax(sc_b, sc_5)
        o_5 = (probs @ V5).transpose(1, 2).reshape(1, 1, QH * HD)
        r["p5_out_bitwise"] = bool(torch.equal(o_b, o_5))
        r["p5_out_max_abs_diff"] = dmax(o_b, o_5)
        p5 = bool(torch.equal(sc_b, sc_5)) and bool(torch.equal(o_b, o_5))
        r["p5_qh_major_arena"] = p5

        out["S%d" % S] = r
        ok_all = ok_all and p1 and p2 and p3 and p4 and p5
        print("S=%d p1=%s p2=%s p3=%s p4=%s p5=%s | sc_diff=%.3g out_diff=%.3g "
              "p5_sc_diff=%.3g" % (S, p1, p2, p3, p4, p5,
                                   r["p2_scores_max_abs_diff"],
                                   r["p3_out_max_abs_diff"],
                                   r["p5_scores_max_abs_diff"]))
    RES["probes"] = out
    RES["ok"] = bool(ok_all)
    os.makedirs(SUITE + "/probes", exist_ok=True)
    json.dump(RES, open(SUITE + "/probes/opcheck_iter2.json", "w"), indent=1)
    print("OPCHECK", "PASS" if ok_all else "FAIL")
    sys.exit(0 if ok_all else 1)


if __name__ == "__main__":
    main()
