#!/bin/bash
# Stage round 13: front-layer attribution + TP1 OOM verdict + tooling.
set -e
FX=/home/admin01/workspace_c610/shim-freeze-20261214
SR=$FX/series-refined/repo
OUT=$FX/c610-port-patches-refined
cd $SR
cp $FX/refined/repo/vendored_vllm/vllm_minicpm5_model_v3.py vendored_vllm/
cp $FX/refined/repo/vendored_vllm/vllm_compat_il.py vendored_vllm/
for f in STATUS-C610-minicpm5-M3-debug-20261214.md m3-hfmlp.py m3-hfmlp2.py \
         m3-hfmlp3.py m3-probe-fr.sh m3-boot-dbg.sh m3-fl2-cycle.sh \
         m3-fl3-cycle.sh m3-decode5.py m3-logx.py m3-hfstep.py \
         runner-m3-tp1.sh m3-coherence-8898.sh; do
  cp $FX/c610-port/$f c610-port/$f 2>/dev/null || \
  cp /tmp/r1/$f c610-port/$f 2>/dev/null || \
  cp $FX/$f c610-port/$f 2>/dev/null || true
done
cat > c610-port/m3-round13-findings.txt <<'EOF'
M3 debug round 13 findings (2026-12-15):
- TP1 (the session ask): NEVER validated and IMPOSSIBLE on C610 - the single
  TP1 attempt (runner-m3-tp1.sh, archived log 2026-12-14 19:00) died with
  CUDA OOM during expert Linear construction (16.39 GiB PyTorch-allocated of
  32 GiB, 23.56 MiB free; 30 GB bf16 weights + ~15.6 GiB qy runtime context
  do not fit one card). Front-layer validations are TP2-only; the HF CPU
  oracle is the TP1-equivalent full-model reference.
- Probe-input correction: the anchored 15-token ids belong to the FRANCE
  prompt; m3-coherence.sh's 15+27 prompt is 14 ids. Cross-run comparisons
  that mixed the two prompts are void; everything re-run on FRANCE ids.
- Instance-level forward wrapping BREAKS the HF model (attention gate
  silently dropped, anchor failed); MLP-only wraps are safe (anchor
  [220,25,79029,130063,6318]@18.62 reproduced). Attention truth = by
  subtraction (OUT - IN - MLP).
- THE COMPLETE SAME-INPUT COMPONENT TABLE (France ids, CPU-synced):
  L0 embed/attn/MLP/FULL0 = EXACT match (x0 identical; L0-MLP discriminator
  closed: shim correct). L1 attnIN + attn branch = match. L1 MoE input +
  routing top-15 = match (slot-16: HF 139 vs shim 129, bf16 tie flip).
  L1 ROUTED diverges (0.208 vs 0.2537, different vectors) and L1 SHARED
  diverges 1.77x (HF 0.5898 vs shim 1.047, different signs) - THE BIRTH
  SITE of the coherence failure. Downstream: shim stream runs hot and
  overflows bf16 to NaN by L22; completion remains garbage.
- Infrastructure: container /fx + /models bind mounts can go STALE mid-life
  (recovered by fresh boot; runners docker-cp'd to /tmp); m3_boot.log is
  truncated per reboot - extract first.
NEXT: instrument ExpertMLPShim (shared) internals + loaded-weight row
mapping (n_shared_experts doubled-intermediate suspicion); per-expert
routed partials vs HF for the 15 common experts; fix, re-probe coherence,
M3 gates -> M3P -> M4.
EOF
git add -A
git diff --cached --stat | tail -2
git commit -qm "c610 port M3 debug round 13: front-layer gap attributed to L1 MoE shared/routed branches + TP1 OOM verdict + probe-input correction

- TP1 verdict: never validated, impossible on C610 (archived OOM log:
  30 GB bf16 + 15.6 GiB runtime context exceed one 32 GiB card at model
  construction). HF CPU oracle = the TP1-equivalent reference.
- Probe-input correction: anchored ids = FRANCE prompt (15); 15+27 = 14;
  mixed-prompt comparisons void; all re-run on FRANCE ids.
- hfmlp2/3 tooling: MLP-only instance wraps safe (anchor reproduced);
  attention truth by subtraction; MoE gate/moe/shared decomposition.
- SAME-INPUT component table: L0 fully EXACT (embed/attn/MLP/FULL0,
  x0 identical - round-12 MLP discriminator closed); L1 attention exact;
  L1 MoE input + routing exact (top-15; slot-16 tie flip 139 vs 129);
  L1 ROUTED diverges (0.208 vs 0.2537) and L1 SHARED diverges 1.77x
  (0.5898 vs 1.047) - the coherence failure is born in the L1 MoE block.
- Infrastructure: /fx + /models bind mounts go stale mid-life (fresh boot
  recovers; runners docker-cp to /tmp); m3_boot.log truncated per reboot.
NEXT: ExpertMLPShim internals + shared-weight row mapping; per-expert
routed partials; fix, re-probe, M3 gates -> M3P -> M4."
git format-patch --root -23 -o $OUT >/dev/null
ls $OUT/*.patch | tail -2
echo "=== am-verify 23 ==="
rm -rf /tmp/m23amv; git init -q -b main /tmp/m23amv
git -C /tmp/m23amv config user.name v; git -C /tmp/m23amv config user.email v@l
git -C /tmp/m23amv config am.keepcr true
git -C /tmp/m23amv am -q $OUT/000*.patch && echo AM_23_OK || echo AM_23_FAIL
echo R13_STAGED_DONE
