# GIT TOOLING on tj-112 鈥?for new agent sessions (2026-12-10)

The pod has NO system git. A portable git 2.43.0 is staged in zenghua's
Lustre tree and wired into the campaign env.

## Where git lives
- Binary:  /private/zenghua/tools/git-portable/usr/bin/git (2.43.0)
- Exec:    /private/zenghua/tools/git-portable/usr/libexec/git-core
- Config:  /private/zenghua/tools/git-home/.gitconfig
  (safe.directory for the ITW repo + leaf dirs; identity zenghua-agent)

## Activate (one line, or just `source $W/env_v3.sh`)
```bash
source /private/zenghua/worktrees-xstream-20261207/env_v3.sh   # adds PATH, GIT_EXEC_PATH, GIT_HOME
export HOME=$GIT_HOME   # env_v3 exports GIT_HOME=/private/zenghua/tools/git-home
```
Without HOME=$GIT_HOME you get "dubious ownership" 鈥?the repo and leaves
are owned by uid 2004, root runs the pods.

> **CORRECTION (2026-12-10, verified on the pod):** the block above is
> WRONG. `env_v3.sh` exports **no** `GIT_*` variables, so `source env_v3.sh`
> does not activate git. Use the wrapper, which sets `GIT_EXEC_PATH` /
> `TEMPLATE_DIR` / `MAN_PATH` itself, and set HOME for the identity +
> safe.directory config:
> ```bash
> export HOME=/private/zenghua/tools/git-home
> /private/zenghua/tools/git-portable/git <args>
> ```
> Full, verified tool/network/worktree orientation now lives in
> `/private/zenghua/MANIFEST` on Lustre (supersedes this doc where they
> differ). `env_v3.sh` is still the right env for the campaign's python
> (`LD_LIBRARY_PATH`, `PYTHONPATH`, `PY`) — just not for git.

## The repo
- Path:   $W/InfiniTensorWorktree-qwen3-235b   ($Q)
- Branch: adapt/qwen3-235b-mars, HEAD 949434c (feat(qwen3_moe): pass 235B Mars skip-load forward)
- InfiniCore/ InfiniLM/ are VENDORED TREES in-tree (imported, NOT submodule
  gitlinks) even though .gitmodules exists. `git ls-tree HEAD InfiniCore`
  shows `tree`, not `commit`. pin_worktree.sh's submodule checkout path
  therefore DOES NOT APPLY here; release.sh's leaf-SHA pinning must be done
  by committing the in-tree leaf changes instead.
- LEAF WORK COMMITTED 2026-12-10: mars adapting leaf changes committed as six logical commits (1032567..3aebe4e), frozen by annotated tag v2026.12.10-shim-v3-m9-cpresume (HEAD at freeze). Experiment junk (.bak-*, python-dec1-abtest) archived OUT of repo at ../leaf-archive-20261210/

## Existing tooling ($Q/scripts/)
- worktree_env.sh 鈥?sets INFINI_TENSOR_WORKTREE; require_worktree_repos.
- pin_worktree.sh  鈥?leaf pinning (SUBMODULE flow; needs adaptation for
  vendored-tree layout: pin = commit the leaf trees).
- release.sh       鈥?freeze commit + annotated tag:
  `TAG=v2026.12.10 git commit (staged pins) ...; git tag -a $TAG`
  Expects clean non-whitelisted paths first.
- lineage.sh       鈥?graph | explain <tag> | emit <tag> [--write] | verify | index
  (lineage.json currently ends at v2026.11.25-infinilm-showroom-freeze;
  the shim-v3 snapshot tags under tags/ are NOT git tags and NOT in
  lineage.json 鈥?two separate conventions).

## Tag conventions (both live under $Q/tags/ and are untracked by git)
- v2026.12.08-shim-v3-m7, v2026.12.09-shim-v3-m9,
  v2026.12.10-shim-v3-m9-cpresume (LATEST, promoted cp-resume tree,
  candidate md5 c51915c9, tarball sha256 68ca20b0...da43f25, manifest.md5
  regenerated FROM the tarball bytes 鈥?the Lustre client is unreliable for
  in-place md5sum -c, always verify via tarball extraction).
- Each tag dir: tree copy + LOCK-*.md + RESULT.md + manifest.md5 + tar.gz.
- No network on the pods: `git push` must be done from a connected machine
  (bundle/clone the repo out) 鈥?do NOT add remotes expecting push to work.

## Publishing off-cluster
No git on-cluster push path. To publish: tar the .git + tracked trees,
clone locally on a connected PC, push to origin from there.
