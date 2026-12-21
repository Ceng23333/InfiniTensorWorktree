# DEPRECATED — lineage is retired (2026-12-21, operator decision)

The `lineage/` mechanism (per-tag `.env` pin vectors, `scripts/lineage.sh`,
`lineage.json`) is **deprecated and no longer maintained**:

- Do NOT run `lineage.sh graph / explain / verify / index`.
- Do NOT create new `lineage/<tag>.env` files for new pins.
- Existing `.env` files are kept as a read-only historical record; they are not
  verified and may not reflect future pins.

**Pin identity of record is the release tag + its `MANIFEST`** (`ITW_SHA`, `IC_SHA`,
`IL_SHA`, URLs, `PIN_DATE`). Leaf SHAs are verified against the remotes with
`git ls-remote` at push time; reproducibility per the README
(`git checkout <tag> && git submodule update --init --recursive`).

Applies to all irmodel milestone pins (irmodel-m1/m2/m3) and all future pins.
