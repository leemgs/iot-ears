# iot-ears docs

> Manuscript-support documentation for the EARS paper (`paper/`). Today it holds one reference audit that tells authors and reviewers whether all 27 references are real, correct and in sync. The technical pipeline guides live in [`../doc/`](../doc/) instead.

## At a glance

| Item | Value | Source |
|---|---|---|
| Documents | **1** (reference audit) | this folder |
| Date covered | 2026-12-31 | file name / audit header |
| References checked | **27 / 27** verified | audit §1 |
| Fixed | **1** entry (`ananya2021comparative`) + tooling key fix | audit §1, §2 |
| Fabricated · retracted | **0 · 0** | audit §1 |
| Status | ✅ all verified · ⚠️ 8 author-decision notes (산출) | audit §3, §4 |

## Structure map

```mermaid
flowchart LR
    BIB["paper/refs.bib<br/>27 entries"] --> AUD["docs/reference_audit_2026-12-31.md"]
    TEX["paper/main.tex<br/>27 cite keys"] --> AUD
    TOOL["tools/verify_references.py<br/>tools/build_bib.py"] --> AUD
    AUD --> FIX["§2 ananya2021comparative<br/>+ refs_metadata.json key"]
    AUD --> NOTES["§4 author-decision notes"]
    FIX --> BUILD["§5 paper/build.sh --check<br/>main.pdf, 6 pages"]
    GUIDE["doc/ 00 ... guides<br/>pipeline and STM32 notes"] -.- TEX
```

## Document catalog

| Document | What it contains | Date | Read it when |
|---|---|---|---|
| [reference_audit_2026-12-31.md](reference_audit_2026-12-31.md) | Live Crossref / OpenAlex / arXiv / doi.org / publisher-page check of all 27 references, before/after table for the one fix, tooling consistency fixes, author notes, build verification | 2026-12-31 | before submission or revision, or when a reviewer questions a citation |

## Where to start

1. **Quick status** — the *At a glance* table and pie charts at the top of the audit.
2. **What changed** — §2.1 (the Ananya chapter: `@article` → `@inproceedings`) and §2.2 (tooling key typo).
3. **Still open** — §4, e.g. undated ST vendor pages and arXiv vs proceedings versions.
4. **Look up one reference** — expand the §3 table and search for the bib key.
5. **Check the build** — §5 gives the toolchain, `--check` result and PDF hash.
