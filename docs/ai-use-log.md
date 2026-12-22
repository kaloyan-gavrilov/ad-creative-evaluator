# AI use log

TUES allows generative AI only if it is declared in the thesis. One entry per piece of
work, written when it happens. "Author check" is filled in by Kaloyan only after he has
read the code and can explain it without help; until then it stays "pending".

| Date | Tool | What it was used for | Files | Author check |
|---|---|---|---|---|
| 2026-12-22 | Claude (Opus 5.6) | Wrote the project skeleton from the author's architecture and plan | pyproject.toml, docker-compose.yml, .gitignore | pending |
| 2026-12-22 | Claude (Opus 5.6) | Wrote the database schema, corpus import with quality checks, image scan and their tests | migrations/, src/adeval/db.py, src/adeval/corpus/, tests/ | pending |
| 2026-12-22 | Claude (Opus 5.6) | Designed and wrote the brand merging and the hash-based split | src/adeval/splits.py, links.py, unionfind.py | pending |
| 2026-12-22 | Claude (Opus 5.6) | Designed and wrote campaign grouping v1, chose its thresholds, wrote the labelling page and the scoring | src/adeval/grouping.py, pair_sample.py, label_page.html | pending |
| 2026-12-22 | Claude (Opus 5.6) | Wrote the CI workflow, the reproduction guide and the data source notes | .github/, docs/ | pending |
| 2026-12-22 | Claude (Opus 5.6) | Wrote the experiment log | src/adeval/runs.py | pending |
| 2026-12-22 | Claude (Opus 5.6) | Designed and wrote the generator of degraded and placebo ads, chose its thresholds by looking at 234 sample ads, wrote the trace check, the blind judging page and the tests | src/adeval/degrade/, tests/test_degrade.py, docs/degraded-pairs.md | pending |
