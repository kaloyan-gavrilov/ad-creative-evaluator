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
| 2026-12-22 | Claude (Opus 5.6) | Chose the Foreplay brand list, wrote and ran the Foreplay pull, wrote its tests and data notes | src/adeval/corpus/foreplay.py, config/foreplay_brands.json, docs/data-sources.md | pending |
| 2026-12-22 | Claude (Opus 5.6) | Wrote the Foreplay database import, the perceptual image hash and the cross-source brand merging, and reviewed the brand page list | migrations/0003_foreplay.sql, src/adeval/corpus/foreplay_import.py, images.py, src/adeval/splits.py, links.py, config/brand_pages.json | pending |
| 2026-12-22 | Claude (Opus 5.6) | Wrote the teacher's questions and prompt, the choice of ads, the paid labelling run with its budget guard, the checks and the hand-labelling page | src/adeval/teacher/, tests/test_teacher.py, docs/teacher-labels.md | pending |
