# Reproduce the data from the raw files

You need Docker, [uv](https://docs.astral.sh/uv/) and the raw corpus folder (`corpus.jsonl`,
`labels-v2.jsonl`, `verdicts.jsonl`, `images/`). The folder is not public, see
[data-sources.md](data-sources.md).

```sh
docker compose up -d --wait
cp .env.example .env
set -a; source .env; set +a
RAW=~/Desktop/Gavri/creative-research

uv run adeval migrate
uv run adeval import "$RAW"
uv run adeval scan-images "$RAW/images"
uv run adeval split
uv run adeval group
```

The order matters: `split` and `group` use the image hashes from `scan-images`. Every step can
be repeated and gives the same result.

Expected numbers for the corpus of 17 August 2026:

| Step | Result |
|---|---|
| import | 5,740 ads, 3,275 pages, 549 teacher labels, 1,603 human verdicts, 0 errors |
| scan-images | 0 problems |
| split | train 2,290 brands / 2,679 designed statics, val 438 / 469, test 463 / 503, fingerprint `98287337e0aa684d` |
| group | baseline 418 campaigns with 2+ ads, v1 360 |

## Measure the campaign grouping

```sh
mkdir -p data
uv run adeval sample-pairs data/campaign_pairs.json
uv run adeval label-page data/campaign_pairs.json "$RAW/images" data/label.html
# open data/label.html, label the 120 pairs, download the answers into data/
uv run adeval score-grouping data/campaign_pairs.json data/campaign-pair-answers.json
```

## Make the degraded pairs

```sh
uv run adeval degrade "$RAW/images" data/pairs --limit 200   # random sample, for a first look
uv run adeval degrade "$RAW/images" data/pairs               # all designed statics
uv run adeval check-traces data/pairs                        # adds a row to experiments/runs.jsonl
```

Four workers need about 0.35 s per ad, so roughly 20 minutes for the whole corpus, and about
80 KB of disk per image. How the pairs are made is described in
[degraded-pairs.md](degraded-pairs.md).

To check the labels by eye, build the blind page, answer it and score the answers. The sample
depends on the manifest, so score against the same folder the page was built from.

```sh
uv run adeval judge-page data/pairs data/judge.html
uv run adeval score-judge data/pairs data/degraded-pair-answers.json
```

## Run the tests

```sh
docker compose exec db createdb -U adeval adeval_test
TEST_DATABASE_URL=postgresql://adeval:adeval@localhost:5433/adeval_test uv run pytest
```

Without `TEST_DATABASE_URL` the database tests are skipped. The test database is wiped by each
test, so never point it at real data.
