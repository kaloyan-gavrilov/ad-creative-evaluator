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

## Pull the Foreplay ads

```sh
export FOREPLAY_API_KEY=...   # never in a file that git tracks
uv run adeval pull-foreplay config/foreplay_brands.json "$RAW/foreplay"
```

A full pull costs up to 6,825 credits. On 22 December 2026 it took 5,995 and returned 5,795 ads.
Finished brands are kept on disk and not paid for again. A later pull returns different ads, because
brands start and stop ads every day. The ads are not loaded into the database yet.

## Measure the campaign grouping

```sh
mkdir -p data
uv run adeval sample-pairs data/campaign_pairs.json
uv run adeval label-page data/campaign_pairs.json "$RAW/images" data/label.html
# open data/label.html, label the 120 pairs, download the answers into data/
uv run adeval score-grouping data/campaign_pairs.json data/campaign-pair-answers.json
```

## Run the tests

```sh
docker compose exec db createdb -U adeval adeval_test
TEST_DATABASE_URL=postgresql://adeval:adeval@localhost:5433/adeval_test uv run pytest
```

Without `TEST_DATABASE_URL` the database tests are skipped. The test database is wiped by each
test, so never point it at real data.
