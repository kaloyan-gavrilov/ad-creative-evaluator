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
| split | train 2,287 brands / 2,678 designed statics, val 438 / 469, test 463 / 504, fingerprint `c69f3ffd680ac936` |
| group | baseline 418 campaigns with 2+ ads, v1 360 |

## Pull the Foreplay ads

```sh
export FOREPLAY_API_KEY=...   # never in a file that git tracks
uv run adeval pull-foreplay config/foreplay_brands.json "$RAW/foreplay"
```

A full pull costs up to 6,825 credits. On 22 December 2026 it took 5,995 and returned 5,795 ads.
Finished brands are kept on disk and not paid for again. A later pull returns different ads, because
brands start and stop ads every day.

## Load the Foreplay ads

```sh
uv run adeval import-foreplay november ~/Desktop/Gavri/Ad-research "$RAW/images"
uv run adeval import-foreplay december "$RAW/foreplay" "$RAW/images"
uv run adeval scan-images "$RAW/images"
uv run adeval split --brand-pages config/brand_pages.json
uv run adeval group
```

Run this after the corpus steps above. Image paths are stored relative to `$RAW/images`, so that
folder is the image root for every source. `scan-images`, `split` and `group` must run again,
because new ads can join existing brands. The split of a few corpus ads changes at this point
(7 of 5,740), so load everything before training anything.

Expected numbers with all three sources:

| Step | Result |
|---|---|
| import-foreplay | november 18,199 ads from 148 pages, december 5,795 ads from 88 pages |
| scan-images | 2 problems: two November files are not readable images |
| split | train 2,434 brands / 20,335 designed statics, val 461 / 2,871, test 491 / 3,316, fingerprint `25e778eb5be5ea69` |
| group | baseline 4,253 campaigns with 2+ ads, v1 4,023 |

## Measure the campaign grouping

```sh
mkdir -p data
uv run adeval sample-pairs data/campaign_pairs.json
uv run adeval label-page data/campaign_pairs.json "$RAW/images" data/label.html
# open data/label.html, label the 120 pairs, download the answers into data/
uv run adeval score-grouping data/campaign_pairs.json data/campaign-pair-answers.json
```

## Label ads with the teacher

Why these steps and what they cost: [teacher-labels.md](teacher-labels.md). `label-ads` without
`--budget` only shows the expected cost and sends nothing.

```sh
export OPENAI_API_KEY=... GEMINI_API_KEY=...   # never in a file that git tracks

# Pilot: the same images for three models, compared with labels made by hand
uv run adeval sample-ads data/hand-ads.jsonl --split val --size 60
uv run adeval hand-page data/hand-ads.jsonl "$RAW/images" data/hand.html
# open data/hand.html, label the 60 ads, download hand-labels.jsonl into data/
uv run adeval label-ads data/hand-ads.jsonl "$RAW/images" data/pilot-luna.jsonl \
    --model gpt-6-luna --budget 0.3
uv run adeval compare-labels data/pilot-luna.jsonl data/hand-labels.jsonl

# The same models on damaged ads (folder of the generated pairs)
uv run adeval sample-damaged data/degraded/manifest.jsonl data/damaged-ads.jsonl
uv run adeval label-ads data/damaged-ads.jsonl data/degraded data/damaged-luna.jsonl \
    --model gpt-6-luna --budget 0.3
uv run adeval check-damage data/damaged-luna.jsonl

# The real run, with the model that won the pilot
uv run adeval sample-ads data/teacher-ads.jsonl --size 3000
uv run adeval label-ads data/teacher-ads.jsonl "$RAW/images" data/teacher-labels.jsonl \
    --model gpt-6-luna --budget 5
uv run adeval load-labels data/teacher-labels.jsonl
```

A stopped run continues when the same command is started again. The budget covers everything in the
output file, earlier runs included.

## Run the tests

```sh
docker compose exec db createdb -U adeval adeval_test
TEST_DATABASE_URL=postgresql://adeval:adeval@localhost:5433/adeval_test uv run pytest
```

Without `TEST_DATABASE_URL` the database tests are skipped. The test database is wiped by each
test, so never point it at real data.
