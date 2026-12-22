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

## Embed the images

```sh
uv sync --extra encoder
uv run adeval embed-images "$RAW/images" data/embeddings.npz
uv run adeval load-embeddings data/embeddings.npz
```

The first command needs only the images, so it can run on another machine (Mac GPU, Kaggle). It
downloads the weights of `google/siglip2-base-patch16-naflex` once (about 1.5 GB). The second
needs the database after `scan-images`.

Repeat the command with another image folder and the same output file to add those images. Images
that are already in the file are skipped, so an interrupted run also continues where it stopped.

The same command embeds generated images, subfolders included. Those are not ads in the database,
so read their vectors from the file with `Embeddings.load(path).of_files(paths)`.

Vectors have 768 numbers and length 1. The encoder keeps the shape of the ad and sees it at up
to 1,024 patches (512 x 512 px for a square ad). Vectors from different settings must not be
mixed, so the settings are part of the model name stored with them.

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

Run `uv sync --extra encoder` first, or the encoder tests are skipped.
Without `TEST_DATABASE_URL` the database tests are skipped. The test database is wiped by each
test, so never point it at real data.
