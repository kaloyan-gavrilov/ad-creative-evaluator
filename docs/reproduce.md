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

## Train the scorer

On the machine with the database and the images, after the steps above and `degrade`:

```sh
uv run adeval embed-images data/pairs data/pair-embeddings.npz
uv run adeval collect-pairs "$RAW/images" data/scorer-pairs --degraded data/pairs
```

`collect-pairs` writes a folder that needs neither database nor images. Copy it to Google Drive
together with the embedding files and open [notebooks/train_scorer.ipynb](../notebooks/train_scorer.ipynb)
in Colab, or train on the same machine:

```sh
uv run adeval train-scorer data/scorer-pairs data/embeddings.npz data/pair-embeddings.npz \
    --save data/scorer-degraded.npz
```

Training takes seconds to minutes and needs no GPU. Each run adds a row to
`experiments/runs.jsonl`. How the numbers are measured is described in [scorer.md](scorer.md).

To train on judged pairs of real ads, build the page, answer it in a browser, and pass the
questions and the downloaded answers to `collect-pairs`:

```sh
uv run adeval judge-ads "$RAW/images" data/judged-questions.json data/judge-ads.html
uv run adeval collect-pairs "$RAW/images" data/scorer-pairs --degraded data/pairs \
    --judged data/judged-questions.json data/judged-ad-answers.json
```

The co-founder's ads are left out unless `--include-cofounder` is given, for `degrade` and for
`train-scorer`.

## Run the tests

```sh
docker compose exec db createdb -U adeval adeval_test
TEST_DATABASE_URL=postgresql://adeval:adeval@localhost:5433/adeval_test uv run pytest
```

Run `uv sync --extra encoder` first, or the encoder tests are skipped.
Without `TEST_DATABASE_URL` the database tests are skipped. The test database is wiped by each
test, so never point it at real data.
