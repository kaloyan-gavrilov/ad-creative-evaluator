# Data sources, rights and personal data

## Meta ads corpus (prior work)

| | |
|---|---|
| Source | Meta Ad Library, collected with an Apify actor on 17 August 2026 |
| Size | 5,740 ads, 3,651 of them designed statics, 5,740 images at 600 px |
| Selection | Keyword searches sorted by impressions, 12 countries, 49% from Bulgaria |
| Status | Collected before the diploma project. Used as input data and cited as prior work |

Known limits:

- **Almost no finished ads.** 5,652 of 5,740 ads were still active when collected. For those
  `last_seen_date` is the collection date, so the run length is only a lower bound.
- **Few big brands.** 33 designed statics come from pages with 1M+ likes. Those are 33 ads from
  only 12 pages (11 brands).
- **Repeated creatives.** 588 designed statics share a byte-identical image with another one.
- **Search bias.** Keyword search sorted by impressions favours ads that Meta already shows a lot.

## Foreplay ads

| | |
|---|---|
| Source | Foreplay API (an index of Meta ads), with the author's own accounts |
| Earlier pull | 15,171 image ads from 150 mostly online-first brands, 2 to 5 November 2026. 62 of the brands were pulled by the author's co-founder. Prior work, like the Meta corpus |
| New pull | 5,795 image ads from 88 large brands, 22 December 2026, `adeval pull-foreplay` |
| Spyder snapshot | 3,028 more image ads of 12 of those brands, all running on 3 November 2026, pulled by the co-founder |
| Stopped ads | 7,601 in the earlier pull, 3,290 in the new one |

The 91 brands asked for are in `config/foreplay_brands.json`. Visa, PlayStation and WWF returned no
image ads. The brands were chosen by hand to cover 18 categories that the other data lacks.

Known limits:

- **Not a random sample.** Per brand: the 25 longest-running and 10 newest running ads, the 25
  longest-running stopped ads, and 15 stopped ads that ran at most 10 days. The extremes are
  over-represented on purpose.
- **Run length is a noisy signal.** Large brands end ads on schedule, so a stopped ad is not
  automatically a weak one.
- **Repeated creatives.** The 5,795 ads hold about 4,000 different images per brand by a 64-bit
  difference hash.
- **One-sided snapshot.** The Spyder ads are only running ads, and three brands hold 2,050 of the
  3,028. They repeat images a lot (about 1,440 images are new).
- **Few matched campaigns.** In the new pull 184 groups with the same brand and start date hold
  both running and stopped ads with different images.
- Images are saved as JPEG with the longer side at most 1,280 px. There is no page like count or
  country.

### In the database

- `ads.source` is `meta_ad_library_apify`, `foreplay_november` or `foreplay_december`.
- `ads.contributor` is `cofounder` for the 10,322 ads that the co-founder pulled. Whether they may be
  used in the diploma is not confirmed yet. Add `WHERE contributor = 'author'` to leave them out.
- `ads.curation` keeps the earlier project's own review of the November ads: 6,678 kept, 7,370
  marked as duplicates and 1,123 rejected. Rejected ads are not counted as designed statics.
  It is empty for the Spyder snapshot, which nobody has cleaned.
- Of the campaigns found by grouping v1, 738 hold both running and stopped ads with different
  images (529 train, 110 val, 99 test). Without the co-founder's ads it is 406. The Meta corpus
  alone has none.

### One brand, one side of the split

Pages are merged into one brand by page name, website and shared images, across all sources.
Images are compared by a 256-bit difference hash, so a resized copy counts as the same image.
`config/brand_pages.json` adds the national and dealer pages of 16 large brands that the rules
miss, checked by hand. Marketplaces and app links (Amazon, Sephora, app.link and others) do not
merge brands. The rules prefer merging too much over leaking: Renault and Toyota are one brand
here, because one dealer advertises both.

## Labels

- **Teacher labels** (549 ads): written by `gpt-5.6-luna` from the image alone.
- **Human verdicts** (1,603 ads: 429 good, 1,137 bad, 37 skip): one rater, the author, answering
  whether the ad is a designed static worth imitating.

## Rights

The images and texts belong to the advertisers. They are used for non-commercial research and are
not redistributed: no image or ad text is in this repository, and `/data/` is ignored by git.

**Foreplay terms.** The [API terms](https://www.foreplay.co/page/api-terms) (updated 6 October 2026)
say images are to be served from Foreplay's links and not copied to own storage, text may be cached
for 30 days, raw data must be deleted within 30 days after the subscription ends, and bulk export
needs a separate written agreement. The project keeps the images and texts locally, so it needs
Foreplay's written permission. Status on 22 December 2026: not yet requested.

Still to be checked before the thesis is submitted: the terms of the Meta Ad Library and of Apify,
and which images may be printed in the thesis as examples.

## Personal data

Ad texts can contain phone numbers and e-mail addresses that the advertiser published, and some
images show people. A simple pattern search finds a phone number in about 720 and an e-mail
address in about 200 of the 3,651 designed statics. They are kept only in the local database, are not
used as model features, and must be removed from any example shown in the thesis or the demo.
