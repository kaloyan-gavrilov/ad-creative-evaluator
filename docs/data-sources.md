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

## Labels

- **Teacher labels** (549 ads): written by `gpt-5.6-luna` from the image alone.
- **Human verdicts** (1,603 ads: 429 good, 1,137 bad, 37 skip): one rater, the author, answering
  whether the ad is a designed static worth imitating.

## Rights

The images and texts belong to the advertisers. They are used for non-commercial research and are
not redistributed: no image or ad text is in this repository, and `/data/` is ignored by git.
Still to be checked before the thesis is submitted: the terms of the Meta Ad Library and of Apify,
and which images may be printed in the thesis as examples.

## Personal data

Ad texts can contain phone numbers and e-mail addresses that the advertiser published, and some
images show people. A simple pattern search finds a phone number in about 720 and an e-mail
address in about 200 of the 3,651 designed statics. They are kept only in the local database, are not
used as model features, and must be removed from any example shown in the thesis or the demo.
