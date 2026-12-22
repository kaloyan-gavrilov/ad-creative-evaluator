# Degraded pairs

The scorer learns from pairs of ads where we know which one is better. Real pairs of that kind
are rare, so we make them: take a real ad and damage its design on purpose.

## Six kinds of damage

| Kind | What happens | Needs |
|---|---|---|
| `logo_move` | The brand name is put on top of the largest other text | Brand name found on a plain background |
| `contrast_drop` | Text fades into its background | 40% of the text area on plain backgrounds |
| `text_overload` | 2 to 6 blocks of the caption are crammed onto the image | A caption of 12+ words, free space |
| `misalignment` | Text lines leave their common edge and tilt | 3+ lines, 40% of the text area on plain backgrounds |
| `bad_crop` | The frame cuts through the main text | A main text line of 20%+ of the width |
| `clutter` | 6 to 9 loud stickers are scattered over the ad | Nothing |

Each pair has a random strength between 0.3 and 1, stored in the manifest, so accuracy can be
reported by strength.

## The shortcut problem and the placebo

Editing leaves traces: repaired holes, resampled pixels. If only the worse ad of each pair is
edited, a model can win by detecting edits and learn nothing about design. So each ad has three
versions:

- **original**: only saved again.
- **placebo**: edited with the same tools, but still as good. Text moves by at most a pixel, a
  calm area gets the same repair, one line of small print or one small sticker is added.
- **degraded**: the damaged version.

All three are saved with the same JPEG settings. Rules for using them:

1. Train the scorer on **(placebo, degraded)**, not on (original, degraded).
2. Use (original, placebo) as a control. A good scorer gives both nearly the same score.
3. Also test on a kind of damage that was left out of training.

`adeval check-traces` measures the problem. A linear probe sees only noise statistics and has
to pick the right image. On a first sample of 234 ads (807 pairs, thumbnails of 420 px, so only
a trial and not a result for the thesis):

| Probe | Accuracy |
|---|---|
| original vs placebo, equally good design | 0.92 |
| original vs degraded, the naive pair | 0.85 |
| placebo vs degraded, the pair we use | 0.78 |
| placebo vs degraded, kind not seen in training | 0.60 |

The first row shows that the shortcut is real. The last two rows are the floor for the scorer:
0.78 is what noise alone gives, so 0.78 on these pairs would mean nothing. Part of it is
honest, because added text and stickers do change fine detail (`text_overload` 0.95,
`clutter` 0.91, while `misalignment` is 0.47).

## Limits

- **Damage is artificial.** It covers layout and legibility. It says nothing about the idea, the
  offer or the photo, so these pairs train mostly the design score.
- **Not every ad fits.** Text on photos cannot be moved without a smear, so those ads are left
  out of three kinds. In the sample 16% of the ads gave `logo_move`, 32% `misalignment` and 41%
  `contrast_drop`. Results for these kinds describe ads with plain areas.
- **Brand names are found only in Latin letters**, because the text recogniser does not read
  Cyrillic. Text positions are found in both alphabets.
- **Original ads are not always good.** The label says only that the damaged version is worse
  than the same ad undamaged. A person has to confirm it, see `adeval judge-page`.

The fonts in `src/adeval/degrade/fonts` (Lora, Oswald, PT Sans) have the SIL Open Font License,
included next to them.
