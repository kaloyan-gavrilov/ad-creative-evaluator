# The scorer and how it is measured

## Model

Every image gets a score `w * x`, where `x` is its frozen SigLIP 2 embedding (768 numbers). The
chance that ad a beats ad b is `sigmoid(score(a) - score(b))`, the model of Bradley and Terry.
Training is a logistic regression on the difference of the two embeddings, so what both ads share
(product, photo) cancels out. The strength of the regularisation is chosen on held-out training
brands. There is one weight per number of the embedding and nothing else, on purpose: a larger
model has to beat this one to be worth its complexity.

This first version sees only the image. It has no context, and it gives one score for design, not
the three scores of the final system.

## Pairs

| Source | Better | Worse | What it can show |
|---|---|---|---|
| `degraded` | placebo | damaged version of the same ad | The scorer sees damage to layout and legibility |
| `control` | original | placebo, equally good | The scorer does **not** react to a harmless edit |
| `verdict` | real ad the author marked as worth imitating | real ad marked as not | Agreement with one person on real ads |
| `judged` | real ad the author chose, blind | the other one, same brand or same category | As `verdict`, but also between ads of one brand |
| `longevity` | ad that ran at least twice as long and 14 days longer | stopped ad of the same campaign | A weak signal of what sells |

Sources are never mixed in one number. A stopped ad is not proof of a bad ad: the offer, the
season or the budget may have ended. A running ad counts with the days seen so far, which is a
lower bound, so its pair stays valid. Every stopped picture is compared once, with the
longest-running different picture of its campaign.

## Judging real ads

`adeval judge-ads` draws 300 questions. Half of the new pairs show two ads of one brand, because
that is the choice the scorer will make for Gavri. The rest show two brands of one category. Every
block of 15 questions has the same mix of splits, so the person can stop at any point. One
question per block repeats an earlier pair with the sides swapped. How often the person agrees
with themselves is the most a scorer could reach. Pairs answered "Can't say" are left out.

## Rules

- **Brands never cross the split.** Training uses the training brands. Results come from the
  validation brands. The test brands are for the final numbers only (`--split test`), and choices
  must not be made on them.
- **Every number has a floor.** The same model is trained on noise statistics that know nothing
  about design ([degraded-pairs.md](degraded-pairs.md)). `scorer minus noise` compares both on the
  same pairs.
- **Intervals resample brands**, not pairs, because pairs of one brand are not independent.
- **`kind not in training`** tests each kind of damage with a scorer that never saw that kind.
- **Any scorer can be measured.** `evaluate` takes one margin per pair, so a prompted model or a
  person can be measured with the same code.
- **The co-founder's ads are left out** unless `--include-cofounder` is given.

## Results on the full data, 22 December 2026

All sources loaded (split `25e778eb5be5ea69`), without the co-founder's ads, embeddings at 1,024
patches. Validation brands only, the test brands were not touched. No person has confirmed the
labels of the damaged pairs yet, so these numbers are provisional.

| Trained on | Pairs | Damaged pairs (1,563, 104 brands) | Verdicts (56) | Longevity (34, 6 brands) |
|---|---|---|---|---|
| `degraded`, 3,000 ads | 7,504 | 0.99 [0.99, 1.00] | 0.66 [0.53, 0.78] | 0.38 [0.24, 0.60] |
| `verdict` | 264 | 0.76 [0.72, 0.79] | 0.82 [0.72, 0.91] | 0.50 [0.33, 0.67] |
| `longevity` | 134 | 0.38 [0.35, 0.41] | 0.55 [0.41, 0.69] | 0.44 [0.22, 0.65] |

- **Learning damage does not carry over to real ads, as far as this data shows.** On the verdicts
  the `degraded` scorer leads the noise floor by 0.05 [-0.10, 0.21]. With 929 training pairs instead
  of 7,504 it had 0.70, so more damaged ads brought no gain there. It does generalise to unseen
  kinds of damage: 0.89 [0.86, 0.91] against 0.48 for the floor.
- **The author's verdicts can be learned.** The `verdict` scorer leads the floor by 0.23
  [0.09, 0.39] with 264 training pairs. It rests on 56 test pairs and the taste of one person.
- **Longevity gives no signal so far.** Six validation brands are too few to settle it. The
  co-founder's ads hold 210 of the 344 training pairs.
- **The `degraded` scorer still reacts to harmless edits.** The gap is small, 0.12 of the gap after
  real damage, but the preference is clear for some kinds, for example 0.87 for clutter.

## First trial, not a result for the thesis

234 real ads as thumbnails of 420 px, 584 training pairs, measured on 141 pairs of 20 validation
brands. No person has confirmed the labels of the damaged pairs yet.

| Accuracy | Scorer | Noise floor |
|---|---|---|
| Damaged pairs | 0.98 [0.95, 1.00] | 0.78 [0.71, 0.86] |
| Damage of a kind not in training | 0.91 [0.86, 0.96] | 0.59 [0.51, 0.67] |

The scorer leads the floor by 0.20 [0.12, 0.28] on the same pairs.

What this does and does not show:

- **The floor is beaten**, also on unseen kinds of damage. So the scorer learned more than the
  traces of editing.
- **The damaged pairs are close to too easy.** At 0.98 they can hardly tell a good scorer from a
  better one. Better models have to be compared on mild damage, unseen kinds and real ads.
- **It still reacts a little to harmless edits.** It prefers the original over an equally good
  placebo in 0.72 of the control pairs, where 0.50 is ideal. The gap is small: typically 0.15 of
  the gap after real damage.
- **It says nothing about real ads yet.** Looking at how it ranks the 63 undamaged ads of the
  validation and test brands, finished layouts come first and bare photos or plain text last.
  That may be a bias against simple ads, which strong brands use on purpose. The `verdict` pairs
  test this on the full corpus.

**Image detail.** The numbers above use embeddings at 256 patches. At 1,024 patches, the setting
used for the corpus, the trial gives 0.99 [0.98, 1.00] on damaged pairs, 0.90 [0.85, 0.94] on
unseen kinds and a control preference of 0.84 with a gap of 0.21. So more detail brought no clear
gain here. This cannot settle the choice, because a 420 px thumbnail has little detail to add.
Until the full images are tested, pairs are embedded at 1,024 patches like the real ads, because
one scorer cannot read both.
