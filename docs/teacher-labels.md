# Teacher labels

A large vision model (the teacher) answers 17 fixed questions about an ad image. A small model of
our own learns to give the same answers from the image embedding. After that the teacher is not
needed any more: it never scores an ad, and it is not called when the service runs.

**Status on 22 December 2026:** built and tested without paid calls. No label has been bought.

## The questions

They are in `src/adeval/teacher/labels.py`: type of ad, how much of the message is on the image,
focal point, background, logo position, six yes/no facts (button, price, discount, proof, contact,
person), product visible, three questions about design (readability, text collision, number of
groups), niche, and the goal the image seems made for.

Three rules shaped them:

1. **No open question about quality.** In August a model was asked to list what is wrong. It found
   nothing in 93% of the deliberately bad ads. Now each design question has fixed answers with a
   description, for example "still easy to read when the ad is as small as a postage stamp".
2. **Things you can point at.** Two AI models labelled the same 431 ads in November. They agreed
   poorly on interpretation and better on what is plainly there:

   | Question | Cohen's kappa |
   |---|---|
   | Is there a customer review | 0.77 |
   | Position of the message | 0.66 |
   | Layout type | 0.59 |
   | Focal point | 0.59 |
   | Idea type | 0.55 |
   | Background (8 answers) | 0.34 |
   | Funnel stage | 0.20 |

   Agreement of two models is not proof that they are right, only that a question is clear.
3. **The teacher sees only the image.** No caption, button, link, brand name or run time.

## The goal does not come from the image

`image_goal` is stored only to compare it with the real signal. As a context feature it would be
circular. The goal used as context comes from the button that the advertiser chose in Meta and from
links to Meta lead forms and chats (`goal.py`). In the planned sample of 3,000 ads this gives:

| Goal | Ads |
|---|---|
| Sales | 1,260 |
| Leads | 570 |
| Awareness | 94 |
| Unknown, mostly "Learn more" and "See details" | 1,076 |

**Open problem:** awareness is almost missing, so a scorer cannot learn much about it from this
signal. Many "Learn more" ads may be awareness ads, but nothing here proves it.

## Which ads, and how many

Labelled: designed ads from the author's own pulls, one per picture. The co-founder's ads are
left out until their use is agreed. That leaves about 12,300 different pictures. Every source gets a third of
the sample, 70/15/15 goes to train, val and test, and brands take turns.

**Plan: 3,000 ads first, up to 6,000 only if it helps.** Labelling everything is not worth it:

- The student is a small model on frozen embeddings, which needs few examples. With the 549 labels
  of August its AUC was still rising at 350 training ads (price 0.86 with 100 ads and 0.92 with
  350, button 0.61 and 0.71). On two targets with more data the gain was small after 1,000 ads:
  shop button 0.922 with 1,000 and 0.934 with 3,400, Bulgarian market 0.968 and 0.974.
- More ads would be more of the same brands: 3,000 ads cover 1,174 brands, all 12,300 cover 2,370,
  and there the largest brand alone has 254.
- Ads without a teacher label are not lost. The scorer uses the answers of the student for every
  ad, because those are also what it gets when the service runs.

Labelling 3,000 more is worth it if the student still gains more than 0.01 AUC on the val brands
between 1,500 and 2,100 training ads. The larger sample starts with the smaller one, so nothing is
paid for twice.

These curves come from a quick trial with random brand splits. They must be measured again with the
real labels before they are used in the thesis.

## Models and cost

Prices per million tokens on 22 December 2026, from the
[OpenAI](https://developers.openai.com/api/docs/pricing) and
[Google](https://ai.google.dev/gemini-api/docs/pricing) price pages:

| Model | Input | Output | Pilot, 180 images | 3,000 ads |
|---|---|---|---|---|
| `gpt-6-luna` | $0.10 | $0.50 | $0.2 | $3 |
| `gemini-3.8-flash` (flex tier) | $0.375 | $1.875 | $0.7 | $11 |
| `gpt-6.1-terra` | $1.00 | $5.00 | $1.7 | $29 |

The costs assume 1,500 output tokens per image, because an earlier run with `gpt-6-luna` was billed
about that. The pilot replaces this guess for every model. Google doubles its price on 1 January
2027. `label-ads` refuses to use the old price after that day.

The size of an image in tokens (`gpt-6-luna` and `gpt-6.1-terra` are not listed) is taken from the
OpenAI rule for `gpt-5.6-luna`: 1.2 tokens per 32 px patch. The bills of the 549 older labels gave
1.24.

## How the teacher is chosen

All models label the same images. The cheapest one that passes wins:

1. **Labels by hand.** The author labels 60 ads without seeing any model answer. A question is used
   only if kappa with these labels is at least 0.6. With 60 ads the interval is wide (about 0.2 on
   each side), so a second set from test brands is needed for the number in the thesis.
2. **Damaged ads.** The generated pairs have a known fault. The teacher sees the damaged and the
   harmless version separately and must give the damaged one the worse answer: readability for
   faded text, text collision for a bad crop, number of groups for clutter. A design question that
   does not notice its own damage is dropped.

The 549 August labels can be compared with `compare-labels --old`, but they were written by a model
too, so they do not decide anything.

## Limits

- One person labels by hand, who is also the author.
- The student can only be as good as the teacher, and copies its mistakes.
- The model names are aliases, so the provider can change the model behind them. Every row
  stores the model, the date and the version of the questions.
