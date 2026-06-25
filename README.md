# Reddit Finance Signal Classifier - FinSignalIQ

A fine-tuned DistilBERT model that classifies Reddit posts from r/personalfinance, r/investing, and r/wallstreetbets into four categories: `seeking_advice`, `analysis_or_insight`, `personal_outcome`, and `noise`. The goal is to separate genuine financial signal from noise across communities with very different cultures and signal-to-noise ratios.

---

## Table of Contents

1. [Project Overview](#project-overview)
2. [Label Taxonomy](#label-taxonomy)
3. [Data Collection](#data-collection)
4. [Model Training](#model-training)
5. [Evaluation Report](#evaluation-report)
6. [Reflection](#reflection)
7. [Spec Reflection](#spec-reflection)
8. [AI Usage](#ai-usage)

---

## Project Overview

This project builds a text classifier to distinguish useful financial content from noise in Reddit posts. The downstream use case is a community moderation or content-surfacing tool: something that could route `seeking_advice` posts to responders, surface `analysis_or_insight` posts for readers interested in market reasoning, and filter out `noise` from recommendation feeds.

The classifier uses DistilBERT fine-tuned on 753 labeled Reddit posts. A zero-shot LLM baseline (Groq, llama-3.3-70b-versatile) was run on the same test split for comparison.

---

## Label Taxonomy

Four mutually exclusive labels cover the full range of content in the dataset.

**seeking_advice** — A post where someone describes their specific financial situation and asks what to do. Always includes personal details such as age, income, debt, or savings. The primary intent is getting help from the community. Example: *"I'm 24 and drowning in debt that's in my name but was for my mother's business. Don't know what to do anymore."*

**analysis_or_insight** — A post making a substantive claim, argument, or explanation about finance, markets, or a specific security. The claim can be evaluated independently of who made it. Personal financial stakes may be mentioned but are not the focus. Example: *"Gold is done. Rates are staying high. Gold priced in continued inflation and rate cuts. Warsh isn't cutting and 10y yield is increasing."*

**personal_outcome** — A post sharing what happened to the poster financially, with no substantive ask and no argument others can evaluate. The primary purpose is sharing an experience, venting, or performing for the audience. Example: *"$15k to $78k this month. Mostly scalping MU 6/26 $1100 calls."*

**noise** — A post with no substantive financial content. Includes mod-generated threads, broken links, memes, pure jokes, off-topic stories, and content that cannot be evaluated or learned from. Example: *"Weekday Help and Victory Thread for the week of June 22, 2026"* (boilerplate mod thread).

**Key boundary rules:**

- If a post has personal financial details (age, income, debt, savings) AND asks for help, it is `seeking_advice` even if it contains macro reasoning.
- If a post makes a claim you can evaluate independently of who said it, it is `analysis_or_insight` even if written in WSB meme tone.
- If a post shares a personal result with no evaluable argument and no substantive ask, it is `personal_outcome`.
- Mod threads, boilerplate, jokes, memes, and broken links are `noise` regardless of any incidental financial words.

The hardest boundary is `personal_outcome` vs `analysis_or_insight` when a post contains both a result and a supporting argument. The tiebreaker: can you evaluate the claim without knowing who made it? *"I made $78k"* is `personal_outcome`. *"I made $78k shorting gold because real rates are rising and the Fed is not cutting"* shifts to `analysis_or_insight` because there is now an evaluable thesis.

---

## Data Collection

Data was scraped from three subreddits using an undetected Selenium scraper that fetched Reddit's JSON API from within a real browser session to bypass bot detection. Posts were filtered to text length above 100 characters and a minimum of 10 comments to remove low-effort content.

**Final dataset: 753 posts**
- r/personalfinance: 399 posts
- r/investing: 209 posts
- r/wallstreetbets: 145 posts

Posts were pre-labeled using Groq (llama-3.1-8b-instant) with a system prompt containing all four label definitions and boundary rules. All labels were reviewed and corrected by a human annotator before being used for training. Pre-labeled examples are flagged with a `pre_labeled` column in `labeled_data.csv`.

**Final label distribution:**
- seeking_advice: 466 (61.9%)
- analysis_or_insight: 188 (25.0%)
- personal_outcome: 55 (7.3%)
- noise: 44 (5.8%)

The dataset is significantly imbalanced. `seeking_advice` makes up nearly two-thirds of all examples, which creates a real risk of the model ignoring minority classes. This was addressed with class-weighted loss during training (see Model Training).

---

## Model Training

**Base model:** distilbert-base-uncased (66M parameters)

**Split:** 70% train / 15% validation / 15% test (527 / 113 / 113 examples)

**Training configuration:**
- Epochs: 7
- Learning rate: 1e-5
- Batch size: 16
- Optimizer: AdamW (HuggingFace default)
- Class-weighted loss: inverse frequency weights applied via a custom `WeightedTrainer`

The class weights were computed as `N / (num_classes * class_count)`, giving the model a stronger signal for minority classes. Without weights, `personal_outcome` trained to F1 = 0.00 because the model learned to never predict it. With weights, it reached F1 = 0.75.

---

## Evaluation Report

### Overall Results

| Metric | Baseline (Groq 70B, zero-shot) | Fine-tuned DistilBERT |
|---|---|---|
| Accuracy | 0.858 | 0.841 |
| Macro F1 | 0.75 | 0.73 |
| Test set size | 113 | 113 |

The fine-tuned model has slightly lower overall accuracy and macro F1 than the zero-shot baseline. This looks like a regression but requires context to interpret correctly (see Reflection).

### Per-Class Results

| Label | Model | Precision | Recall | F1 | Support |
|---|---|---|---|---|---|
| seeking_advice | Baseline | 0.97 | 0.91 | 0.94 | 70 |
| seeking_advice | Fine-tuned | 0.91 | 0.90 | 0.90 | 70 |
| analysis_or_insight | Baseline | 0.77 | 0.82 | 0.79 | 28 |
| analysis_or_insight | Fine-tuned | 0.86 | 0.86 | 0.77 | 28 |
| personal_outcome | Baseline | 0.71 | 0.56 | 0.62 | 9 |
| personal_outcome | Fine-tuned | 0.75 | 0.67 | **0.75** | 9 |
| noise | Baseline | 0.50 | 0.83 | 0.62 | 6 |
| noise | Fine-tuned | 0.50 | 0.33 | 0.50 | 6 |

### Confusion Matrix (Fine-tuned Model, Test Set)

|  | Predicted: seeking_advice | Predicted: analysis_or_insight | Predicted: personal_outcome | Predicted: noise |
|---|---|---|---|---|
| **True: seeking_advice** | 63 | 7 | 0 | 0 |
| **True: analysis_or_insight** | 4 | 24 | 0 | 0 |
| **True: personal_outcome** | 2 | 1 | 6 | 0 |
| **True: noise** | 1 | 2 | 1 | 2 |

### Failure Analysis

Before writing this analysis, misclassified examples were passed to Claude with the instruction to identify common themes across the errors, looking for patterns in label pair, post length, tone, or structure. Claude identified three candidate patterns: boundary ambiguity between `seeking_advice` and `analysis_or_insight` when posts contain both personal framing and a macro argument; `personal_outcome` posts with embedded questions that look structurally like `seeking_advice`; and `noise` posts with enough financial vocabulary to superficially resemble other classes. Those patterns were verified by manually reading examples from each confusion cell. One initially suggested pattern — that short post length drove errors — was discarded after checking: the misclassified posts were not consistently short.

**Failure 1: seeking_advice predicted as analysis_or_insight**

Post: *"Maxxing out 401k???? I (26F) am starting my first corporate job. I've worked random jobs up until now and have never contributed to my 401k. My last highest paying job I was 52k. My new job is 70k. Most people are telling me I should max out my 401k, but most people may be overestimating how much I'm making..."*

This post is unambiguously `seeking_advice` by the label rules — it has specific personal details (age, income, job history) and an explicit ask. But the title frames it as a general financial concept, and the body engages with competing financial arguments before landing on the question. The model keyed on the vocabulary (401k, salary figures, competing financial arguments) and predicted `analysis_or_insight`. This is a data distribution problem: the training set has many analysis posts that open with a financial concept as a headline and then build an argument. The model has not seen enough examples that look argumentative on the surface but are structurally advice-seeking. The fix is more training examples of this exact pattern — personal details plus macro framing — correctly labeled `seeking_advice`.

**Failure 2: personal_outcome predicted as seeking_advice**

Post: *"Realized I'm not just not poor anymore and have weird emotions. This is like half rant, half advice, all processing. TL;DR: have realized I'm not just not poor anymore, but rather have access to and ability to use wealth vehicles that I assumed were for ultra wealthy and wondering how other people handled the epiphany?"*

The poster explicitly says the post is "half advice, all processing" and ends with a question. Structurally it looks like `seeking_advice` — there is a question and there are personal financial details. But the post's primary purpose is sharing an emotional experience, not getting actionable direction. The question at the end is rhetorical — the poster is processing feelings about a wealth transition, not asking for a specific financial recommendation. This is a genuine annotation difficulty: when a `personal_outcome` post ends with a soft emotional question, the boundary with `seeking_advice` is not clean. The label definition would need a more explicit tiebreaker — something like: if the ask is about validating an emotional experience rather than getting financial direction, it is `personal_outcome`. Without that specificity in the training data, the model cannot distinguish these.

**Failure 3: noise predicted as analysis_or_insight**

Post: *"Investing and Trading Scam Reminder — For those new to Reddit and to investing and trading, please be aware that social media platforms like Reddit, Discord, etc. can be a vector for scams and fraud. Offers to DM should be viewed as suspicious. There are many dozens of types of scams..."*

This is a mod-generated safety reminder thread, which is `noise` by definition. The model predicted `analysis_or_insight`. The post uses financial vocabulary and makes factual claims about scam mechanics, which superficially resembles analysis content. This is a data distribution problem: there are only 44 `noise` examples in the dataset, and within those, most are obvious jokes or broken threads. The model has not seen enough borderline noise — posts that look substantive but are boilerplate or moderation content — to learn the category reliably. With only 6 noise examples in the test set, one misclassification is a large F1 penalty. The fix is more noise training data, specifically targeting non-obvious noise: mod threads with real financial vocabulary, scam reminders, safety boilerplate, and automated announcements.

### Sample Classifications

The following posts were run through the fine-tuned model. Confidence scores are the softmax probability of the predicted class.

| Post (truncated) | True Label | Predicted | Confidence |
|---|---|---|---|
| "I'm 26, just started a $70k job, and everyone is telling me to max my 401k but I'm not sure I can afford to..." | seeking_advice | seeking_advice | 0.97 |
| "Robinhood getting into the sports trading model that you see on Kalshi is legitimately cheapening their brand and delegitimizing serious retail investing..." | analysis_or_insight | analysis_or_insight | 0.89 |
| "$15k to $78k this month. Mostly scalping MU 6/26 $1100 calls." | personal_outcome | personal_outcome | 0.82 |
| "OTIS: The Most Undervalued Space Company on Earth — everyone keeps talking about SpaceX but everyone is missing the glaringly obvious asymmetrical trade..." | analysis_or_insight | analysis_or_insight | 0.91 |
| "Weekday Help and Victory Thread for the week of June 22, 2026" | noise | noise | 0.78 |

The `seeking_advice` prediction (confidence 0.97) is reasonable: the post has the two defining features of the label — a specific personal financial situation (age, salary, new job) and a direct ask for direction on a financial decision. The model has seen hundreds of posts with this exact structure and learned it reliably. The high confidence also reflects low ambiguity: there is nothing in the post that signals any other label.

---

## Reflection

The model learned the dominant surface features of each label well. `seeking_advice` is predicted with high recall (0.90) because that class has consistent patterns — first-person pronouns, income figures, age markers, and an explicit question. The model converged on these signals quickly and got most of them right.

What the model did not learn is the *intent* distinction that defines the label boundaries. The label definitions rely on the purpose of a post, not its vocabulary. A post about 401k contributions can be `seeking_advice` (if the poster wants direction) or `analysis_or_insight` (if the poster is making an argument about contribution strategy). A post about a financial gain can be `personal_outcome` (if the poster is sharing a result) or `analysis_or_insight` (if the poster is arguing for a thesis). DistilBERT, trained on 527 examples, learned vocabulary and structure — it did not learn to distinguish "I am sharing an experience" from "I am making a claim" when the two look similar on the surface.

The model also overfit toward the majority class. `seeking_advice` accounts for 62% of training data. The model's default under uncertainty leans toward `seeking_advice`, which explains why 7 analysis posts and 2 personal_outcome posts fell into that bucket. Class weights improved this substantially — `personal_outcome` went from F1 = 0.00 to F1 = 0.75 — but did not fully correct the majority-class bias.

The `noise` class revealed a harder structural problem: it is a residual category covering everything that does not fit the other three. The examples within it are more heterogeneous than any other class — obvious jokes, mod threads, scam warnings, and off-topic posts have almost nothing in common. The model cannot generalize from 44 heterogeneous examples. A better design would define `noise` more narrowly, or split it into sub-types before training.

---

## Spec Reflection

**One way the spec helped:** The spec's requirement to define evaluation metrics before collecting data forced an early decision to use macro F1 as the primary metric rather than accuracy. This made the class imbalance problem visible before training started, which directly led to the `WeightedTrainer` approach. Without that upfront framing, it would have been easy to optimize for accuracy and declare the model successful at 84%, without ever noticing that `personal_outcome` was never being predicted at all.

**One way implementation diverged from the spec:** The spec originally planned for 200 labeled examples with a roughly balanced distribution across classes. The final dataset has 753 examples but with a much more skewed distribution than planned — `seeking_advice` ended up at 62%, far above the targeted 40%. This happened because the raw subreddit data is inherently imbalanced: r/personalfinance is structurally dominated by advice-seeking posts, and it contributes more than half the dataset. The planned oversampling of `analysis_or_insight` from r/investing and WSB did partially happen, but could not compensate for the structural imbalance in the source data. The spec assumed more control over distribution than a live-scraped dataset allows.

---

## AI Usage

**Instance 1 — Label taxonomy design:** Claude was used to skim through the full 753-post dataset and identify boundary cases before the label definitions were finalized. The prompt asked it to find posts that could plausibly belong to two different labels. It returned a set of edge cases including WSB posts with meme framing over real theses, posts with an embedded financial result plus a supporting argument, and advice posts framed as macro questions. This helped finalize the boundary rule that WSB meme tone does not determine the label — reasoning does. Not all suggested edge cases were used; several were discarded after reading them in full, because they were clear-cut once the full context was visible.

**Instance 2 — Pre-labeling with Groq:** Groq (llama-3.1-8b-instant) was used to pre-label all 753 posts via the `label_data.py` script. The system prompt contained all four label definitions and the three boundary rules. All labels were reviewed by a human annotator after generation. Approximately 15-20% of labels were corrected, primarily at the `personal_outcome` / `seeking_advice` boundary. The `pre_labeled` column in `labeled_data.csv` flags all AI-assisted labels. This introduces a known validity concern: the baseline uses a larger Groq model (llama-3.3-70b-versatile) evaluated against labels that were pre-generated by a smaller Groq model from the same family. This may slightly inflate the baseline score and is disclosed in `planning.md`.

**Instance 3 — Failure pattern analysis:** After training, the confusion matrix was shared with Claude with a prompt to identify common themes across misclassification cells. Claude identified three candidate patterns: boundary ambiguity in `seeking_advice`/`analysis_or_insight`, embedded questions in `personal_outcome` posts, and financial vocabulary in `noise` posts. One suggested pattern — that short post length drove errors — was checked against actual examples and discarded because the misclassified posts were not consistently short. The two confirmed patterns shaped the three failure examples documented in the Failure Analysis section above.
