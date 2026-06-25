# Planning Document: Reddit Finance Signal Classifier

## Community

This project uses posts from three finance-related subreddits: r/personalfinance, r/investing, and r/wallstreetbets. Together they represent a wide spectrum of financial discourse, from a first-generation college student asking how to open a Roth IRA to a WSB trader posting a million-dollar options position with a one-sentence thesis. Each subreddit has a different culture and signal-to-noise ratio, which makes the combined dataset richer and harder to classify than any single community would be.

The discourse is varied enough to be interesting because all three subreddits mix substantive content with noise in different proportions. r/personalfinance is mostly genuine help-seeking but has filler and mod threads. r/investing has real analysis alongside speculative opinion dressed up as analysis. r/wallstreetbets has occasional sharp market reasoning buried inside meme culture and gain-flexing posts. A classifier that works across all three has to learn content quality, not just surface vocabulary.

The community was chosen because financial content has real stakes. Misclassifying noise as insight could lead someone to act on bad information. That makes the classification task meaningful, not just academic.


## Labels

Four labels cover the full range of content in this dataset with clean mutual exclusivity.

### seeking_advice
A post where someone describes their specific financial situation and asks what to do. Always includes personal details such as age, income, debt, or savings. The primary intent is getting help from the community.

Example 1: "I'm 24 and drowning in debt that's in my name but was for my mother's business. Don't know what to do anymore."
Example 2: "Teacher just starting a Roth IRA. 51 years old. I have a 403b since 2017 but because teacher salaries aren't exactly high I've only been contributing 3%."

### analysis_or_insight
A post making a substantive claim, argument, or explanation about finance, markets, or a specific security. The claim can be evaluated independently of who made it. Personal financial stakes may be mentioned but are not the focus.

Example 1: "If the S&P 500 is such a reliable long-term investment, why don't banks offer 20-year investment loans?" (explores a real structural question with implicit reasoning)
Example 2: "Gold is done. Rates are staying high. Gold priced in continued inflation and rate cuts. Warsh isn't cutting and 10y yield is increasing." (short thesis with an evaluable argument)

### personal_outcome
A post sharing what happened to the poster financially, with no substantive ask and no argument others can evaluate. The primary purpose is sharing an experience, venting, or performing for the audience.

Example 1: "$15k to $78k this month. Mostly scalping MU 6/26 $1100 calls."
Example 2: "Good enough to screenshot good enough to sell right? Decided a 3k loss was not good enough so sold at a 15k loss."

### noise
A post with no substantive financial content. Includes mod-generated threads, broken links, memes, pure jokes, off-topic stories, and content that cannot be evaluated or learned from.

Example 1: "Weekday Help and Victory Thread for the week of June 22, 2026" (boilerplate mod thread)
Example 2: "Story time: Went to my local dunkin donuts today. A kid named Charlie invested in SpaceX IPO and now thinks he's hot shit." (a joke with no financial content)


## Hard Edge Cases

The hardest boundary is between personal_outcome and analysis_or_insight when a post contains both a personal result and a supporting argument. The resolution rule is: can you evaluate the claim independently of who made it? "I made $78k shorting gold" is personal_outcome. "I made $78k shorting gold because real rates are rising and the Fed is not cutting" shifts to analysis_or_insight because there is now an evaluable thesis anyone can assess.

The second hard case is between seeking_advice and analysis_or_insight when a post contains a macro argument framed as a personal question. "Are you factoring in the likely overvalued market into your retirement projections?" sounds analytical but is really someone processing personal retirement anxiety. The tiebreaker: does the post include personal financial details like age, savings, or income? If yes, seeking_advice wins regardless of analytical framing.

The third hard case is WSB posts where meme framing hides real content. The rule is to read for reasoning, not tone. A post written entirely in WSB slang that contains a genuine industry thesis gets labeled analysis_or_insight.


## Data Collection Plan

Data was collected from three subreddits using an undetected Selenium scraper that fetched Reddit's JSON API from within a real browser session, bypassing bot detection. Posts were filtered to text length above 100 characters and minimum 10 comments to remove low-effort content.

Current dataset: 753 posts across r/personalfinance (399), r/investing (209), r/wallstreetbets (145).

Target label distribution for 200 labeled examples:

| Label | Target count | Why |
|---|---|---|
| seeking_advice | 80 | Most common type, needs strong representation |
| analysis_or_insight | 60 | Less frequent but high value, needs oversampling |
| personal_outcome | 40 | Concentrated in WSB |
| noise | 20 | Easy to identify, fewer examples needed |

If analysis_or_insight is underrepresented after 200 examples, the plan is to specifically sample from r/investing and r/wallstreetbets DD posts, which have the highest density of analytical content. If personal_outcome is underrepresented, sample more from WSB gain/loss threads.


## Evaluation Metrics

Accuracy alone is not enough because the label distribution is imbalanced. seeking_advice makes up roughly 67% of the dataset, so a model that always predicts seeking_advice would score 67% accuracy without learning anything useful.

The primary metric will be macro F1-score, which averages F1 across all labels equally regardless of class size. This penalizes the model for ignoring minority classes like analysis_or_insight and noise.

Per-class precision and recall will also be tracked separately. Precision on analysis_or_insight matters most for the downstream use case: if someone is using the classifier to surface good analytical content, false positives (noise labeled as insight) are more damaging than false negatives. So precision on analysis_or_insight is a secondary priority metric.

A confusion matrix will be inspected manually after evaluation to understand which label pairs the model confuses most. The expected hard pair is seeking_advice vs. analysis_or_insight, and the matrix will confirm whether that assumption holds.


## Definition of Success

A macro F1-score above 0.70 across all four labels would make this classifier genuinely useful. At that level it is correct enough that a community moderation tool or content feed filter could use it to surface signal over noise with meaningful improvement over random selection.

A macro F1 below 0.55 means the label boundaries are too fuzzy or the training data is too small to generalize. In that case the next step would be to merge the two most-confused labels rather than collecting more data.

Per-class F1 for analysis_or_insight should be above 0.60. This is the most valuable class for downstream use and the hardest to classify, so a lower bar is acceptable relative to seeking_advice but it cannot be near zero.

The classifier would be considered good enough for deployment in a real community tool if it achieves macro F1 above 0.70 on a held-out test set of at least 50 examples not seen during training.


## AI Tool Plan

### Label stress-testing
Before annotating 200 examples, label definitions will be stress-tested by prompting an LLM with the four definitions and asking it to generate 10 posts sitting at the boundary between two labels, specifically seeking_advice vs. analysis_or_insight and personal_outcome vs. noise. If the generated posts cannot be cleanly classified using the current rules, the definitions will be tightened before annotation begins. This step has partially been completed during planning using Claude to identify real edge cases from the 753-post dataset.

### Annotation assistance
Claude will be used to pre-label a batch of 50 examples before human review. The prompt will include the four label definitions and the three boundary rules from the Hard Edge Cases section. All pre-labeled examples will be reviewed and corrected by the annotator before being added to the training set. Pre-labeled examples will be flagged with a column in the CSV to track which labels were AI-assisted vs. human-only, for disclosure purposes.

## Baseline Results

The baseline was established using Groq (llama-3.3-70b-versatile) in zero-shot mode on the test split of 113 examples, using the label definitions from this document as the prompt.

Overall accuracy: 0.858
Macro F1: 0.75

Per-class results:

| Label | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| seeking_advice | 0.97 | 0.91 | 0.94 | 70 |
| analysis_or_insight | 0.77 | 0.82 | 0.79 | 28 |
| personal_outcome | 0.71 | 0.56 | 0.62 | 9 |
| noise | 0.50 | 0.83 | 0.62 | 6 |

seeking_advice scores highest because the pattern is consistent and easy to recognize — personal details plus an explicit question. The model struggles most with personal_outcome (recall 0.56) — it misses nearly half of these posts, likely confusing them with seeking_advice when a post shares an experience but also has a question embedded in it. noise has low precision (0.50), meaning the model is over-predicting the noise label on posts that are actually substantive.

Hypothesis for fine-tuning: the fine-tuned model should improve most on personal_outcome and noise because those classes depend on boundary rules specific to this taxonomy. A generic LLM doesn't know the exact definition of personal_outcome as defined here — a model trained on these labeled examples should learn it.

Note on baseline validity: the ground truth labels were pre-labeled using Groq (llama-3.1-8b-instant) and then reviewed and corrected. The baseline uses a different Groq model (llama-3.3-70b-versatile). There is some overlap in the labeling pipeline which may slightly inflate the baseline score. This is disclosed here for transparency.


### Failure analysis
After model evaluation, the list of wrong predictions will be given to Claude with the instruction to identify patterns in misclassifications before writing up results. The analysis will look for: whether errors cluster around a specific label pair, whether errors correlate with post length or subreddit, and whether the model is confusing tone with content type (a known risk with WSB posts). Any patterns identified by the AI will be verified by manually reading a sample of the misclassified posts before including them in the writeup.
