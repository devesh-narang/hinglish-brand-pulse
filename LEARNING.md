# Learning notes: Hinglish Brand Pulse

My study notes for defending this project in interviews. One section per phase.

---

## Phase 1: Big picture

### The problem in one breath
Indian brands get thousands of social-media comments a week, many in **Hinglish** (Hindi typed in English letters, mixed with English, e.g. *"delivery bahut late thi 😡"*). A marketing agency needs to know three things:
- whether people are happy or angry (**sentiment**),
- **what about** (delivery? price? the ad?) (**aspects**),
- **when** it suddenly got worse (**spike alerts**).

This project does all three and shows the results on a dashboard.

### Who would use it
- **Account managers / social-media teams at an agency** (e.g. Social Beat) who report to brand clients every week.
- **Brand managers** at boAt, Swiggy, etc., who want early warning ("delivery complaints tripled this week").

### End-to-end flow
```
 [1] GET COMMENTS                 [2] CLEAN                [3] PREDICT (per comment)
 YouTube API (youtube.py)  ──►  normalize.py         ──►  predict.py  BrandPulse
 or synthetic demo                @user, no links,         ├─ overall sentiment   (TF-IDF or transformer)
 (demo_data.py)                   nhi→nahi, 😡→words       ├─ which aspects?      (multi-label detector)
                                                           └─ sentiment per aspect (pair model)
                                                                    │
 [6] SHOW                     [5] ALERT                  [4] ADD UP (per brand, per week)
 app/app.py (Streamlit)  ◄──  analytics.py           ◄──  analytics.py
 dashboard, compare,          rolling z-score             weekly_sentiment(), aspect_breakdown()
 try-a-comment, report        spike_alerts(),
                              aspect_spike_alerts()
                              weekly_report()

 OFFLINE (training, run once):
 SentiMix tweets ─► baseline.py / train_transformer.py ─► domain.py (adapt to brand comments)
 brand labels    ─► aspects.py (aspect detector + aspect-sentiment)
                 ─► models/*.pkl, models/sentiment_*  (loaded by predict.py)
```
Two halves:
- **Offline (training):** you train models once and save them in `models/`.
- **Online (using):** `score.py` runs the saved models over comments, and `app/app.py` shows the results.

### Every folder and main file
| Path | What it does (one line) |
|---|---|
| `src/brandpulse/config.py` | Shared settings: folder paths, the 3 sentiment labels, the 8 aspects, the 5 brands, the random seed (`set_seed`, line 58). |
| `src/brandpulse/normalize.py` | Text cleaning: `clean()` (line 80) hides handles/links; `normalize()` (line 129) also fixes stretched letters, spelling variants, emojis. |
| `src/brandpulse/data/sentimix.py` | Reads the SemEval SentiMix tweet files (one word per line, CoNLL format) into tables; `parse_conll()` line 36. |
| `src/brandpulse/data/youtube_hf.py` | Loads a public, hand-labelled Hinglish YouTube comment set (CC-BY), used to test "does a tweet model work on YouTube?". |
| `src/brandpulse/data/youtube.py` | Collector for real brand comments via the YouTube Data API. **Written, never run**: there's no API key. |
| `src/brandpulse/data/labels.py` | Reads the aspect-labelled brand comments (`-|d-,cs-|text` format) and makes the 200-comment test ("gold") split, `split_gold()` line 75. |
| `data/labeled/synthetic/*.txt` | ~960 brand comments **written by the AI (synthetic), not real people**, with labels. |
| `src/brandpulse/baseline.py` | Simple model: TF-IDF character/word n-grams + logistic regression (`make_pipeline`, line 29). |
| `src/brandpulse/train_transformer.py` | Fine-tunes a pretrained transformer (MuRIL / Hing-RoBERTa / XLM-R) on SentiMix with early stopping. |
| `src/brandpulse/domain.py` | Domain adaptation: retrains so a tweet model also works on brand comments (`tfidf_domain`, line 44). |
| `src/brandpulse/aspects.py` | Aspect models: TF-IDF detector, transformer detector, zero-shot NLI, aspect-sentiment pair model. |
| `src/brandpulse/predict.py` | `BrandPulse` class (line 50): loads the best available models and predicts everything for a list of comments; `sarcasm_flag()` line 31. |
| `src/brandpulse/score.py` | Runs `BrandPulse` over a file of comments and saves predictions for the app. |
| `src/brandpulse/demo_data.py` | Builds the **simulated** 12-week timeline with 3 planted incidents so alerts have something to find. |
| `src/brandpulse/analytics.py` | Weekly tables, rolling z-score spike alerts, and the rule-based weekly report. |
| `src/brandpulse/metrics.py` | Macro-F1, per-class F1, confusion-matrix plots: the same scoring for every model. |
| `src/brandpulse/agreement.py` | Compares the AI's pre-labels with *your* hand labels (Cohen's kappa). |
| `src/brandpulse/errors.py` | Samples 30 wrong predictions for error analysis. **Not run yet.** |
| `src/brandpulse/speed.py` | CPU speed test, ONNX export, int8 quantization. **Not run yet.** |
| `app/app.py` | Streamlit dashboard (5 tabs). |
| `app/label_tool.py` | Streamlit page for you to hand-check 200 comments ("blind mode" hides the AI label). |
| `app/demo/scored_demo.parquet` | The predictions the public demo shows (synthetic data). |
| `tests/` | 34 pytest tests (normalisation, parsing, alerts, labels, agreement, predict). |
| `notebooks/` | `01_explore_data.ipynb` (looking at data) and `train_colab_kaggle.ipynb` (GPU training). |
| `scripts/` | Model download/convert, the full CPU training run, building the Hugging Face Space folder. |
| `docs/` | `how_it_works.md`, `labeling_guide.md`, `deploy.md`. |
| `reports/results/`, `reports/figures/` | Saved scores (JSON) and confusion-matrix images. |
| `models/` (gitignored) | Trained models: `.pkl` (TF-IDF) and folders (transformers). |
| `Dockerfile`, `requirements*.txt`, `pyproject.toml` | How to install/run/deploy. |

### What is actually finished (honest status, checked 8 Dec 2026)
- **Done, with numbers:**
  - TF-IDF baseline: 0.687 macro-F1 on SentiMix test.
  - XLM-R: 0.695 test, but only 0.402 on the YouTube set.
  - Domain adaptation for TF-IDF: 0.261 → 0.771 on synthetic brand comments.
  - TF-IDF aspect detector: 0.825 micro-F1 (synthetic).
  - Alerts, app, 34 tests passing.
- **Not done:**
  - Hing-RoBERTa and MuRIL training (stopped).
  - Transformer domain adaptation.
  - Transformer aspect models and the zero-shot comparison.
  - Speed/ONNX test, error analysis.
  - Real YouTube data.
  - Your 200 hand-checked labels.

### Early resume warnings (full check in Phase 6)
- "**27 tests**": there are now **34**.
- "**Hindi**": Devanagari Hindi is barely handled (a handful of synthetic examples, no separate evaluation). Don't claim it as a feature.
- "**0.83 micro-F1**" and "**0.26 → 0.77**": measured on **synthetic comments written and labelled by an AI**, never checked by a human. Keep the word "synthetic" for both.
- "**a model scoring 0.69**": that model is the **TF-IDF baseline**, not a transformer. Be ready to say so.

### Deep dive: what the project is really about

**1. The business situation.** boAt posts a new earbuds ad on YouTube. Within a week it has 3,000 comments. Some praise the bass, some complain the order is late, some joke about the actor. The brand pays an agency to tell them every Monday: *are people happy, what are they unhappy about, and did anything go wrong this week?* A human can read about 200 comments an hour, so 5 brands × 3,000 comments is about 75 hours of reading per week. That is the cost this tool removes.

**2. Why Hinglish is hard for computers.**
- *No fixed spelling*: "nahi", "nhi", "nai", "nahin" are one word. To a computer they are four unrelated strings.
- *Two languages in one sentence*: "Delivery **bahut late** thi, **refund** bhi nahi mila." English-only models don't know "bahut" (very). Hindi models expect Devanagari (बहुत), not Roman letters.
- *Stretched words and emojis*: "bahuttt bekarrr 😡😡".
- *Slang and sarcasm*: "mast" (great), "bakwas" (rubbish). "wah kya fast delivery, sirf 2 ghante 🙂" is a complaint written as praise.

**3. The three outputs for one comment** (the `Prediction` class, `src/brandpulse/predict.py:41`):

Input: *"Khana accha tha par delivery 1 ghanta late 😡"* (numbers below are illustrative, to show the shape)
```
sentiment       : negative            (overall mood)
sentiment_probs : {negative 0.81, neutral 0.12, positive 0.07}   (how sure)
aspects         : {product_quality: positive, delivery: negative}
sarcasm         : False
```

**4. Aspect-based sentiment, and why "overall" is not enough.** "Overall negative" tells the brand nothing it can act on. The aspect view says *the food is fine, delivery is the problem*, so the brand calls its logistics team, not its chefs. The 8 aspects (`config.py:33`) roughly map to teams inside a company:

| Aspect | Team that acts on it |
|---|---|
| price | pricing / offers |
| product_quality | product / R&D |
| delivery | logistics |
| customer_service | support |
| ads_campaign | marketing (the agency itself!) |
| packaging | supply chain |
| app_website | tech |
| other | catch-all |

One comment can have **several** aspects. That's why the detector is *multi-label* (8 yes/no decisions), not one choice out of 8.

**5. From single comments to decisions.** One comment means nothing; the trend does.
- `weekly_sentiment()` (`analytics.py:28`) groups by brand and week. It computes the % positive / neutral / negative and **net sentiment = %positive − %negative** (line 43). For example, 30% positive and 50% negative gives −0.20.
- `spike_alerts()` (`analytics.py:102`) asks: *is this week's negative share unusually high compared with the last 6 weeks for this brand?* It measures that in standard deviations (a **z-score**). It fires only if z ≥ 2.5, the week has at least 15 comments, and at least 25% are negative.
- `aspect_spike_alerts()` (`analytics.py:121`) does the same per aspect, e.g. "delivery complaints went from about 1 a week to 13".
- `weekly_report()` (`analytics.py:166`) turns those numbers into fixed English sentences. There's no AI writer, so it cannot make things up.

**6. Where machine learning comes in.** This is *supervised learning*: show the computer thousands of comments with the right answer, and it learns patterns.
- **SentiMix** (SemEval-2020 Task 9): about 20,000 Hinglish tweets that researchers labelled positive / neutral / negative. It's an official competition benchmark with a fixed split: 14k train, 3k dev (for tuning), 3k test (scored once at the end).
- **Hinglish YouTube set**: 3.2k hand-labelled YouTube comments, used to check "does a tweet model work on YouTube?".
- **Brand set**: about 960 brand comments with aspect labels. **Synthetic**: the AI wrote and labelled them, because no YouTube API key existed. The pipeline is real; this data is not.

**7. The models, in one line each** (details in Phase 3):
- **TF-IDF + logistic regression** (`baseline.py`): cut text into little letter chunks ("nah", "ahi"), count them, and learn a weight per chunk. Simple, fast, and robust to spelling variants.
- **Transformers** (`train_transformer.py`): big pretrained "readers" (XLM-R, MuRIL, Hing-RoBERTa) that already know language, *fine-tuned* on SentiMix. Only XLM-R finished (0.695 on the SentiMix test).
- **Zero-shot NLI** (`aspects.py:211`): ask a model "does this comment imply *it is about delivery*?" without any training labels. Written, not run.

**8. The headline finding: domain shift.** The TF-IDF model scored **0.687** macro-F1 on SentiMix test, but only **0.261** on brand comments. It called most complaints "neutral", because SentiMix is mostly *political* tweets. XLM-R showed the same pattern: 0.695 on tweets, 0.40 on real YouTube comments. Analogy: a doctor trained only on adults is not automatically good with children. The fix is `domain.py`: also train on YouTube and brand comments, giving brand comments extra weight (weight picked on a validation split, never on the test set). The score rose to **0.771**, while tweets only dropped to 0.663. *Lesson an interviewer likes: a benchmark score does not prove the model works on your client's data.*

**9. What is real vs simulated (say this before they ask).**
- Real: SentiMix and YouTube datasets, all the code, the baseline / XLM-R / domain-adaptation numbers, and the tests.
- Synthetic: the brand comments and their labels. Brand scores are optimistic, because the same author wrote the training and test comments.
- Simulated: the 12-week dashboard timeline. It has 3 *planted* incidents (`demo_data.py:29`): Swiggy delivery, Zomato app, Mamaearth quality. That lets us check that the alerts find exactly those, like a fire drill.

**10. The demo app** (`app/app.py:85`) has five tabs:
- Brand dashboard: trend, aspects, alerts, worst comments.
- Compare two brands.
- Try a comment.
- Weekly report.
- Model results.

**11. 30-second interview pitch.**
> "Indian brands get thousands of Hinglish comments a week, and English sentiment tools misread them. I built a pipeline that predicts overall sentiment, eight business aspects, and the sentiment towards each aspect, then rolls them up per brand per week and raises z-score alerts when complaints spike. The interesting result was domain shift: a model scoring 0.69 on the SemEval Hinglish benchmark dropped to 0.26 on brand-style comments. Mixing in-domain data into training brought it to 0.77. The brand data is synthetic because I had no API access, so I'm upfront that those numbers are optimistic. The collector for real YouTube data is built and ready."

### Phase 1 quiz (answers + corrections added after I reply)
1.
2.
3.
