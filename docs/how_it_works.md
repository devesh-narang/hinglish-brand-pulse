# How it works (plain English)

This page walks through the pipeline from raw comment to weekly report and explains every important decision, so you can defend it in an interview. Numbers quoted here come from `reports/results/` and are repeated in the README.

```
YouTube comments ─► clean + normalise ─► sentiment model ─┐
                                    └──► aspect detector ──┼─► per-aspect sentiment ─► weekly tables ─► z-score alerts ─► report
```

## 1. The problem

A marketing agency manages many brands. Each brand gets thousands of comments a week, a large share of them in Hinglish: Hindi written in English letters, mixed with English, e.g. *"delivery bahut late thi, support ne kuch nahi kiya 😡"*. Most sentiment tools are trained on clean English and miss these. Even a correct "negative" label is not enough. The account team needs to know *what* people are unhappy about (delivery? price? the new ad?) and *when it changed*.

So the tool predicts three things per comment: overall sentiment, which aspects are mentioned, and the sentiment towards each aspect. It then adds them up per brand and week.

## 2. Data

| Data | What it is | Used for | Licence / terms |
|---|---|---|---|
| SentiMix (SemEval-2020 Task 9) | 20k Hinglish tweets, labelled positive / neutral / negative | training and benchmarking sentiment | research use; HF mirror `RTT1/SentiMix` lists OpenRAIL |
| Hinglish YouTube comments | 3.2k hand-labelled YouTube comments (food, music, Bollywood) | testing how well a tweet-trained model moves to YouTube; extra training data in the domain step | CC-BY-4.0, `shae2977/hinglish-youtube-sentiments-dataset` |
| Brand comments | ~960 comments about boAt, Mamaearth, Zomato, Swiggy and Nykaa, with aspect labels | aspect models, domain adaptation, demo | **synthetic**: written by Claude, because no YouTube API key was available during the build |

**Why synthetic brand comments, and why that matters.** The YouTube Data API needs a key tied to a Google account, and the project rule was not to create accounts or scrape without one. The collector (`src/brandpulse/data/youtube.py`) is complete and runs as soon as a key is in `.env`. Until then, the brand set is hand-written, and that has one big consequence: the train and test comments were written by the same author, in the same style. **Scores on the brand set are therefore optimistic.** They show the pipeline works, not how it performs on real YouTube data. The 200-comment gold set plus the labeling tool exist so you can replace them with real, human-checked numbers.

**Splits.** SentiMix keeps its official split: 14k train, 3k dev, 3k test. The brand set gets a fixed 200-comment gold/test set (40 per brand, seed 42). A further 15% of the remaining comments is held out as *brand-val* for choosing settings. Rule: *test sets are only used once, at the end*. Every choice (regularisation strength, learning rate, brand weight, best checkpoint) is made on dev or brand-val.

## 3. Cleaning and normalisation (`normalize.py`)

Always on (`clean`): user handles become `@user` and links are removed. They carry no sentiment, and a model can otherwise memorise "this account is always negative".

Optional (`normalize`, used in the ablation):
- **Stretched letters**: `bahuttt` → `bahutt`, `!!!!` → `!`. Two letters are kept, not one, because real words have doubles (*good*, *accha*).
- **Spelling variants**: a hand-made table maps `nhi / nai / nahin` → `nahi`, `bhot / bohot` → `bahut`, and so on. Only unambiguous words are included. `me` is left alone because it is also English.
- **Emojis to words**: 😡 → `emoji_enraged_face`. Pretrained models already know the words "enraged face", but may tokenise the raw emoji badly.

## 4. Sentiment models

**Baseline: TF-IDF character n-grams + logistic regression.** It cuts every comment into overlapping 2- to 5-letter pieces and learns a weight for each piece. This suits Hinglish because `nahi`, `nhi` and `nai` share pieces even though the words differ. It trains in seconds, runs in about 1 ms per comment, and is very easy to explain. Its strength `C` is picked on dev.

**Transformers.** Three pretrained encoders, each fine-tuned with the Hugging Face `Trainer`:
- `google/muril-base-cased`: Google's model pretrained on 17 Indian languages, including *transliterated* (romanised) text.
- `l3cube-pune/hing-roberta`: XLM-R further pretrained on Hinglish tweets by L3Cube Pune.
- `xlm-roberta-base`: the general multilingual model the other two are compared against.

Training details:
- AdamW, 10% warm-up, weight decay 0.01, batch 32.
- Max 96 tokens with dynamic padding: each batch is padded only to its own longest comment.
- The model is evaluated on dev twice per epoch. **Early stopping** ends training after 2 evaluations without improvement, and the best checkpoint (not the last) is kept.
- Seeds are fixed.

## 5. Domain adaptation: the most important finding

A model trained only on SentiMix scored about 0.69 macro-F1 on the SentiMix test set, but only about 0.26 on brand comments. It labelled most complaints "neutral". SentiMix is mostly political tweets, and what counts as "neutral" there does not match a customer complaint. **A good benchmark number does not mean the model works on your client's data.**

The fix is to train on a mix: SentiMix, the YouTube set, and the brand training comments, with the brand comments up-weighted. The weight (1, 3, 5 or 10) is chosen on brand-val. For transformers this is a second fine-tuning stage that starts from the SentiMix model, so the model keeps its Hinglish knowledge. We report both test sets so the small loss on tweets is visible.

## 6. Aspects (`aspects.py`)

**Detection is multi-label.** One comment can be about delivery *and* customer service, so each of the 8 aspects gets its own yes/no decision with a sigmoid, at threshold 0.5. We compare three approaches:
1. TF-IDF + one logistic regression per aspect (baseline).
2. A fine-tuned transformer with 8 outputs.
3. **Zero-shot**: a multilingual NLI model (`mDeBERTa-v3-base-xnli`) answers "does this comment imply *This comment is about delivery speed, late orders…*?" No labels are needed. This is the "what do I get for free" reference. The original plan was a local LLM through Ollama. That was not installed, and an NLI model is the standard zero-shot classifier that runs on CPU, so it stands in. The code accepts any local model.

**Aspect sentiment is a pair classifier.** The input is the pair ("delivery", comment) and the output is positive / neutral / negative. It starts from the SentiMix sentiment model, so it already reads Hinglish sentiment and only has to learn to focus on one aspect. That is what lets *"Khana accha tha par delivery late"* come out as product quality = positive and delivery = negative.

Metrics: micro-F1 (all aspect decisions pooled) and macro-F1 (average over aspects, so rare aspects like packaging count equally). We also report an end-to-end F1 where both the aspect *and* its sentiment must be right.

## 7. From comments to decisions (`analytics.py`)

- **Weekly table**: per brand and ISO week, the volume, the share of each sentiment, and *net sentiment* = %positive − %negative.
- **Spike alert (rolling z-score)**: z = (this week − mean of the previous 6 weeks) / their standard deviation. Three safeguards:
  - only *previous* weeks form the baseline, so a spike cannot raise its own bar;
  - the standard deviation has a floor (8 percentage points overall, 1 comment per aspect), so a few unusually calm weeks don't turn normal noise into alarms;
  - an alert also needs enough comments that week (15) and a meaningful level (≥25% negative).
- **Aspect alerts** run the same test on the weekly count of negative mentions per aspect. They catch problems hidden in the overall number, e.g. an app outage at a brand whose comments are already mostly negative.
- **Checking the alerts.** The demo timeline has three planted incidents. The alert logic finds exactly those three and nothing else, both on the true labels and on the model's predictions (see README). This works like a fire drill.
- **Weekly report**: fixed sentences filled with numbers (volume, net change, rising complaints, most praised aspect, an example comment). No language model writes it, so every sentence can be traced back to the dashboard. An account manager can trust it, and it cannot invent things.

## 8. Sarcasm

*"wow super fast delivery, sirf 12 din lage 🙃"* is negative, but every word except "12 din" looks positive. No labelled Hinglish brand-sarcasm dataset was available, so instead of a weak classifier we raise a **flag**: praise words or 🙂🙃👏 next to complaint cues. The flag means "a human should look at this", and the error analysis measures how often sarcasm causes mistakes.

## 9. Speed

Agencies score millions of comments, so CPU cost matters. `speed.py` measures ms per comment one at a time and in batches of 32, for four variants:
- the TF-IDF baseline,
- the transformer in PyTorch,
- the transformer exported to **ONNX**,
- ONNX with **int8 dynamic quantization** (weights stored as 8-bit integers, about 4× smaller).

## 10. Known limitations

- The brand comments and timeline are synthetic, so brand-level scores are optimistic and the trends are simulated.
- Training was done on a laptop CPU with one seed per model. The Colab/Kaggle notebook runs extra seeds for mean ± std.
- Devanagari Hindi gets only basic support: it is in the training data of the encoders and appears in a few labelled comments. It was not evaluated separately on a large set.
- The aspect list is fixed. A new brand category (e.g. fintech) would need new aspects and labels.
