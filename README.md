# Hinglish Brand Pulse

Aspect-based sentiment for Indian brand comments written in Hinglish (Hindi in Roman script mixed with English), English and Hindi. For each comment it predicts overall sentiment, the aspects mentioned (price, product quality, delivery, customer service, ads/campaign, packaging, app/website, other) and the sentiment towards each one. It then rolls the results up per brand and week and raises an alert when complaints spike.

> **Status (4 Dec 2026): work in progress.** The baseline, domain adaptation, TF-IDF aspect models, analytics, alerts, demo app, labeling tool and deploy setup are done and tested. **The transformer runs (MuRIL, Hing-RoBERTa, XLM-R) have not been trained yet.** The laptop CPU managed only about 2 samples/s, so run them on a free GPU with `notebooks/train_colab_kaggle.ipynb`. Brand comments are **synthetic** until a YouTube API key is added (see Limitations).

## Why it matters to an agency
Brand teams cannot read thousands of Hinglish comments a week, and English-only tools misread them. This tool shows *what* people are unhappy about (delivery, price, the new ad), *when* it changed, and drafts a weekly report from those numbers.

## Architecture
```mermaid
flowchart LR
  A[YouTube Data API v3<br/>comments + timestamps] --> B[clean + normalise<br/>handles, links, nhi→nahi, emojis]
  B --> C[sentiment model<br/>TF-IDF / fine-tuned encoder]
  B --> D[aspect detector<br/>multi-label]
  D --> E[aspect-sentiment<br/>pair classifier]
  C --> F[weekly tables per brand]
  E --> F
  F --> G[rolling z-score alerts<br/>overall + per aspect]
  F --> H[rule-based weekly report]
  G --> I[Streamlit dashboard]
  H --> I
```

## Results so far
| Model | SentiMix test macro-F1 (3,000 tweets) | Brand comments macro-F1 (200 held out)* |
|---|---|---|
| TF-IDF char+word n-grams + LR (SentiMix only) | **0.687** | 0.261 |
| same, no text normalisation | 0.683 | n/a |
| TF-IDF, domain-adapted (SentiMix + YouTube + brand, weight chosen on brand-val) | 0.663 | **0.771** |
| MuRIL / Hing-RoBERTa / XLM-R | to be trained on GPU | to be trained on GPU |

| Aspect detector (200 held-out brand comments)* | micro-F1 | macro-F1 |
|---|---|---|
| TF-IDF + one-vs-rest LR | 0.825 | 0.791 |

\* The brand comments are synthetic and written by the same author as the training comments, so these scores are optimistic.

**Key finding:** a model scoring 0.69 on the public tweet benchmark scores 0.26 on brand comments, because it calls most complaints "neutral". Mixing in in-domain data brings it to 0.77. Alert check: on the simulated 12-week timeline, the alerts find exactly the three planted incidents and raise no false alarms.

## Run it
```powershell
py -3.11 -m venv .venv; .venv\Scripts\activate
```
```powershell
pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu; pip install -r requirements.txt; pip install -e .
```
```powershell
python -m brandpulse.data.sentimix; python -m brandpulse.baseline; python -m brandpulse.domain; python -m brandpulse.score --tfidf-only
```
```powershell
streamlit run app/app.py
```
Getting the data (SentiMix CoNLL files from `RTT1/SentiMix`, YouTube set from `shae2977/hinglish-youtube-sentiments-dataset`) is shown in the notebook. Tests: `pytest` (27 passing). Gold labeling: `streamlit run app/label_tool.py`, then `python -m brandpulse.agreement`. Deploy: [docs/deploy.md](docs/deploy.md). Design decisions: [docs/how_it_works.md](docs/how_it_works.md).

## Data sources and terms
- **SemEval-2020 Task 9 SentiMix** (Hinglish tweets): research use; the HF mirror `RTT1/SentiMix` lists OpenRAIL. Not redistributed here.
- **Hinglish YouTube comments** (`shae2977`): CC-BY-4.0, used for out-of-domain testing and domain adaptation.
- **YouTube Data API v3**: use your own key in `.env`. Raw comments stay in gitignored `data/` and are refreshed or deleted within 30 days. Only aggregates are published.
- **Brand comments in `data/labeled/synthetic/`**: written by Claude for this project. They are not real users.

## Limitations
- Brand comments and the demo timeline are synthetic or simulated until real YouTube comments are collected.
- The 200 gold labels are Claude's pre-labels; the human check has not been done yet.
- Transformer results are pending (GPU needed).
- There is only a sarcasm *flag*, not a sarcasm classifier.

## Next steps
1. Add `YOUTUBE_API_KEY` to `.env` and run `python -m brandpulse.data.youtube`, then score the real comments.
2. Run the Kaggle notebook to train the three encoders and the ablation, then run `brandpulse.domain --transformer`, `brandpulse.aspects` and `brandpulse.speed`.
3. Hand-check the 200 gold comments and report agreement.
4. Error analysis (`python -m brandpulse.errors --tag <model>`), then `reports/summary.md`.
