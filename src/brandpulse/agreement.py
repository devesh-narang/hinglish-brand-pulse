"""How often do Claude's pre-labels agree with the human gold labels?

    python -m brandpulse.agreement

Reports, over the comments you have labelled so far:
* overall sentiment: raw agreement and Cohen's kappa (agreement corrected for
  chance; 0 = chance level, 1 = perfect, > 0.6 is usually called substantial)
* aspects: micro-F1 treating the human labels as truth
* aspect sentiment: agreement on aspects both of you tagged
Writes reports/results/agreement.json.
"""

from __future__ import annotations

import json

import numpy as np
from sklearn.metrics import cohen_kappa_score, f1_score

from brandpulse.config import ASPECTS, LABELED, REPORTS
from brandpulse.data.labels import load_labeled
from brandpulse.metrics import save_json


def agreement(pre: list[dict], human: list[dict]) -> dict:
    by_id = {r["id"]: r for r in pre}
    pairs = [(by_id[h["id"]], h) for h in human if h["id"] in by_id]
    if not pairs:
        return {"n": 0}
    ps = [p["sentiment"] for p, _ in pairs]
    hs = [h["sentiment"] for _, h in pairs]
    yp = np.array([[int(a in p["aspects"]) for a in ASPECTS] for p, _ in pairs])
    yh = np.array([[int(a in h["aspects"]) for a in ASPECTS] for _, h in pairs])
    both = [(p["aspects"][a], h["aspects"][a]) for p, h in pairs for a in h["aspects"] if a in p["aspects"]]
    return {
        "n": len(pairs),
        "n_blind": sum(not h.get("saw_prelabel", False) for _, h in pairs),
        "n_unsure": sum(bool(h.get("unsure")) for _, h in pairs),
        "sentiment_agreement": float(np.mean(np.array(ps) == np.array(hs))),
        "sentiment_kappa": float(cohen_kappa_score(hs, ps)) if len(set(hs + ps)) > 1 else 1.0,
        "aspect_micro_f1": float(f1_score(yh, yp, average="micro", zero_division=0)),
        "aspect_per_label_f1": dict(zip(ASPECTS, map(float, f1_score(yh, yp, average=None, zero_division=0)))),
        "aspect_sentiment_agreement": float(np.mean([a == b for a, b in both])) if both else None,
    }


def main():
    path = LABELED / "gold_human.jsonl"
    if not path.exists():
        raise SystemExit("No human labels yet. Run: streamlit run app/label_tool.py")
    human = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    pre = load_labeled().to_dict("records")
    res = agreement(pre, human)
    print(json.dumps(res, indent=1))
    save_json(res, REPORTS / "results" / "agreement.json")


if __name__ == "__main__":
    main()
