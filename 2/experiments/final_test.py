"""One-time final evaluation on testing.csv.

The models are read from 2/results/precision/selection.json (chosen on
training.csv only); nothing here is tuned on the test data.

  manual    : selections.selected_manual  (F5, k=2, alpha=1e-9)
  automatic : selections.selected_auto    (A070, k=2, alpha=0.1)
  baseline  : always predict normal (0)

Each model is retrained on the full training.csv and evaluated once.
Run from the repository root:  python3 2/experiments/final_test.py
"""
import csv
import json
import hashlib
from pathlib import Path
import sys

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
import bayes  # noqa: E402

SELECTION = PROJECT / "results" / "precision" / "selection.json"
OUT = PROJECT / "results" / "final"
MODELS = (("manual", "selected_manual"), ("automatic", "selected_auto"))


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def fmt(v):
    return "" if v is None else "{:.4f}".format(v)


def pct(v):
    return "N/A" if v is None else "{:.1f}%".format(v * 100)


def main():
    train_file = PROJECT / "training.csv"
    test_file = PROJECT / "testing.csv"
    selection = json.loads(SELECTION.read_text())
    if selection["validation"]["sha256"] != sha256(train_file):
        raise SystemExit("training.csv differs from the file used for selection")

    train_x, train_y = bayes.load_raw_data(train_file)
    test_x, test_y = bayes.load_raw_data(test_file)
    dates = [inst[0] for inst in test_x]

    results, columns = [], {}
    for name, key in MODELS:
        cfg = selection["selections"][key]
        params = bayes.training(train_x, train_y, features=cfg["features"],
                                k=cfg["k"], alpha=cfg["alpha"])
        scores = [bayes.decision_score(x, params) for x in test_x]
        preds = [bayes.predict(x, params) for x in test_x]
        columns[name] = (preds, scores)
        results.append((name, cfg["candidate"], cfg["features"], cfg["k"], cfg["alpha"],
                        bayes.evaluate(preds, test_y)))

    always_normal = [0] * len(test_y)
    columns["always_normal"] = (always_normal, None)
    results.append(("always_normal", "-", [], None, None, bayes.evaluate(always_normal, test_y)))

    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "final_test.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["model", "candidate", "features", "k", "alpha", "tp", "fp", "tn", "fn",
                    "accuracy", "precision", "recall", "f1"])
        for name, cand, feats, k, alpha, m in results:
            w.writerow([name, cand, " + ".join(feats), "" if k is None else k,
                        "" if alpha is None else alpha, m["tp"], m["fp"], m["tn"], m["fn"],
                        fmt(m["accuracy"]), fmt(m["precision"]), fmt(m["recall"]), fmt(m["f1"])])

    with open(OUT / "final_predictions.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["date", "label",
                    "manual_pred", "manual_score", "automatic_pred", "automatic_score"])
        for i, d in enumerate(dates):
            w.writerow([d, test_y[i],
                        columns["manual"][0][i], "{:.6f}".format(columns["manual"][1][i]),
                        columns["automatic"][0][i], "{:.6f}".format(columns["automatic"][1][i])])

    (OUT / "final_run.json").write_text(json.dumps({
        "selection_file": str(SELECTION.relative_to(PROJECT.parent)),
        "training_sha256": sha256(train_file),
        "testing_sha256": sha256(test_file),
        "test_rows": len(test_y),
        "test_outliers": sum(test_y),
        "note": "Single evaluation of models fixed before looking at testing.csv.",
    }, indent=2) + "\n")

    print("Final test on testing.csv ({} rows, {} outliers)".format(len(test_y), sum(test_y)))
    print("{:<14} {:<6} {:>4} {:>4} {:>4} {:>4} {:>9} {:>9} {:>7} {:>7}".format(
        "model", "cand", "TP", "FP", "TN", "FN", "accuracy", "precision", "recall", "F1"))
    for name, cand, _, _, _, m in results:
        print("{:<14} {:<6} {:>4} {:>4} {:>4} {:>4} {:>9} {:>9} {:>7} {:>7}".format(
            name, cand, m["tp"], m["fp"], m["tn"], m["fn"], pct(m["accuracy"]),
            pct(m["precision"]), pct(m["recall"]), pct(m["f1"])))
    print("Written to {}".format(OUT))


if __name__ == "__main__":
    main()
