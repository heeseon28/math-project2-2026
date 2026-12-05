"""Compare feature sets on training.csv only (testing.csv is never read here).

Main validation : stratified 5-fold, shuffle seed 42, same folds for every set.
Auxiliary       : time-ordered splits (first 180->next 60, 240->60, 300->rest).
Fixed baseline  : k = 1, alpha = 1e-5 (tuning comes later).

Run from the repository root:
    python3 2/experiments/compare_features.py            # all sets F1~F5
    python3 2/experiments/compare_features.py --sets F3  # one set
"""
import os
import sys
import csv
import random
import argparse
import statistics

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.dirname(HERE)
sys.path.insert(0, PROJECT)

import bayes  # noqa: E402

SEED = 42
N_FOLDS = 5
TEMPORAL_SPLITS = [(180, 60), (240, 60), (300, None)]


def stratified_folds(labels, n_folds=N_FOLDS, seed=SEED):
    """Shuffle each class with a fixed seed and deal indices round-robin into folds."""
    rng = random.Random(seed)
    folds = [[] for _ in range(n_folds)]
    for c in sorted(set(labels)):
        idx = [i for i, y in enumerate(labels) if y == c]
        rng.shuffle(idx)
        for pos, i in enumerate(idx):
            folds[pos % n_folds].append(i)
    return [sorted(f) for f in folds]


def fit_and_score(instances, labels, train_idx, valid_idx, features, k, alpha):
    params = bayes.training([instances[i] for i in train_idx],
                            [labels[i] for i in train_idx],
                            features=features, k=k, alpha=alpha)
    preds = [bayes.predict(instances[i], params) for i in valid_idx]
    answers = [labels[i] for i in valid_idx]
    return preds, answers


def fmt(v):
    return "" if v is None else "{:.4f}".format(v)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--training", default=os.path.join(PROJECT, "training.csv"))
    parser.add_argument("--sets", nargs="+", default=sorted(bayes.FEATURE_SETS))
    parser.add_argument("-k", type=float, default=1.0)
    parser.add_argument("--alpha", type=float, default=1e-5)
    parser.add_argument("--out", default=os.path.join(PROJECT, "results"))
    args = parser.parse_args()

    instances, labels = bayes.load_raw_data(args.training)
    folds = stratified_folds(labels)
    os.makedirs(args.out, exist_ok=True)

    fold_rows, summary_rows, temporal_rows = [], [], []
    for set_id in args.sets:
        features = bayes.FEATURE_SETS[set_id]

        # --- stratified 5-fold ---
        pooled_p, pooled_a, fold_f1 = [], [], []
        for f, valid_idx in enumerate(folds):
            valid = set(valid_idx)
            train_idx = [i for i in range(len(labels)) if i not in valid]
            preds, answers = fit_and_score(instances, labels, train_idx, valid_idx,
                                           features, args.k, args.alpha)
            m = bayes.evaluate(preds, answers)
            fold_f1.append(m["f1"])
            pooled_p += preds
            pooled_a += answers
            fold_rows.append([set_id, f, len(train_idx), len(valid_idx), sum(answers),
                              m["tp"], m["fp"], m["tn"], m["fn"],
                              fmt(m["precision"]), fmt(m["recall"]), fmt(m["f1"])])

        valid_f1 = [x for x in fold_f1 if x is not None]
        pooled = bayes.evaluate(pooled_p, pooled_a)
        summary_rows.append([set_id, " + ".join(features), args.k, args.alpha,
                             fmt(statistics.mean(valid_f1)),
                             fmt(statistics.stdev(valid_f1)) if len(valid_f1) > 1 else "",
                             pooled["tp"], pooled["fp"], pooled["tn"], pooled["fn"],
                             fmt(pooled["precision"]), fmt(pooled["recall"]), fmt(pooled["f1"])])

        # --- time-ordered auxiliary validation ---
        for n_train, n_valid in TEMPORAL_SPLITS:
            train_idx = list(range(n_train))
            end = len(labels) if n_valid is None else n_train + n_valid
            valid_idx = list(range(n_train, end))
            try:
                preds, answers = fit_and_score(instances, labels, train_idx, valid_idx,
                                               features, args.k, args.alpha)
            except ValueError as e:
                temporal_rows.append([set_id, n_train, len(valid_idx), "", "", "", "", "",
                                      "", "", "", "", "error: {}".format(e)])
                continue
            m = bayes.evaluate(preds, answers)
            temporal_rows.append([set_id, n_train, len(valid_idx),
                                  sum(labels[i] for i in train_idx), sum(answers),
                                  m["tp"], m["fp"], m["tn"], m["fn"],
                                  fmt(m["precision"]), fmt(m["recall"]), fmt(m["f1"]), ""])

    tag = "_".join(args.sets) if len(args.sets) < len(bayes.FEATURE_SETS) else "all"
    outputs = {
        "baseline_folds_{}.csv".format(tag): (
            ["set", "fold", "n_train", "n_valid", "valid_outliers",
             "tp", "fp", "tn", "fn", "precision", "recall", "f1"], fold_rows),
        "baseline_summary_{}.csv".format(tag): (
            ["set", "features", "k", "alpha", "f1_mean", "f1_std",
             "pooled_tp", "pooled_fp", "pooled_tn", "pooled_fn",
             "pooled_precision", "pooled_recall", "pooled_f1"], summary_rows),
        "baseline_temporal_{}.csv".format(tag): (
            ["set", "n_train", "n_valid", "train_outliers", "valid_outliers",
             "tp", "fp", "tn", "fn", "precision", "recall", "f1", "note"], temporal_rows),
    }
    for name, (header, rows) in outputs.items():
        with open(os.path.join(args.out, name), "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(header)
            w.writerows(rows)

    print("Stratified 5-fold (seed {}), k={}, alpha={} -- validation scores, not test".format(
        SEED, args.k, args.alpha))
    print("{:<4} {:<52} {:>14} {:>5} {:>4} {:>4}".format("set", "features", "F1 mean±std", "TP", "FP", "FN"))
    for r in summary_rows:
        print("{:<4} {:<52} {:>14} {:>5} {:>4} {:>4}".format(
            r[0], r[1], "{}±{}".format(r[4][:5], r[5][:5]), r[6], r[7], r[9]))
    print("CSV written to {}".format(args.out))


if __name__ == "__main__":
    main()
