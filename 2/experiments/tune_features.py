"""Precision-first tuning and exhaustive feature selection on training data only.

Run from repo root: python3 2/experiments/tune_features.py --min-recall 0.90
The recall constraint applies to pooled out-of-fold predictions, not every fold.
No held-out test evaluation is performed by this script.
"""
import argparse
import csv
import hashlib
import itertools
import json
import math
from pathlib import Path
import statistics
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import bayes
from compare_features import stratified_folds, SEED, N_FOLDS, TEMPORAL_SPLITS

PROJECT = Path(__file__).resolve().parents[1]
K_VALUES = (0.1, 0.25, 0.5, 1.0, 2.0, 4.0, 10.0)
ALPHAS = (1e-9, 1e-7, 1e-5, 1e-3, 1e-1)


def automatic_candidates():
    names = [name for name in bayes.COLUMNS if name != 'date']
    subsets = [list(x) for n in range(1, len(names) + 1)
               for x in itertools.combinations(names, n)]
    return {f'A{i:03d}': x for i, x in enumerate(subsets, 1)}


def positive_finite(value, name):
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f'{name} must be finite and positive')


def threshold_predictions(scores, k):
    positive_finite(k, 'k')
    if not all(math.isfinite(s) for s in scores):
        raise ValueError('Nonfinite decision score')
    cutoff = math.log(k)
    return [int(score > cutoff) for score in scores]


def select_best(rows, min_recall):
    if not math.isfinite(min_recall) or not 0 <= min_recall <= 1:
        raise ValueError('min_recall must be between 0 and 1')
    eligible = [r for r in rows if r['precision'] is not None
                and r['recall'] is not None and r['recall'] >= min_recall]
    if not eligible:
        return None
    return min(eligible, key=lambda r: (
        -r['precision'], -r['recall'], len(r['features']),
        abs(math.log(r['k'])), r['alpha'], r['candidate']))


def oof_scores(instances, labels, features, alpha, folds):
    positive_finite(alpha, 'alpha')
    n = len(labels)
    flat = [i for f in folds for i in f]
    if len(instances) != n or sorted(flat) != list(range(n)) or any(not f for f in folds):
        raise ValueError('Folds must partition all rows exactly once')
    scores = [None] * n
    for valid in folds:
        held_out = set(valid)
        train = [i for i in range(n) if i not in held_out]
        params = bayes.training([instances[i] for i in train], [labels[i] for i in train],
                                features=features, alpha=alpha)
        for i in valid:
            scores[i] = bayes.decision_score(instances[i], params)
    return scores


def summarize(candidate, features, scores, labels, folds, k, alpha):
    preds = threshold_predictions(scores, k)
    row = dict(candidate=candidate, features=list(features), k=k, alpha=alpha)
    row.update(bayes.evaluate(preds, labels))
    for metric in ('precision', 'recall', 'f1'):
        vals = [bayes.evaluate([preds[i] for i in f], [labels[i] for i in f])[metric]
                for f in folds]
        defined = [v for v in vals if v is not None]
        row[f'{metric}_folds_defined'] = len(defined)
        row[f'{metric}_mean'] = statistics.mean(defined) if defined else None
        row[f'{metric}_std'] = statistics.stdev(defined) if len(defined) > 1 else None
    return row


def search(instances, labels, candidates, folds):
    rows = []
    for name, features in candidates.items():
        for alpha in ALPHAS:
            scores = oof_scores(instances, labels, features, alpha, folds)
            for k in K_VALUES:
                rows.append(summarize(name, features, scores, labels, folds, k, alpha))
    return rows


def write_csv(path, rows):
    if not rows:
        return
    with open(path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(v) if isinstance(v, list) else v for k, v in row.items()})


def detailed_results(instances, labels, folds, choices):
    predictions, fold_results, temporal = [], [], []
    for name, choice in choices.items():
        if choice is None:
            continue
        features, alpha, k = choice['features'], choice['alpha'], choice['k']
        scores = oof_scores(instances, labels, features, alpha, folds)
        preds = threshold_predictions(scores, k)
        for fold, indices in enumerate(folds):
            for i in indices:
                predictions.append(dict(model=name, row=i, date=instances[i][0], fold=fold,
                                        answer=labels[i], prediction=preds[i], score=scores[i]))
            metrics = bayes.evaluate([preds[i] for i in indices], [labels[i] for i in indices])
            fold_results.append(dict(model=name, fold=fold, **metrics))
        for n_train, n_valid in TEMPORAL_SPLITS:
            if n_train >= len(labels):
                continue
            end = len(labels) if n_valid is None else min(len(labels), n_train + n_valid)
            train_labels, valid_labels = labels[:n_train], labels[n_train:end]
            row = dict(model=name, n_train=len(train_labels), n_valid=len(valid_labels),
                       train_outliers=sum(train_labels), valid_outliers=sum(valid_labels),
                       status='ok', reason='')
            if any(train_labels.count(c) < 2 for c in (0, 1)):
                row.update(status='unavailable', reason='Each training class needs at least 2 rows')
                row.update({metric: None for metric in bayes.evaluate([], [])})
            else:
                params = bayes.training(instances[:n_train], train_labels,
                                        features=features, alpha=alpha, k=k)
                estimates = [bayes.predict(item, params) for item in instances[n_train:end]]
                row.update(bayes.evaluate(estimates, valid_labels))
            temporal.append(row)
    return predictions, fold_results, temporal


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--training', type=Path, default=PROJECT / 'training.csv')
    parser.add_argument('--min-recall', type=float, default=.90)
    parser.add_argument('--out', type=Path, default=PROJECT / 'results' / 'precision')
    args = parser.parse_args()
    select_best([], args.min_recall)  # validate policy before running any experiment
    instances, labels = bayes.load_raw_data(args.training)
    dates = [row[0] for row in instances]
    if any(a >= b for a, b in zip(dates, dates[1:])):
        raise ValueError('Training rows must be in strictly increasing ISO date order')
    folds = stratified_folds(labels)
    manual = search(instances, labels, bayes.FEATURE_SETS, folds)
    automatic = search(instances, labels, automatic_candidates(), folds)
    best_manual = select_best(manual, args.min_recall)
    best_auto = select_best(automatic, args.min_recall)
    baseline = next(r for r in manual if r['candidate'] == 'F5'
                    and r['k'] == 1.0 and r['alpha'] == 1e-5)
    by_set = {}
    summaries = []
    for name in bayes.FEATURE_SETS:
        best = select_best([r for r in manual if r['candidate'] == name], args.min_recall)
        by_set[name] = best
        summaries.append(dict(group=name, feasible=best is not None,
                              **(best or {key: None for key in baseline})))
    summaries.append(dict(group='automatic', feasible=best_auto is not None,
                          **(best_auto or {key: None for key in baseline})))
    choices = dict(baseline_F5=baseline, selected_manual=best_manual, selected_auto=best_auto)
    predictions, fold_results, temporal = detailed_results(instances, labels, folds, choices)
    args.out.mkdir(parents=True, exist_ok=True)
    write_csv(args.out / 'manual_grid.csv', manual)
    write_csv(args.out / 'automatic_grid.csv', automatic)
    write_csv(args.out / 'best_by_set.csv', summaries)
    write_csv(args.out / 'selected_oof.csv', predictions)
    write_csv(args.out / 'selected_folds.csv', fold_results)
    write_csv(args.out / 'selected_temporal.csv', temporal)
    write_csv(args.out / 'fold_assignments.csv', [dict(row=i, date=instances[i][0],
              answer=labels[i], fold=f) for f, ids in enumerate(folds) for i in ids])
    selection = dict(
        policy=dict(objective='maximize pooled OOF precision', min_recall=args.min_recall,
                    constraint='pooled OOF recall, not a per-fold or test guarantee',
                    tie_break=['recall desc', 'n_features asc', 'abs(log(k)) asc',
                               'alpha asc', 'candidate asc']),
        validation=dict(seed=SEED, n_folds=N_FOLDS, source=args.training.name,
                        sha256=hashlib.sha256(args.training.read_bytes()).hexdigest(),
                        n_rows=len(labels), positive_count=sum(labels)),
        grids=dict(k=K_VALUES, alpha=ALPHAS, manual_configs=len(manual),
                   automatic_configs=len(automatic), automatic_subsets=127),
        selections=choices, best_by_set=by_set,
        limitation='Selection scores reuse CV for tuning; independent testing remains unevaluated.')
    (args.out / 'selection.json').write_text(json.dumps(selection, indent=2, ensure_ascii=False,
                                                       allow_nan=False) + '\n')
    print(f'Policy: pooled recall >= {args.min_recall:.0%}, maximize pooled precision')
    for name, choice in choices.items():
        if choice is None:
            print(f'{name}: no feasible candidate; recall constraint NOT relaxed')
        else:
            print(f"{name}: {choice['candidate']} {choice['features']}, k={choice['k']}, "
                  f"alpha={choice['alpha']}, precision={choice['precision']:.4f}, "
                  f"recall={choice['recall']:.4f}, TP={choice['tp']}, FP={choice['fp']}")
    print(f'Wrote {len(manual)} manual + {len(automatic)} automatic configurations to {args.out}')


if __name__ == '__main__':
    main()
