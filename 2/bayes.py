import os
import sys
import math
import calendar
import argparse
import logging
from datetime import date

# Column indices of an instance returned by load_raw_data() (label removed).
COLUMNS = {
    "date": 0,
    "avg (temperature)": 1,
    "max (temperature)": 2,
    "min (temperature)": 3,
    "avg (humidity)": 4,
    "max (humidity)": 5,
    "min (humidity)": 6,
    "power": 7,
}

# Derived features computed from the date only (never from label or test data).
DERIVED = ("season_sin", "season_cos")

# Feature combinations compared in the project (F1~F5 are set names, not F1 score).
FEATURE_SETS = {
    "F1": ["power"],
    "F2": ["max (temperature)"],
    "F3": ["power", "max (temperature)"],
    "F4": ["power", "max (temperature)", "avg (humidity)"],
    "F5": ["power", "max (temperature)", "season_sin", "season_cos"],
}

# Provisional defaults for the CLI until validation picks the final setting.
DEFAULT_FEATURE_SET = "F2"
DEFAULT_K = 1.0
DEFAULT_ALPHA = 1e-5
VARIANCE_FLOOR = 1e-12


# ---------------------------------------------------------------------------
# Feature extraction
# ---------------------------------------------------------------------------
def season_features(date_str):
    """Position of the date on a one-year circle: (sin, cos) of 2*pi*d/L."""
    d = date.fromisoformat(date_str.strip())
    day_index = d.timetuple().tm_yday - 1          # Jan 1 -> 0
    year_len = 366 if calendar.isleap(d.year) else 365
    angle = 2 * math.pi * day_index / year_len
    return math.sin(angle), math.cos(angle)


def extract_features(instance, features):
    """Return the selected feature values of one instance, in the given order."""
    values = []
    season = None
    for name in features:
        if name in DERIVED:
            if season is None:
                season = season_features(instance[COLUMNS["date"]])
            values.append(season[DERIVED.index(name)])
        elif name in COLUMNS and name != "date":
            values.append(float(instance[COLUMNS[name]]))
        else:
            raise ValueError("Unknown feature: {}".format(name))
    return values


def resolve_features(features):
    """Accept a set id (e.g. 'F3') or an explicit list of feature names."""
    if isinstance(features, str):
        if features not in FEATURE_SETS:
            raise ValueError("Unknown feature set: {}".format(features))
        return list(FEATURE_SETS[features])
    return list(features)


# ---------------------------------------------------------------------------
# Gaussian Naive Bayes (implemented from scratch)
# ---------------------------------------------------------------------------
def _mean(xs):
    return sum(xs) / len(xs)


def _sample_variance(xs):
    m = _mean(xs)
    return sum((x - m) ** 2 for x in xs) / (len(xs) - 1)


def training(instances, labels, features=DEFAULT_FEATURE_SET, k=DEFAULT_K, alpha=DEFAULT_ALPHA):
    """Estimate priors, per-class means and smoothed variances.

    prior      P(y=c)  = N_c / N
    mean       mu_cj   = average of feature j within class c
    variance   s2_cj   = sample variance (denominator N_c - 1)
    smoothing  v_cj    = max(s2_cj, alpha * max(s2_j, 1e-12)),
               s2_j    = sample variance of feature j over all given training rows
    """
    if len(instances) != len(labels):
        raise ValueError("instances and labels must have the same length")
    if k <= 0:
        raise ValueError("k must be positive")
    if alpha <= 0:
        raise ValueError("alpha must be positive")

    features = resolve_features(features)
    rows = [extract_features(inst, features) for inst in instances]
    n_features = len(features)

    if len(rows) < 2:
        raise ValueError("At least two training instances are required")
    overall_var = [_sample_variance([r[j] for r in rows]) for j in range(n_features)]
    floor = [alpha * max(v, VARIANCE_FLOOR) for v in overall_var]

    classes = {}
    for c in (0, 1):
        class_rows = [r for r, y in zip(rows, labels) if y == c]
        if len(class_rows) < 2:
            raise ValueError("Class {} has {} training instances; at least 2 are required"
                             .format(c, len(class_rows)))
        means = [_mean([r[j] for r in class_rows]) for j in range(n_features)]
        raw_vars = [_sample_variance([r[j] for r in class_rows]) for j in range(n_features)]
        variances = [max(raw_vars[j], floor[j]) for j in range(n_features)]
        classes[c] = {
            "count": len(class_rows),
            "prior": len(class_rows) / len(rows),
            "mean": means,
            "raw_variance": raw_vars,
            "variance": variances,
        }

    return {
        "features": features,
        "k": k,
        "alpha": alpha,
        "classes": classes,
    }


def class_log_score(x, stats):
    """log P(y=c) - 1/2 * sum_j [log(2*pi*v_cj) + (x_j - mu_cj)^2 / v_cj]."""
    score = math.log(stats["prior"])
    for xj, mu, var in zip(x, stats["mean"], stats["variance"]):
        score -= 0.5 * (math.log(2 * math.pi * var) + (xj - mu) ** 2 / var)
    return score


def decision_score(instance, parameters):
    """score(1) - score(0) for one instance."""
    x = extract_features(instance, parameters["features"])
    classes = parameters["classes"]
    return class_log_score(x, classes[1]) - class_log_score(x, classes[0])


def predict(instance, parameters):
    """Return 1 (outlier) if score(1) - score(0) > log k, otherwise 0."""
    if decision_score(instance, parameters) > math.log(parameters["k"]):
        return 1
    return 0


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------
def _safe_div(num, den):
    return num / den if den else None


def evaluate(predictions, answers):
    """Confusion counts and metrics for label=1. Undefined metrics are None."""
    if len(predictions) != len(answers):
        raise ValueError("The lengths of two arguments should be same")
    tp = sum(1 for p, a in zip(predictions, answers) if p == 1 and a == 1)
    fp = sum(1 for p, a in zip(predictions, answers) if p == 1 and a == 0)
    tn = sum(1 for p, a in zip(predictions, answers) if p == 0 and a == 0)
    fn = sum(1 for p, a in zip(predictions, answers) if p == 0 and a == 1)

    precision = _safe_div(tp, tp + fp)
    recall = _safe_div(tp, tp + fn)
    # 2TP / (2TP + FP + FN): equals the harmonic mean when both are defined,
    # 0 when outliers exist but none are found, N/A only with no positives at all.
    f1 = _safe_div(2 * tp, 2 * tp + fp + fn)
    return {
        "tp": tp, "fp": fp, "tn": tn, "fn": fn,
        "accuracy": _safe_div(tp + tn, len(answers)),
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def _fmt_pct(value):
    return "N/A" if value is None else "{:.2f}%".format(value * 100)


def report(predictions, answers):
    if len(predictions) != len(answers):
        logging.error("The lengths of two arguments should be same")
        sys.exit(1)

    m = evaluate(predictions, answers)
    logging.info("TP: {}, FP: {}, TN: {}, FN: {}".format(m["tp"], m["fp"], m["tn"], m["fn"]))
    logging.info("accuracy: {}".format(_fmt_pct(m["accuracy"])))
    logging.info("precision: {}".format(_fmt_pct(m["precision"])))
    logging.info("recall: {}".format(_fmt_pct(m["recall"])))
    logging.info("f1: {}".format(_fmt_pct(m["f1"])))
    return m


# ---------------------------------------------------------------------------
# I/O and CLI
# ---------------------------------------------------------------------------
def load_raw_data(fname):
    instances = []
    labels = []
    with open(fname, "r") as f:
        f.readline()
        for line in f:
            if not line.strip():
                continue
            tmp = line.strip().split(", ")
            tmp[1] = float(tmp[1])
            tmp[2] = float(tmp[2])
            tmp[3] = float(tmp[3])
            tmp[4] = float(tmp[4])
            tmp[5] = int(tmp[5])
            tmp[6] = int(tmp[6])
            tmp[7] = float(tmp[7])
            tmp[8] = int(tmp[8])
            instances.append(tmp[:-1])
            labels.append(tmp[-1])
    return instances, labels


def run(train_file, test_file, features=DEFAULT_FEATURE_SET, k=DEFAULT_K, alpha=DEFAULT_ALPHA):
    # training phase
    instances, labels = load_raw_data(train_file)
    logging.debug("instances: {}".format(instances))
    logging.debug("labels: {}".format(labels))
    parameters = training(instances, labels, features=features, k=k, alpha=alpha)
    logging.info("features: {}, k: {}, alpha: {}".format(parameters["features"], k, alpha))

    # testing phase
    instances, labels = load_raw_data(test_file)
    predictions = []
    for instance in instances:
        result = predict(instance, parameters)

        if result not in [0, 1]:
            logging.error("The result must be either 0 or 1")
            sys.exit(1)

        predictions.append(result)

    # report
    return report(predictions, labels)


def command_line_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("-t", "--training", required=True, metavar="<file path to the training dataset>", help="File path of the training dataset", default="training.csv")
    parser.add_argument("-u", "--testing", required=True, metavar="<file path to the testing dataset>", help="File path of the testing dataset", default="testing.csv")
    parser.add_argument("-l", "--log", help="Log level (DEBUG/INFO/WARNING/ERROR/CRITICAL)", type=str, default="INFO")
    parser.add_argument("-f", "--features", choices=sorted(FEATURE_SETS), default=DEFAULT_FEATURE_SET, help="Feature set id (default: %(default)s)")
    parser.add_argument("-k", type=float, default=DEFAULT_K, help="Decision threshold k > 0 (default: %(default)s)")
    parser.add_argument("-a", "--alpha", type=float, default=DEFAULT_ALPHA, help="Variance smoothing factor alpha > 0 (default: %(default)s)")

    args = parser.parse_args()
    return args


def main():
    args = command_line_args()
    logging.basicConfig(level=args.log)

    if not os.path.exists(args.training):
        logging.error("The training dataset does not exist: {}".format(args.training))
        sys.exit(1)

    if not os.path.exists(args.testing):
        logging.error("The testing dataset does not exist: {}".format(args.testing))
        sys.exit(1)

    run(args.training, args.testing, features=args.features, k=args.k, alpha=args.alpha)

if __name__ == "__main__":
    main()
