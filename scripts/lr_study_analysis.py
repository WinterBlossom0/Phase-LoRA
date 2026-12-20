"""Analysis of the learning-rate study, as fixed in docs/lr_study_plan.md.

  python scripts/lr_study_analysis.py                    # every run must be trained and scored
  python scripts/lr_study_analysis.py --allow-partial    # descriptive tables of what exists (smoke test)
  python scripts/lr_study_analysis.py --seeds 6 7 8      # complete seeds only (the plan's rule if time runs out)

Writes runs/lr_study/analysis.json and runs/lr_study/fig_lr_curves.pdf.
"""

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_lr_study as study                              # noqa: E402  (sets the runs directory)
from phase_lora import RUNS_DIR                           # noqa: E402
from phase_lora.run_config import parse, run_tag          # noqa: E402

NAMES = {"additive": "LoRA", "polar": "Phase LoRA", "dora": "DoRA", "stiefel": "PoLAR",
         "riemannian": "Riemannian LoRA", "loraplus": "LoRA+", "dual": "Phase LoRA Dual",
         "delora": "DeLoRA"}
# added after the planned LoRA-vs-Phase LoRA results: secondary comparisons only
ADDED = ("dora", "stiefel", "riemannian", "loraplus", "dual", "delora")
DRAWS = 10_000
GOOD_ZONE_POINTS = 2.0


def load(every, allow_partial, seeds=study.SEEDS):
    """One record per run of the design. A run missing its training result or a test score is skipped only with
    allow_partial; otherwise the analysis stops."""
    records, missing = [], []
    for argv in study.design(every, seeds):
        settings = vars(parse(argv))
        tag = run_tag(settings)
        paths = {"result": RUNS_DIR / f"{tag}.json", "best": RUNS_DIR / "test" / f"{tag}.json",
                 "final": RUNS_DIR / "test_final" / f"{tag}.json"}
        absent = [name for name, path in paths.items() if not path.exists()]
        if absent:
            missing.append(f"{tag} ({', '.join(absent)})")
            continue
        result = json.loads(paths["result"].read_text())
        records.append({
            "method": study.method_of(settings), "dataset": settings["dataset"], "lr": study.swept_lr(settings),
            "seed": settings["seed"],
            "best_eval": result["best_eval"], "diverged": result["diverged_at"] is not None,
            "final_dev": math.inf if result["diverged_at"] else result["hist"][-1][1],
            "untrained_dev": result["hist"][0][1], "never_improved": result["weights"] is None,
            # still improving: the last dev check gave the saved best weights (an improvement counts above 1e-4, as
            # in training) and lies below the untrained loss; the README's * marks cells with at least 3 such runs
            "still_improving": (result["diverged_at"] is None and len(result["hist"]) > 1
                                and result["hist"][-1][1] == result["best_eval"]
                                and result["hist"][-1][1] < result["hist"][0][1]),
            "test_best": json.loads(paths["best"].read_text())["score"],
            "test_final": json.loads(paths["final"].read_text())["score"]})
    if missing and not allow_partial:
        sys.exit(f"{len(missing)} runs are not trained and scored, e.g. {missing[0]}")
    return records, missing


def cells(records, field):
    """{(method, dataset, lr): [score of seed 1, ..., seed 5]}, seeds in order."""
    out = {}
    for record in sorted(records, key=lambda r: r["seed"]):
        out.setdefault((record["method"], record["dataset"], record["lr"]), []).append(record[field])
    return out


def gaps(means_by_rate):
    """{lr: distance below the best rate} in score points."""
    best = max(means_by_rate.values())
    return {lr: best - value for lr, value in means_by_rate.items()}


def regret(means_by_rate, side="all"):
    """Mean distance below the best rate, over all rates. side "below" or "above" keeps only the rates below or
    above the best rate (still divided by the number of all rates), so below + above = all."""
    distance = gaps(means_by_rate)
    best = min(lr for lr, gap in distance.items() if gap == 0)
    keep = {"all": lambda lr: True, "below": lambda lr: lr < best, "above": lambda lr: lr > best}[side]
    return float(sum(gap for lr, gap in distance.items() if keep(lr)) / len(distance))


def means(table):
    """{(method, dataset): {lr: mean score over seeds}}."""
    grouped = {}
    for (method, dataset, lr), scores in table.items():
        grouped.setdefault((method, dataset), {})[lr] = float(np.mean(scores))
    return grouped


def regrets(table, side="all"):
    """{(method, dataset): R} from a {(method, dataset, lr): seed scores} table."""
    return {key: regret(by_rate, side) for key, by_rate in means(table).items()}


def statistic(table, side="all", datasets=None, baseline="additive"):
    """D: the baseline's regret (LoRA's unless named) minus Phase LoRA's, averaged over tasks (or over the given
    tasks). Positive: Phase LoRA is more robust."""
    by = regrets(table, side)
    datasets = datasets or sorted({dataset for _, dataset in by})
    return float(np.mean([by[(baseline, d)] - by[("polar", d)] for d in datasets]))


def contributions(table):
    """{lr: share of D from this rate}: mean over tasks of (LoRA's gap - Phase LoRA's gap) / number of rates.
    The shares add up to D."""
    by = {key: gaps(by_rate) for key, by_rate in means(table).items()}
    datasets = sorted({dataset for _, dataset in by})
    rates = sorted(by[("additive", datasets[0])])
    return {lr: float(np.mean([(by[("additive", d)][lr] - by[("polar", d)][lr]) / len(rates) for d in datasets]))
            for lr in rates}


def cross_fitted_statistic(table):
    """D with the best rate chosen on the other seeds: for each held-out seed, the best rate is the one with the
    highest mean over the remaining seeds, and the held-out seed's regret is measured against it. Removes the
    upward bias that taking the maximum of noisy means gives to the regret."""
    def method_regret(method, dataset):
        rows = {lr: np.asarray(s, dtype=float) for (k, d, lr), s in table.items() if k == method and d == dataset}
        seeds = len(next(iter(rows.values())))
        values = []
        for held in range(seeds):
            rest = {lr: np.mean(np.delete(s, held)) for lr, s in rows.items()}
            chosen = max(rest, key=rest.get)
            values.append(np.mean([rows[chosen][held] - s[held] for s in rows.values()]))
        return float(np.mean(values))
    datasets = sorted({d for _, d, _ in table})
    return float(np.mean([method_regret("additive", d) - method_regret("polar", d) for d in datasets]))


def permutation_p(table, draws, rng, statistic=statistic, baseline="additive"):
    """Two-sided p: swap the baseline's and Phase LoRA's runs of the same task, rate and seed with probability 1/2."""
    table = {key: scores for key, scores in table.items() if key[0] in (baseline, "polar")}
    observed = statistic(table)
    keys = sorted({(dataset, lr) for _, dataset, lr in table})
    lora = np.array([table[(baseline, d, lr)] for d, lr in keys])       # (settings, seeds)
    phase = np.array([table[("polar", d, lr)] for d, lr in keys])
    extreme = 0
    for _ in range(draws):
        swap = rng.random(lora.shape) < 0.5
        new_lora, new_phase = np.where(swap, phase, lora), np.where(swap, lora, phase)
        permuted = {}
        for index, (d, lr) in enumerate(keys):
            permuted[(baseline, d, lr)] = new_lora[index]
            permuted[("polar", d, lr)] = new_phase[index]
        # >= with a tolerance, so ties with the observed value count as extreme
        extreme += abs(statistic(permuted)) >= abs(observed) - 1e-12
    return (extreme + 1) / (draws + 1)


def bootstrap_ci(table, draws, rng, statistic=statistic):
    """Approximate 95% percentile interval of D, resampling the seeds within every cell (five seeds: it covers
    somewhat less than 95%; the permutation p decides)."""
    values = []
    for _ in range(draws):
        resampled = {key: rng.choice(scores, size=len(scores), replace=True) for key, scores in table.items()}
        values.append(statistic(resampled))
    low, high = np.percentile(values, [2.5, 97.5])
    return [float(low), float(high)]


def holm(p_values):
    """Holm-adjusted p-values, in the input order. An untestable comparison (p NaN) is left out of the
    correction and stays NaN."""
    testable = [i for i, p in enumerate(p_values) if not math.isnan(p)]
    order = sorted(testable, key=lambda i: p_values[i])
    adjusted, running = [math.nan] * len(p_values), 0.0
    for rank, index in enumerate(order):
        running = max(running, min(1.0, (len(testable) - rank) * p_values[index]))
        adjusted[index] = running
    return adjusted


def welch(a, b):
    """Welch's t-test of b against a. With both samples constant the test is undefined: p is NaN (reported as
    untestable) unless the samples are equal (p = 1)."""
    if np.std(a) == 0 and np.std(b) == 0:
        return float(np.mean(b) - np.mean(a)), 1.0 if np.mean(a) == np.mean(b) else math.nan
    return float(np.mean(b) - np.mean(a)), float(stats.ttest_ind(b, a, equal_var=False).pvalue)


def welch_interval(a, b):
    """95% Welch interval of mean(b) - mean(a) (Welch-Satterthwaite degrees of freedom)."""
    va, vb = np.var(a, ddof=1) / len(a), np.var(b, ddof=1) / len(b)
    df = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1))
    half = float(stats.t.ppf(0.975, df) * math.sqrt(va + vb))
    difference = float(np.mean(b) - np.mean(a))
    return [difference - half, difference + half]


def per_rate_tests(table, baseline):
    """Welch's test of Phase LoRA against the baseline at each task and rate (final-weight scores), Holm over the
    12. difference: Phase LoRA minus the baseline."""
    rows, p_values = [], []
    for dataset in study.DATASETS:
        for lr in study.LEARNING_RATES:
            difference, p_value = welch(table[(baseline, dataset, lr)], table[("polar", dataset, lr)])
            rows.append({"dataset": dataset, "lr": lr, "difference": difference, "p": p_value})
            p_values.append(p_value)
    if any(math.isnan(p) for p in p_values):
        raise ValueError(f"an untestable cell against {baseline}: the family would be smaller than the 12 reported")
    for row, adjusted in zip(rows, holm(p_values)):
        row["p_holm"] = adjusted
    return rows


def select_per_seed(records):
    """For each method, task and seed: the run with the lowest best dev loss among the rates (diverged: infinite)."""
    picks = {}
    for record in records:
        key = (record["method"], record["dataset"], record["seed"])
        loss = math.inf if record["diverged"] else record["best_eval"]
        if key not in picks or loss < picks[key][0]:
            picks[key] = (loss, record)
    return {key: record for key, (_, record) in picks.items()}


def good_zone(table, method, dataset):
    means = {lr: float(np.mean(s)) for (k, d, lr), s in table.items() if k == method and d == dataset}
    best = max(means.values())
    return sum(value >= best - GOOD_ZONE_POINTS for value in means.values())


def describe(records):
    """Per cell: mean and sd of both test scores and both dev losses, and failure counts."""
    out = []
    for (method, dataset, lr), rows in sorted(group(records).items()):
        def summary(field):
            values = [row[field] for row in rows]
            finite = len(values) > 1 and all(math.isfinite(value) for value in values)
            return {"mean": float(np.mean(values)), "sd": float(np.std(values, ddof=1)) if finite else None}
        out.append({"method": NAMES[method], "dataset": dataset, "lr": lr, "seeds": len(rows),
                     "test_final": summary("test_final"), "test_best": summary("test_best"),
                     "best_dev": summary("best_eval"), "final_dev": summary("final_dev"),
                     "diverged": sum(row["diverged"] for row in rows),
                     "broke_down": sum(row["final_dev"] > row["untrained_dev"] for row in rows),
                     "never_improved": sum(row["never_improved"] for row in rows),
                     "still_improving": sum(row["still_improving"] for row in rows)})
    return out


def group(records):
    out = {}
    for record in records:
        out.setdefault((record["method"], record["dataset"], record["lr"]), []).append(record)
    return out


def figure(records, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    matplotlib.rcParams.update({"pdf.fonttype": 42, "font.family": "serif", "font.size": 9})
    fig, axes = plt.subplots(1, len(study.DATASETS), figsize=(6.75, 2.4))
    titles = {"svamp": "SVAMP", "arc": "ARC-Challenge"}
    for axis, dataset in zip(axes, study.DATASETS):
        for method, style in (("additive", "o--"), ("polar", "s-"), ("dora", "^:"), ("stiefel", "v-."),
                             ("riemannian", "D-"), ("loraplus", "x--"), ("dual", "*-"),
                             ("delora", "P:")):
            rows = {lr: [r["test_final"] for r in records if r["method"] == method and r["dataset"] == dataset
                         and r["lr"] == lr] for lr in study.LEARNING_RATES}
            rates = [lr for lr in study.LEARNING_RATES if rows[lr]]
            means = [np.mean(rows[lr]) for lr in rates]
            sds = [np.std(rows[lr], ddof=1) if len(rows[lr]) > 1 else 0.0 for lr in rates]
            axis.errorbar(rates, means, yerr=sds, fmt=style, capsize=2, markersize=3, label=NAMES[method])
        axis.set_xscale("log")
        axis.set_xlabel("learning rate")
        axis.set_title(titles[dataset])
    axes[0].set_ylabel("test accuracy (%)")
    axes[0].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path)


def main():
    study.check_runs_dir()
    p = argparse.ArgumentParser()
    p.add_argument("--allow-partial", action="store_true", help="describe what exists; no tests")
    p.add_argument("--seeds", nargs="+", type=int, default=study.SEEDS,
                   help="analyse these seeds only (the plan's rule when the time limit stops the study)")
    a = p.parse_args()
    seeds = sorted(a.seeds)
    if not set(seeds) <= set(study.SEEDS):
        p.error(f"seeds must come from {study.SEEDS}")
    every = study.run_sweep.eval_every(study.MODEL)
    records, missing = load(every, a.allow_partial, seeds)
    if not records:
        sys.exit("no trained and scored runs yet")
    out = {"plan": "docs/lr_study_plan.md", "seeds": seeds, "runs": len(records), "missing": len(missing),
           "cells": describe(records)}
    figure(records, RUNS_DIR / "fig_lr_curves.pdf")
    if not missing:
        rng = np.random.default_rng(0)
        everything = cells(records, "test_final")
        # the planned tests see only LoRA and Phase LoRA, so their numbers (and random draws) stay as planned
        planned = [r for r in records if r["method"] in ("additive", "polar")]
        final, best = cells(planned, "test_final"), cells(planned, "test_best")
        def tested(function):
            """The statistic with its permutation p and bootstrap interval, each from generator seed 0."""
            return {"value": function(final),
                    "p_permutation": permutation_p(final, DRAWS, np.random.default_rng(0), function),
                    "ci_bootstrap": bootstrap_ci(final, DRAWS, np.random.default_rng(0), function)}
        out["H1"] = {"D": statistic(final), "p_permutation": permutation_p(final, DRAWS, rng),
                     "ci_bootstrap": bootstrap_ci(final, DRAWS, np.random.default_rng(0)),
                     "regret": {f"{NAMES[k]}|{d}": v for (k, d), v in regrets(final).items()}}
        out["H1_reading"] = {
            "D_below": tested(lambda t: statistic(t, "below")),
            "D_above": tested(lambda t: statistic(t, "above")),
            "D_per_task": {d: tested(lambda t, d=d: statistic(t, datasets=[d])) for d in study.DATASETS},
            "regret_below": {f"{NAMES[k]}|{d}": v for (k, d), v in regrets(final, "below").items()},
            "regret_above": {f"{NAMES[k]}|{d}": v for (k, d), v in regrets(final, "above").items()},
            "contribution_per_rate": contributions(final)}
        picks = select_per_seed(planned)
        h2, p_values = {}, []
        for dataset in study.DATASETS:
            lora = [picks[("additive", dataset, s)]["test_best"] for s in seeds]
            phase = [picks[("polar", dataset, s)]["test_best"] for s in seeds]
            difference, p_value = welch(lora, phase)
            p_values.append(p_value)
            h2[dataset] = {"LoRA": lora, "Phase LoRA": phase, "difference": difference,
                           "ci95": welch_interval(lora, phase), "p": p_value,
                           "LoRA_lr": [picks[("additive", dataset, s)]["lr"] for s in seeds],
                           "Phase LoRA_lr": [picks[("polar", dataset, s)]["lr"] for s in seeds]}
        for dataset, adjusted in zip(study.DATASETS, holm(p_values)):
            h2[dataset]["p_holm"] = adjusted
        out["H2"] = h2
        per_rate = per_rate_tests(final, "additive")
        out["secondary"] = {
            "D_best_dev_scores": statistic(best),
            "D_cross_fitted": cross_fitted_statistic(final),
            "regret_best_dev_scores": {f"{NAMES[k]}|{d}": v for (k, d), v in regrets(best).items()},
            "good_zone_final": {f"{NAMES[k]}|{d}": good_zone(everything, k, d)
                                for k in study.METHODS for d in study.DATASETS},
            "per_rate_final": per_rate}
        # DoRA, PoLAR, Riemannian LoRA, LoRA+, Phase LoRA Dual and DeLoRA, added after the results above: the same
        # statistic D with each as the baseline, Holm over the added methods; and, chosen after the results, the
        # per-rate test above with each as the baseline, Holm over each method's 12 rates and tasks
        added = {}
        for method in [k for k in ADDED if k in study.METHODS]:
            function = lambda t, method=method: statistic(t, baseline=method)  # noqa: E731
            added[NAMES[method]] = {
                "D": function(everything),
                "regret": {f"{NAMES[method]}|{d}": regrets(everything)[(method, d)] for d in study.DATASETS},
                "p_permutation": permutation_p(everything, DRAWS, np.random.default_rng(0), function, baseline=method),
                "ci_bootstrap": bootstrap_ci({k: v for k, v in everything.items() if k[0] in (method, "polar")}, DRAWS,
                                             np.random.default_rng(0), function),
                "per_rate_final": per_rate_tests(everything, method)}
        for row, adjusted in zip(added.values(), holm([row["p_permutation"] for row in added.values()])):
            row["p_holm"] = adjusted
        if added:
            out["added_methods"] = added
    path = RUNS_DIR / "analysis.json"
    path.write_text(json.dumps(out, indent=1))
    print(json.dumps({key: value for key, value in out.items() if key != "cells"}, indent=1))
    print(f"-> {path}")


if __name__ == "__main__":
    main()
