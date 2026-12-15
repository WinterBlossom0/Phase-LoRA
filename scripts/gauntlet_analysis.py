"""Analysis of the tuning study.

  python scripts/gauntlet_analysis.py                  # every try and final run must be finished and scored
  python scripts/gauntlet_analysis.py --allow-partial  # every try finished; describe the final runs that exist

Writes runs/gauntlet/study/analysis.json and runs/gauntlet/study/fig_tuning.pdf.
"""

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import statsmodels.api as sm
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_gauntlet as g                                  # noqa: E402  (sets the runs directory)
from phase_lora import RUNS_DIR                           # noqa: E402

LEVEL_SD = 0.5                # "level": the 95% interval of the effect lies within +-0.5 seed SD
PERMUTATIONS = 10_000
DUAL = "Phase LoRA Dual"      # added after SVAMP's results: secondary tests only, never in the primary family


def standardised(baseline, method):
    """Both arms of one setup on one scale, as in the main experiment: subtract the setup mean, divide by the
    pooled within-arm SD. Returns (z, flag) with flag 1 for the method."""
    pooled = math.sqrt((np.var(baseline, ddof=1) + np.var(method, ddof=1)) / 2)
    if pooled == 0:
        return None                               # no spread: the setup cannot be standardised
    centre = np.mean(list(baseline) + list(method))
    return [((s - centre) / pooled, 0) for s in baseline] + [((s - centre) / pooled, 1) for s in method]


def pooled_effect(scores, comparisons):
    """The main experiment's estimator: OLS z ~ C(setup) + method flag with HC3 errors and a t reference, over the
    given (task, baseline, method) setups. The effect is in seed SDs; positive: the method is ahead."""
    rows, dropped = [], []
    for task, baseline, method in comparisons:
        z = standardised(scores[(task, baseline)], scores[(task, method)])
        if z is None:
            dropped.append(f"{baseline}|{method}|{task}")
            continue
        rows += [(value, flag, f"{baseline}|{method}|{task}") for value, flag in z]
    if not rows:
        return {"effect_sd": math.nan, "effect_hedges": math.nan, "ci95": [math.nan, math.nan], "p": math.nan, "p_permutation": math.nan,
                "level": False, "setups": 0, "dropped": dropped}
    setups = sorted({setup for _, _, setup in rows})
    columns = [np.ones(len(rows)), np.array([flag for _, flag, _ in rows], dtype=float)]
    columns += [np.array([setup == level for _, _, setup in rows], dtype=float) for level in setups[1:]]
    fit = sm.OLS(np.array([value for value, _, _ in rows]), np.column_stack(columns)).fit(cov_type="HC3",
                                                                                          use_t=True)
    low, high = fit.conf_int(0.05)[1]
    effect = float(fit.params[1])
    kept = [c for c in comparisons if f"{c[1]}|{c[2]}|{c[0]}" not in dropped]
    seeds = len(scores[(kept[0][0], kept[0][1])])
    hedges = 1 - 3 / (4 * (2 * seeds - 2) - 1)   # small-sample correction of a standardised difference
    return {"effect_sd": effect, "effect_hedges": effect * hedges, "ci95": [float(low), float(high)],
            "p": float(fit.pvalues[1]), "p_permutation": permutation_p(scores, kept, effect),
            "level": bool(-LEVEL_SD < low and high < LEVEL_SD), "setups": len(setups), "dropped": dropped}


def balanced_effect(pairs):
    """The OLS flag coefficient when every setup has equal arms: the mean over setups of the standardised
    difference of the arm means."""
    total = 0.0
    for baseline, method in pairs:
        z = standardised(baseline, method)
        if z is None:
            return math.nan
        total += np.mean([v for v, f in z if f]) - np.mean([v for v, f in z if not f])
    return total / len(pairs)


def permutation_p(scores, comparisons, observed, draws=PERMUTATIONS, seed=0):
    """Robustness check of the pooled test when one method varies more between seeds than the other: shuffle the
    method labels within each setup, recompute the effect, two-sided Monte Carlo p. Needs equal arms per setup."""
    pairs = [(np.asarray(scores[(t, b)], float), np.asarray(scores[(t, m)], float)) for t, b, m in comparisons]
    if any(len(b) != len(m) for b, m in pairs):
        return math.nan
    rng, extreme = np.random.default_rng(seed), 0
    for _ in range(draws):
        shuffled = []
        for b, m in pairs:
            both = rng.permutation(np.concatenate([b, m]))
            shuffled.append((both[:len(b)], both[len(b):]))
        effect = balanced_effect(shuffled)      # NaN: a shuffle with no spread in either arm; counted as extreme
        extreme += math.isnan(effect) or abs(effect) >= abs(observed) - 1e-12
    return (extreme + 1) / (draws + 1)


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
    """Mean of b minus mean of a, Welch's p and 95% interval. Both samples constant: the test is undefined
    (p NaN) unless they are equal (p 1)."""
    difference = float(np.mean(b) - np.mean(a))
    if np.std(a) == 0 and np.std(b) == 0:
        return difference, (1.0 if difference == 0 else math.nan), [difference, difference]
    test = stats.ttest_ind(b, a, equal_var=False)
    interval = test.confidence_interval(0.95)
    return difference, float(test.pvalue), [float(interval.low), float(interval.high)]


def family(scores, comparisons):
    """Welch per (task, baseline, method), Holm over the whole family."""
    rows = []
    for dataset, baseline, method in comparisons:
        difference, p, interval = welch(scores[(dataset, baseline)], scores[(dataset, method)])
        rows.append({"task": dataset, "method": method, "against": baseline, "difference": difference,
                     "ci95": interval, "p": p})
    for row, adjusted in zip(rows, holm([row["p"] for row in rows])):
        row["p_holm"] = adjusted
    return rows


def load_final(every, records, allow_partial):
    """{(dataset, method): [record of each final seed]}; a missing run or score is skipped only with allow_partial."""
    out, missing = {}, []
    for argv in g.final_runs(every, records):
        settings = vars(g.parse(argv))
        tag = g.run_tag(settings)
        paths = {"result": RUNS_DIR / f"{tag}.json", "best": RUNS_DIR / "test" / f"{tag}.json",
                 "final": RUNS_DIR / "test_final" / f"{tag}.json"}
        if not all(path.exists() for path in paths.values()):
            missing.append(tag)
            continue
        method = g.method_of(settings)
        result = json.loads(paths["result"].read_text())
        out.setdefault((settings["dataset"], method), []).append({
            "tag": tag, "seed": settings["seed"], "best_eval": result["best_eval"], "diverged": result["diverged_at"] is not None,
            "test_best": json.loads(paths["best"].read_text())["score"],
            "test_final": json.loads(paths["final"].read_text())["score"]})
    if missing and not allow_partial:
        sys.exit(f"{len(missing)} final runs are not trained and scored, e.g. {missing[0]}")
    return out, missing


def tuning_summary(records):
    """Per method and task: the chosen setting and how its fixed number of tries went."""
    out = {}
    for (dataset, method), tries in records.items():
        best_so_far, running = [], math.inf
        for record in tries:
            running = min(running, record["value"])
            best_so_far.append(running)
        out[f"{dataset}|{method}"] = {
            "chosen": g.best_try(tries), "tries": len(tries),
            "pruned": sum(record["pruned"] for record in tries),
            "diverged": sum(record["diverged"] for record in tries),
            "best_so_far": best_so_far}
    return out


def figure(records, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    matplotlib.rcParams.update({"pdf.fonttype": 42, "font.family": "serif", "font.size": 9})
    datasets = sorted({dataset for dataset, _ in records})
    fig, axes = plt.subplots(1, len(datasets), figsize=(6.75, 2.6), squeeze=False)
    for axis, dataset in zip(axes[0], datasets):
        for (d, method), tries in records.items():
            if d == dataset:
                values = np.minimum.accumulate([record["value"] for record in tries])
                axis.plot(range(1, len(values) + 1), values, label=method,
                          linestyle="-" if method.startswith("Phase") else "--")
        axis.set_xlabel("try")
        axis.set_title(dataset)
    axes[0][0].set_ylabel("best dev loss so far")
    axes[0][-1].legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(path)


def forgetting_scores(final):
    """{(dataset, method): [minus the WikiText-103 forgetting of each final seed]}, so that higher is better as for
    test scores; None while any run lacks its measure. Every run must share one base-model measurement."""
    out, bases = {}, set()
    for key, rows in final.items():
        for row in rows:
            path = RUNS_DIR / "forgetting" / f"{row['tag']}.json"
            if not path.exists():
                return None
            measure = json.loads(path.read_text())
            bases.add(measure["base_nll"])
            out.setdefault(key, []).append(-measure["forgetting"])
    if len(bases) != 1:
        sys.exit(f"forgetting measured against {len(bases)} different base-model values")
    return out


def versus_each(scores, method, others):
    """method against each of others, pooled over the tasks, Holm over the comparisons."""
    rows = [{"against": other, **pooled_effect(scores, [(d, other, method) for d in g.DATASETS])} for other in others]
    for row, adjusted in zip(rows, holm([row["p"] for row in rows])):
        row["p_holm"] = adjusted
    return rows


def main():
    g.check_runs_dir()
    p = argparse.ArgumentParser()
    p.add_argument("--allow-partial", action="store_true", help="final runs may be missing; no tests then")
    a = p.parse_args()
    every = g.run_sweep.eval_every(g.MODEL)
    records = g.fixed_tries(every)
    final, missing = load_final(every, records, a.allow_partial)
    out = {"rounds": json.loads(g.STUDY_FILE.read_text())["rounds"], "tuning": tuning_summary(records), "missing_final": len(missing),
           "final": {f"{d}|{m}": {"test_best": [r["test_best"] for r in rows],
                                  "test_final": [r["test_final"] for r in rows],
                                  "mean_best": float(np.mean([r["test_best"] for r in rows])),
                                  "sd_best": float(np.std([r["test_best"] for r in rows], ddof=1)),
                                  "diverged": sum(r["diverged"] for r in rows)}
                     for (d, m), rows in final.items()}}
    figure(records, RUNS_DIR / "fig_tuning.pdf")
    if not missing:
        best = {key: [r["test_best"] for r in rows] for key, rows in final.items()}
        last = {key: [r["test_final"] for r in rows] for key, rows in final.items()}
        others = [other for other in g.METHODS if other not in ("Phase LoRA", DUAL)]
        method = [(d, other, "Phase LoRA") for d in g.DATASETS for other in others]
        dual_others = [other for other in g.METHODS if other != DUAL]
        out["primary"] = {"phase_lora_vs_each": versus_each(best, "Phase LoRA", others)}
        out["secondary"] = {
            "phase_lora_dual_vs_each": versus_each(best, DUAL, dual_others),
            "per_task_phase_lora_vs_each": family(best, method),
            "phase_lora_vs_each_final_weights": {
                other: pooled_effect(last, [(d, other, "Phase LoRA") for d in g.DATASETS]) for other in others},
            "optimism": {f"{d}|{m}": {"tuning_best_dev": g.best_try(records[(d, m)])["value"],
                                      "final_mean_best_dev": float(np.mean([r["best_eval"] for r in rows]))}
                         for (d, m), rows in final.items()}}
        # Fixed before any forgetting was measured: the same test as for accuracy, on minus the forgetting
        # (positive effect: Phase LoRA forgets less), Holm over the 6 comparisons; Phase LoRA Dual on its own, as
        # for accuracy.
        forget = forgetting_scores(final)
        if forget is None:
            out["forgetting"] = {"status": "not measured yet: run --phase forgetting"}
        else:
            out["forgetting"] = {
                "phase_lora_vs_each": versus_each(forget, "Phase LoRA", others),
                "phase_lora_dual_vs_each": versus_each(forget, DUAL, dual_others),
                "per_task_phase_lora_vs_each": family(forget, method),
                "mean_forgetting": {f"{d}|{m}": -float(np.mean(v)) for (d, m), v in forget.items()}}
    path = RUNS_DIR / "analysis.json"
    path.write_text(json.dumps(out, indent=1))
    print(json.dumps({"primary": out.get("primary", {}), "forgetting": out.get("forgetting", {})}, indent=1))
    print(f"-> {path}")


if __name__ == "__main__":
    main()
