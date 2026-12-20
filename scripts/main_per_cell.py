"""Phase LoRA against each other adapter of the main experiment in every model and task, on the test score and on
the WikiText-103 forgetting: Welch's t-test over the 5 seeds, Holm over each adapter's 12 cells (3 models x 4 tasks).
Chosen after all results, to mark the README's tables. Reads only.

  python scripts/main_per_cell.py        # writes runs/main_per_cell.json
"""

import json
import math
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import paper_analysis as pa                               # noqa: E402  (sets the import paths)
from scipy import stats                                   # noqa: E402
from statsmodels.stats.multitest import multipletests     # noqa: E402

OUT = pa.RUNS / "main_per_cell.json"


def values():
    """{(kind, dataset, model): {"test": [5 scores], "forgetting": [5 values]}} for every main arm."""
    selected = json.loads((pa.RUNS / "selected_hparams.json").read_text())
    every = {model: pa.run_sweep.eval_every(model) for model in pa.MODELS}
    out = {}
    for seed in pa.run_sweep.SEEDS:
        for model, dataset, kind in pa.run_sweep.arms():
            pick = selected[f"{model}|{dataset}|{kind}|{pa.MAIN_RANK}"]["selected"]
            argv = pa.run_sweep.argv_for(model, dataset, kind, pa.MAIN_RANK, pick["lr"], pick["lam"], seed,
                                         pa.run_sweep.EPOCHS, every[model][dataset])
            tag = pa.run_tag(vars(pa.parse(argv)))
            run = json.loads((pa.RUNS / f"{tag}.json").read_text())
            if not pa.train_version_ok(run["code_version"], kind):
                sys.exit(f"{tag}: trained by code {run['code_version']}, not valid for {kind}")
            mode = "norepeat" if dataset in pa.TRANSLATION else "greedy"
            score = pa.read_score(tag, run["code_version"], dataset, mode)["score"]
            forgetting = json.loads((pa.RUNS / "forgetting" / f"{tag}.json").read_text())["forgetting"]
            arm = out.setdefault((kind, dataset, model), {"test": [], "forgetting": []})
            arm["test"].append(score)
            arm["forgetting"].append(forgetting)
    return out


def tests(arms, field, higher_is_better):
    """Per other adapter: 12 cells, each with Phase LoRA's mean, the other's mean, Welch's p and the Holm p.
    phase_better: Phase LoRA's mean is the better one (higher score, lower forgetting)."""
    out = {}
    for other in pa.run_sweep.KINDS:
        if other == "polar":
            continue
        rows = []
        for model in pa.MODELS:
            for dataset in pa.DATASETS:
                phase, rival = arms[("polar", dataset, model)][field], arms[(other, dataset, model)][field]
                difference = statistics.mean(phase) - statistics.mean(rival)
                rows.append({"model": model, "dataset": dataset, "phase_lora": statistics.mean(phase),
                             "other": statistics.mean(rival),
                             "phase_better": difference > 0 if higher_is_better else difference < 0,
                             "p": float(stats.ttest_ind(phase, rival, equal_var=False).pvalue)})
        if any(math.isnan(row["p"]) for row in rows):
            raise ValueError(f"an untestable cell against {other}: the family would be smaller than the 12 reported")
        for row, adjusted in zip(rows, multipletests([row["p"] for row in rows], method="holm")[1]):
            row["p_holm"] = float(adjusted)
        out[pa.NAMES[other]] = rows
    return out


def main():
    arms = values()
    out = {"note": "post hoc: chosen after all results", "test": tests(arms, "test", True),
           "forgetting": tests(arms, "forgetting", False)}
    OUT.write_text(json.dumps(out, indent=1))
    for field in ("test", "forgetting"):
        for other, rows in out[field].items():
            marks = [f"{r['model']} {r['dataset']} {'better' if r['phase_better'] else 'worse'}"
                     for r in rows if r["p_holm"] < 0.05]
            print(f"{field:10s} vs {other:12s} {marks}")
    print(f"-> {OUT}")


if __name__ == "__main__":
    main()
