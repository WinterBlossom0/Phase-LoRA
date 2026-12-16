"""Forgetting measured on MMLU for the tuned comparison: 0-shot accuracy of the base model and of the tuning
study's final runs (best-dev weights).

  python scripts/mmlu_0shot.py base runs/gauntlet/study/<tag>.json ...   # score the base model and the given runs
  python scripts/mmlu_0shot.py --summary                                 # the study's forgetting test, on MMLU

Protocol (lm-evaluation-harness's MMLU format): each question is the prompt
"The following are multiple choice questions (with answers) about {subject}.\\n\\n{question}\\nA. ..\\nB. ..\\nC. ..\\nD. ..\\nAnswer:"
and the pick is the highest next-token logit among " A", " B", " C", " D" (lm-eval's acc for single-token choices).
Accuracy is the mean over all 14,042 test questions (lm-eval's size-weighted mmlu aggregate).
Each adapter is merged into the weights first (in fp32, stored as bf16, as a shipped model is), then the plain model
is scored. The batch size is 16 for every model, because the batch shape alone changes about 3% of the picks
(about 0.4 accuracy points).
Results go to runs/gauntlet/study/mmlu_0shot/<tag>.json; the base model's is base_qwen3-1.7b-base.json.
"""

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))  # run without installing
sys.path.insert(0, str(ROOT / "scripts"))

OUT_DIR = ROOT / "runs" / "gauntlet" / "study" / "mmlu_0shot"
REPO, REVISION, FILE = "cais/mmlu", "c30699e8356da336a370243923dbaf21066bb9fe", "all/test-00000-of-00001.parquet"
BATCH = 16


def questions():
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download
    rows = pq.read_table(hf_hub_download(REPO, FILE, repo_type="dataset", revision=REVISION)).to_pylist()
    assert len(rows) == 14042, len(rows)
    prompts = [f"The following are multiple choice questions (with answers) about {r['subject'].replace('_', ' ')}.\n\n"
               f"{r['question'].strip()}\nA. {r['choices'][0]}\nB. {r['choices'][1]}\nC. {r['choices'][2]}\n"
               f"D. {r['choices'][3]}\nAnswer:" for r in rows]
    return rows, prompts


def merged_weights(model, kind):
    """Name -> merged weight (computed in fp32) of every adapted module."""
    merged = {}
    for name, module in model.named_modules():
        if (kind, type(module).__name__) in (("polar", "PolarLoRALinear"), ("stiefel", "PolarStiefel")):
            merged[name] = module.base.weight.float() + module.delta_weight().float()
        elif kind == "delora" and "default" in getattr(module, "delora_A", {}):
            merged[name] = module.base_layer.weight.float() + module.get_delta_weight("default").float()
        elif kind in ("additive", "dora") and "default" in getattr(module, "lora_A", {}):
            w = module.base_layer.weight.float() + module.get_delta_weight("default").float()
            if kind == "dora":
                m = module.lora_magnitude_vector["default"].weight.float().view(-1)
                w = (m / w.norm(p=2, dim=1)).view(-1, 1) * w
            merged[name] = w
    return merged


def score(tok, model, rows, prompts):
    import score_test
    import torch
    letter_ids = [tok(f" {letter}", add_special_tokens=False)["input_ids"] for letter in "ABCD"]
    assert all(len(ids) == 1 for ids in letter_ids), letter_ids
    letter_ids = torch.tensor([ids[0] for ids in letter_ids]).cuda()
    preds = [None] * len(rows)
    with torch.no_grad():
        for indices, ids, mask in score_test.prompt_batches(tok, prompts, BATCH):
            positions = (mask.cumsum(-1) - 1).clamp_min(0)
            logits = model(input_ids=ids, attention_mask=mask, position_ids=positions, logits_to_keep=1).logits[:, -1]
            for row, index in enumerate(indices):
                preds[index] = int(logits[row, letter_ids].float().argmax())
    correct = [p == r["answer"] for p, r in zip(preds, rows)]
    subjects = {}
    for r, c in zip(rows, correct):
        s = subjects.setdefault(r["subject"], [0, 0])
        s[0] += c
        s[1] += 1
    return 100 * sum(correct) / len(correct), "".join("ABCD"[p] for p in preds), subjects


def run(targets):
    import score_test
    import torch
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows, prompts = questions()
    for target in targets:
        start = time.time()
        if target == "base":
            tag, args = "base_qwen3-1.7b-base", {"model": "qwen3-1.7b-base"}
            tok, model = score_test.load_base("qwen3-1.7b-base")
        else:
            result = json.loads(Path(target).read_text())
            tag, args = result["tag"], result["args"]
            _, adapted = score_test.load_run(result)
            with torch.no_grad():
                merged = {name.replace("base_model.model.", ""): w.to(torch.bfloat16)
                          for name, w in merged_weights(adapted, args["kind"]).items()}
            del adapted
            torch.cuda.empty_cache()
            tok, model = score_test.load_base(args["model"])
            modules = dict(model.named_modules())
            assert len(merged) == 56 and all(name in modules for name in merged), len(merged)
            with torch.no_grad():
                for name, weight in merged.items():
                    modules[name].weight.copy_(weight)
        loaded = time.time()
        acc, preds, subjects = score(tok, model, rows, prompts)
        seconds = time.time() - loaded
        (OUT_DIR / f"{tag}.json").write_text(json.dumps({
            "tag": tag, "args": args, "metric": "MMLU 0-shot accuracy (lm-eval format)", "accuracy": acc,
            "merged": target != "base", "batch": BATCH,
            "dataset": {"repository": REPO, "revision": REVISION, "file": FILE}, "preds": preds,
            "subjects": subjects, "load_seconds": loaded - start, "score_seconds": seconds}))
        print(f"{tag}: MMLU {acc:.2f}  load {loaded - start:.0f}s  score {seconds:.0f}s", flush=True)
        del model
        torch.cuda.empty_cache()


def summary():
    """The tuning study's forgetting test (gauntlet_analysis), with MMLU accuracy as the score: Phase LoRA against
    each other method pooled over the two tasks, Holm over the 6; Phase LoRA Dual on its own."""
    import gauntlet_analysis as ga
    import numpy as np
    g = ga.g
    g.check_runs_dir()
    every = g.run_sweep.eval_every(g.MODEL)
    final, _ = ga.load_final(every, g.fixed_tries(every), False)
    base = json.loads((OUT_DIR / "base_qwen3-1.7b-base.json").read_text())["accuracy"]
    scores = {key: [json.loads((OUT_DIR / f"{r['tag']}.json").read_text())["accuracy"] for r in rows]
              for key, rows in final.items()}
    print(f"base model: {base:.2f}")
    for dataset in g.DATASETS:
        print(f"\ntrained on {dataset}")
        for method in sorted(g.METHODS, key=lambda m: -np.mean(scores[dataset, m])):
            v = np.array(scores[dataset, method])
            print(f"  {method:16s} seeds {' '.join(f'{x:.2f}' for x in v)}  mean {v.mean():.2f} "
                  f"sd {v.std(ddof=1):.2f}  vs base {v.mean() - base:+.2f}")
    others = [m for m in g.METHODS if m not in ("Phase LoRA", ga.DUAL)]
    tests = {"phase_lora_vs_each": ga.versus_each(scores, "Phase LoRA", others),
             "phase_lora_dual_vs_each": ga.versus_each(scores, ga.DUAL, [m for m in g.METHODS if m != ga.DUAL]),
             "per_task_phase_lora_vs_each": ga.family(scores, [(d, o, "Phase LoRA") for d in g.DATASETS for o in others])}
    (OUT_DIR / "analysis.json").write_text(json.dumps({"base": base, "scores": {
        f"{d}|{m}": v for (d, m), v in scores.items()}, **tests}, indent=1))
    for name, rows in tests.items():
        print(f"\n{name} (positive: the first method keeps more MMLU accuracy)")
        for row in rows:
            label = row["against"] if "task" not in row else f"{row['task']} {row['against']}"
            effect = row["effect_sd"] if "effect_sd" in row else row["difference"]
            unit = "SD" if "effect_sd" in row else "points"
            print(f"  {label:22s} {effect:+.2f} {unit}  p {row['p']:.4f}  p_holm {row['p_holm']:.4f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("targets", nargs="*", help="'base' and/or run result files (runs/gauntlet/study/<tag>.json)")
    parser.add_argument("--summary", action="store_true", help="summarise the results in runs/gauntlet/study/mmlu_0shot")
    a = parser.parse_args()
    import run_gauntlet  # noqa: F401  (sets the runs directory before phase_lora is imported)
    if a.summary:
        summary()
    elif a.targets:
        run(a.targets)
    else:
        parser.error("give targets or --summary")


if __name__ == "__main__":
    main()
