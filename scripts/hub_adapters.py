"""The trained adapters on the Hugging Face Hub: export, check, upload, and load.

  python scripts/hub_adapters.py export <stage dir>          # every reported adapter -> <stage>/phase-lora/
  python scripts/hub_adapters.py card <stage dir>            # only the model card, from the run records
  python scripts/hub_adapters.py check <stage dir> [--runs N] # staged files rebuild the trained models exactly
  python scripts/hub_adapters.py upload <stage dir> <user>     # one public repo: <user>/phase-lora

Load one adapter (LFM3 needs the transformers of requirements-lfm3.txt):

  from hub_adapters import load
  tok, model = load("WinterBlossom/phase-lora", "qwen3-1.7b-base", "svamp", "phase-lora", seed=1)
  tok, model = load("WinterBlossom/phase-lora", "qwen3-1.7b-base", "svamp", "lora", seed=6, study="lr-study", lr=1e-3)
  tok, model = load("WinterBlossom/phase-lora", "qwen3-1.7b-base", "svamp", "delora", seed=12, study="tuned")

Layout:
  <model>/<task>/<method>/seed-<n>/                      the main experiment (best-dev weights)
  lr-study/<model>/<task>/<method>/lr-<rate>/seed-<n>/   the learning-rate study (weights at the end of training)
  tuned/<model>/<task>/<method>/seed-<n>/                the tuned comparison's final runs (best-dev weights)
Each folder holds adapter.safetensors and config.json. The adapters are the trainable tensors only, under the names
that phase_lora.train_utils.attach gives them; config.json holds what attach needs.
"""

import argparse
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))  # run without installing
sys.path.insert(0, str(ROOT / "scripts"))

import torch
from safetensors.torch import load_file, save_file
from transformers import AutoModelForCausalLM, AutoTokenizer

from phase_lora import RUNS_DIR
from phase_lora.train_utils import attach

GITHUB = "https://github.com/WinterBlossom0/Phase-LoRA"
PAPER = "https://doi.org/10.5281/zenodo.24393045"
# Hub repository and pinned revision of each base model, as scripts/prepare_models.py downloads them
BASES = {"qwen3-0.6b-base": ("Qwen/Qwen3-0.6B-Base", "da87bfb608c14b7cf20ba1ce41287e8de496c0cd"),
         "qwen3-1.7b-base": ("Qwen/Qwen3-1.7B-Base", "ea980cb0a6c2ae4b936e82123acc929f1cec04c1"),
         "lfm3-1.7b-base": ("LiquidAI/LFM3-1.7B-Base", "7bca5038823c0d0f14efe06439109354a10e014c")}
TASKS = {"mafand_tsn": "en-setswana", "mafand_lug": "en-luganda", "svamp": "svamp", "arc": "arc-challenge"}
TASK_TITLES = {"mafand_tsn": "English→Setswana (chrF++)", "mafand_lug": "English→Luganda (chrF++)",
               "svamp": "SVAMP (accuracy %)", "arc": "ARC-Challenge (accuracy %)"}
# code name of each adapter kind -> public method name
METHODS = {"additive": "lora", "polar": "phase-lora", "dora": "dora", "phase_dora": "phase-dora",
           "stiefel": "polar", "phase_stiefel": "phase-polar"}
METHOD_TITLES = {"additive": "LoRA", "polar": "Phase LoRA", "dora": "DoRA", "phase_dora": "Phase DoRA",
                 "stiefel": "PoLAR", "phase_stiefel": "Phase PoLAR"}
# The two studies on Qwen3-1.7B: public folder name -> run directory
STUDIES = {"lr-study": ROOT / "runs" / "lr_study", "tuned": ROOT / "runs" / "gauntlet" / "study"}
TUNED_SEEDS = (12, 13, 14, 15, 16)          # the tuned comparison's final runs; seed 11 ran the tuning tries
LR_STUDY_RATES = (1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2)
# public name -> title of every method of the two studies, in table order
STUDY_METHODS = {"lora": "LoRA", "phase-lora": "Phase LoRA", "dora": "DoRA", "polar": "PoLAR",
                 "riemannian-lora": "Riemannian LoRA", "lora-plus": "LoRA+", "phase-lora-dual": "Phase LoRA Dual",
                 "delora": "DeLoRA"}
STUDY_TASKS = ("svamp", "arc")
# The score each task reports: repetition-blocked decoding for translation, greedy decoding for the rest
SCORE_DIR = {"mafand_tsn": "test_norepeat", "mafand_lug": "test_norepeat", "svamp": "test", "arc": "test"}
LICENSES = {"qwen3-0.6b-base": "Apache-2.0 (Qwen3)", "qwen3-1.7b-base": "Apache-2.0 (Qwen3)",
            "lfm3-1.7b-base": "LFM Open License v1.0 (LFM3)"}


def main_runs():
    """Every main run of the design, from runs/score_all.txt (run_sweep --phase list)."""
    return [json.loads((ROOT / line).read_text()) for line in (RUNS_DIR / "score_all.txt").read_text().split()]


REPO = "phase-lora"


def folder(result):
    args = result["args"]
    return Path(args["model"]) / TASKS[args["dataset"]] / METHODS[args["kind"]] / f"seed-{args['seed']}"


def study_method(args):
    """Public name of a study run's method. Riemannian LoRA and LoRA+ are the additive kind with another optimizer,
    Phase LoRA Dual is the polar kind with its own rate for the angles."""
    if args["kind"] == "additive" and args.get("precond") is not None:
        return "riemannian-lora"
    if args["kind"] == "additive" and args.get("lr_ratio") is not None:
        return "lora-plus"
    if args["kind"] == "polar" and args.get("angle_lr") is not None:
        return "phase-lora-dual"
    return {"delora": "delora"}.get(args["kind"]) or METHODS[args["kind"]]


def study_rate(args):
    """The learning-rate study's rate of a run: --lr, or for LoRA+ A's rate --lr / --lr-ratio, as the grid value."""
    rate = args["lr"] / args["lr_ratio"] if args.get("lr_ratio") is not None else args["lr"]
    return next(lr for lr in LR_STUDY_RATES if abs(lr - rate) <= 1e-9 * lr)


def study_runs(study):
    """The reported runs of one study: every learning-rate study run, or the tuned comparison's final runs."""
    runs = []
    for path in sorted(STUDIES[study].glob("*.json")):
        result = json.loads(path.read_text())
        if "args" in result and (study == "lr-study" or result["args"]["seed"] in TUNED_SEEDS):
            runs.append(result)
    return runs


def adapters():
    """(study, run, trained weights file, Hub folder) of every adapter on the Hub; study None is the main experiment.
    The learning-rate study reports the weights at the end of training, the others the best-dev weights."""
    entries = [(None, result, RUNS_DIR / result["weights"], folder(result)) for result in main_runs()]
    for result in study_runs("lr-study"):
        args = result["args"]
        entries.append(("lr-study", result, STUDIES["lr-study"] / result["final_weights"],
                        Path("lr-study") / args["model"] / TASKS[args["dataset"]] / study_method(args)
                        / f"lr-{study_rate(args):g}" / f"seed-{args['seed']}"))
    for result in study_runs("tuned"):
        args = result["args"]
        entries.append(("tuned", result, STUDIES["tuned"] / result["weights"],
                        Path("tuned") / args["model"] / TASKS[args["dataset"]] / study_method(args)
                        / f"seed-{args['seed']}"))
    return entries


def study_scores(study, result):
    """(test score, forgetting, MMLU 0-shot accuracy) of one study run; a measure not taken is None."""
    base, tag = STUDIES[study], result["tag"]
    test = json.loads((base / ("test_final" if study == "lr-study" else "test") / f"{tag}.json").read_text())["score"]
    measured = {}
    for name, key in (("forgetting", "forgetting"), ("mmlu_0shot", "accuracy")):
        path = base / name / f"{tag}.json"
        measured[name] = json.loads(path.read_text())[key] if path.exists() else None
    return test, measured["forgetting"], measured["mmlu_0shot"]


def run_scores(result):
    """(test score, forgetting) of one run; forgetting is None if not measured."""
    tag, dataset = result["tag"], result["args"]["dataset"]
    test = json.loads((RUNS_DIR / SCORE_DIR[dataset] / f"{tag}.json").read_text())["score"]
    forgetting_path = RUNS_DIR / "forgetting" / f"{tag}.json"
    forgetting = json.loads(forgetting_path.read_text())["forgetting"] if forgetting_path.exists() else None
    return test, forgetting


def export(stage, weights_too=True):
    """Every adapter and its config.json into <stage>/phase-lora/, and the model card; weights_too=False writes only
    the model card."""
    by_model, studies = {}, {"lr-study": [], "tuned": []}
    for study, result, weights_file, place in adapters():
        args = result["args"]
        model = args["model"]
        target = stage / REPO / place
        target.mkdir(parents=True, exist_ok=True)
        if weights_too:
            weights = torch.load(weights_file, map_location="cpu")
            save_file({name: tensor.contiguous() for name, tensor in weights.items()}, target / "adapter.safetensors")
        if study is None:
            (test, forgetting), mmlu = run_scores(result), None
        else:
            test, forgetting, mmlu = study_scores(study, result)
        repository, revision = BASES[model]
        config = {"method": METHOD_TITLES[args["kind"]] if study is None else STUDY_METHODS[study_method(args)],
                  "kind": args["kind"], "base_model": repository, "base_revision": revision,
                  "task": TASKS[args["dataset"]], "rank": args["rank"], "alpha": args["alpha"], "lam": args["lam"],
                  "learning_rate": args["lr"], "epochs": args["epochs"], "seed": args["seed"]}
        if study is not None:
            # the settings of the studies' methods; train_compare.py reads them under these names
            config.update({key: args.get(key) for key in
                           ("decay", "lr_ratio", "precond", "angle_lr", "delora_lambda", "lambda_lr")})
            config.update({"study": study, "weights": "end of training" if study == "lr-study" else "best dev loss"})
            if study == "lr-study":
                config["study_learning_rate"] = study_rate(args)
        config.update({"test_score": test, "test_metric": TASK_TITLES[args["dataset"]],
                       "forgetting_nats_per_token": forgetting})
        if study == "tuned":
            config["mmlu_0shot_accuracy"] = mmlu
        config.update({"run_tag": result["tag"], "training_code_version": result["code_version"], "code": GITHUB})
        if weights_too:
            (target / "config.json").write_text(json.dumps(config, indent=1) + "\n")
        if study is None:
            by_model.setdefault(model, []).append((args["dataset"], args["kind"], test))
        else:
            studies[study].append((args, test, forgetting, mmlu))
    (stage / REPO / "README.md").write_text(model_card(by_model, studies))
    print(f"{REPO}: " + ", ".join(f"{model} {len(rows)}" for model, rows in by_model.items())
          + ", " + ", ".join(f"{study} {len(rows)}" for study, rows in studies.items()) + " adapters")


def score_table(rows):
    mean = {}
    for dataset, kind, test in rows:
        mean.setdefault((dataset, kind), []).append(test)
    lines = ["| Method | " + " | ".join(TASK_TITLES[d] for d in TASKS) + " |", "|---" * (len(TASKS) + 1) + "|"]
    for kind in METHODS:
        cells = [f"{statistics.mean(mean[(dataset, kind)]):.1f}" for dataset in TASKS]
        lines.append(f"| {METHOD_TITLES[kind]} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def study_tables(studies):
    """Mean results of the two studies: accuracy by learning rate, and the tuned comparison's measures."""
    def mean(values):
        values = [v for v in values if v is not None]
        return statistics.mean(values) if values else None
    lr_rows = studies["lr-study"]
    lines = []
    for task in STUDY_TASKS:
        lines += [f"**{TASK_TITLES[task]}**, by learning rate", "",
                  "| Rate | " + " | ".join(STUDY_METHODS.values()) + " |", "|---" * (len(STUDY_METHODS) + 1) + "|"]
        for rate in LR_STUDY_RATES:
            cells = [mean([test for args, test, _, _ in lr_rows if args["dataset"] == task and
                           study_method(args) == method and study_rate(args) == rate]) for method in STUDY_METHODS]
            lines.append(f"| {rate:g} | " + " | ".join(f"{c:.1f}" for c in cells) + " |")
        lines.append("")
    lr_table = "\n".join(lines).strip()
    tuned_rows = studies["tuned"]
    # MMLU as the change against the base model, as the paper reports it
    mmlu_base = json.loads((STUDIES["tuned"] / "mmlu_0shot" / "analysis.json").read_text())["base"]
    lines = ["| Method | SVAMP | ARC-Challenge | Forgetting SVAMP | Forgetting ARC | MMLU change SVAMP | MMLU change ARC |",
             "|---|---|---|---|---|---|---|"]
    for method, title in STUDY_METHODS.items():
        cell = {(task, i): mean([row[i] for row in tuned_rows if row[0]["dataset"] == task
                                 and study_method(row[0]) == method]) for task in STUDY_TASKS for i in (1, 2, 3)}
        lines.append(f"| {title} | {cell[('svamp', 1)]:.1f} | {cell[('arc', 1)]:.1f} | {cell[('svamp', 2)]:+.3f} | "
                     f"{cell[('arc', 2)]:+.3f} | {cell[('svamp', 3)] - mmlu_base:+.1f} | {cell[('arc', 3)] - mmlu_base:+.1f} |")
    return lr_table, "\n".join(lines)


def model_card(by_model, studies):
    main_total = sum(len(rows) for rows in by_model.values())
    total = main_total + sum(len(rows) for rows in studies.values())
    lr_table, tuned_table = study_tables(studies)
    bases = "\n".join(f"- {BASES[model][0]}" for model in by_model)
    tables = "\n\n".join(f"**{BASES[model][0]}** (`{model}/`)\n\n{score_table(rows)}" for model, rows in by_model.items())
    licenses = "; ".join(sorted(set(LICENSES[model] for model in by_model)))
    return f"""---
license: other
license_name: mixed
license_link: https://huggingface.co/WinterBlossom/{REPO}#license
base_model:
{bases}
tags:
- lora
- phase-lora
- adapter
---

# Phase LoRA: the trained adapters

The {total} adapters of the main experiment, the learning-rate study and the tuned comparison of the paper
[Phase LoRA: Low-Rank Adapters in Polar Coordinates]({PAPER}), all rank 64 on `q_proj` and `v_proj`.
Code: [{GITHUB}]({GITHUB}).

Phase LoRA stores every entry of the low-rank factors as a length and an angle, with exactly LoRA's parameters:

- **Best overall of six adapters** in the main experiment: significantly ahead of LoRA, DoRA, PoLAR and Phase PoLAR
  (chosen after the results).
- **Forgets 1.5–3.7× less than LoRA** in 11 of 12 settings of the main experiment.
- **Wider learning-rate range:** a badly chosen rate costs it significantly fewer points than LoRA, DoRA, PoLAR,
  Riemannian LoRA and LoRA+; when every method is tuned, no rival scores significantly higher.

## Main experiment

{main_total} adapters: {len(by_model)} base models × 4 tasks × 6 methods × 5 seeds (best-dev weights).
Mean test score over 5 seeds:

{tables}

## Learning-rate study (`lr-study/`)

{len(studies["lr-study"])} adapters on Qwen3-1.7B: 8 methods × 6 learning rates × 2 tasks × 5 seeds (6–10), each
method at its authors' settings, weights at the end of training. Mean test accuracy (%) over 5 seeds; for LoRA+ the
rate is A's, and Phase LoRA Dual (Phase LoRA with separate learning rates for lengths and angles) keeps its angles'
learning rate at π/2:

{lr_table}

## Tuned comparison (`tuned/`)

{len(studies["tuned"])} adapters on Qwen3-1.7B: each method tuned by its own 25-try search, then trained on 5 new seeds
(12–16), best-dev weights. Mean over 5 seeds: test accuracy (%), forgetting (rise of the WikiText-103 loss, nats per
token) and the change of 0-shot MMLU accuracy against the base model (points):

{tuned_table}

## Layout

- `<model>/<task>/<method>/seed-<n>/`: the main experiment. Models: {", ".join(f"`{model}`" for model in by_model)}.
  Tasks: `en-setswana`, `en-luganda`, `svamp`, `arc-challenge`. Methods: `lora`, `phase-lora`, `dora`,
  `phase-dora`, `polar`, `phase-polar`.
- `lr-study/qwen3-1.7b-base/<task>/<method>/lr-<rate>/seed-<n>/` (`lr-0.0001` to `lr-0.03`) and `tuned/qwen3-1.7b-base/<task>/<method>/seed-<n>/`:
  the two studies. Tasks: `svamp`, `arc-challenge`. Methods: {", ".join(f"`{m}`" for m in STUDY_METHODS)}.

Each folder holds `adapter.safetensors` and `config.json` (settings, test score, forgetting where measured).

## Use

These are not in PEFT's save format; load them with the repository's `load` function, which rebuilds the base model
at its pinned revision and attaches the adapter (`device="cpu"` works too; the default is `"cuda"`).

```bash
git clone {GITHUB} && cd Phase-LoRA && uv sync && source .venv/bin/activate
```
```python
import sys; sys.path[:0] = ["scripts", "src"]
from hub_adapters import load
tok, model = load("WinterBlossom/{REPO}", "qwen3-1.7b-base", "svamp", "phase-lora", seed=1)
tok, model = load("WinterBlossom/{REPO}", "qwen3-1.7b-base", "svamp", "lora", seed=6, study="lr-study", lr=1e-3)
tok, model = load("WinterBlossom/{REPO}", "qwen3-1.7b-base", "svamp", "delora", seed=12, study="tuned")
```

LFM3 loads with transformers 5.18.0 or newer: run in `.venv-lfm3`, built from `requirements-lfm3.txt`, then
`load("WinterBlossom/{REPO}", "lfm3-1.7b-base", "svamp", "phase-lora", seed=1)`. Its 13 convolution
layers have no `q_proj` or `v_proj`, so its adapters sit on its 11 attention layers.

## License

Adapters: MIT, the license of the code ([LICENSE]({GITHUB}/blob/main/LICENSE)), except that the translation adapters
(`en-setswana`, `en-luganda`) are for non-commercial use, since their training data, MAFAND-MT, is CC BY-NC 4.0. Using an adapter also means using
its base model, under that model's license.

Base models: {licenses}. Training data: MAFAND-MT (CC BY-NC 4.0), SVAMP (MIT), ARC (CC BY-SA 4.0).

## Citation

```bibtex
@misc{{ovalekar2026phaselora,
  title     = {{Phase {{LoRA}}: Low-Rank Adapters in Polar Coordinates}},
  author    = {{Ovalekar, Vihaan}},
  year      = {{2026}},
  publisher = {{Zenodo}},
  doi       = {{10.5281/zenodo.24393045}},
  url       = {{{PAPER}}}
}}
```
"""


def build(config, weights, device="cuda"):
    """Base model at its pinned revision plus the adapter, as phase_lora.train_utils.attach builds it."""
    tok = AutoTokenizer.from_pretrained(config["base_model"], revision=config["base_revision"], trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(config["base_model"], revision=config["base_revision"],
                                                 dtype=torch.bfloat16, trust_remote_code=True).to(device)
    model.requires_grad_(False)
    torch.manual_seed(config["seed"])          # as training; every tensor is then replaced by the saved weights
    model = attach(model, config["kind"], config["rank"], config["alpha"], lam=config["lam"],
                   delora_lambda=config.get("delora_lambda"))
    trainable = {name for name, parameter in model.named_parameters() if parameter.requires_grad}
    if set(weights) != trainable:
        raise ValueError(f"adapter holds {len(weights)} tensors, the rebuilt model has {len(trainable)} trainable")
    model.load_state_dict({name: tensor.to(device) for name, tensor in weights.items()}, strict=False)
    model.eval()
    return tok, model


def load(repository, model, task, method, seed=1, device="cuda", study=None, lr=None):
    """Download one adapter from the Hub and return (tokenizer, model). study: None (the main experiment),
    "lr-study" (then give lr, one of LR_STUDY_RATES) or "tuned"."""
    from huggingface_hub import hf_hub_download
    if study not in (None, "lr-study", "tuned"):
        raise ValueError(f"study must be None, 'lr-study' or 'tuned', not {study!r}")
    if study == "lr-study" and lr not in LR_STUDY_RATES:
        raise ValueError(f"the learning-rate study needs lr, one of {LR_STUDY_RATES}")
    prefix = f"{model}/{task}/{method}/seed-{seed}"
    if study == "lr-study":
        prefix = f"lr-study/{model}/{task}/{method}/lr-{lr:g}/seed-{seed}"
    elif study == "tuned":
        prefix = f"tuned/{model}/{task}/{method}/seed-{seed}"
    config = json.loads(Path(hf_hub_download(repository, f"{prefix}/config.json")).read_text())
    weights = load_file(hf_hub_download(repository, f"{prefix}/adapter.safetensors"))
    return build(config, weights, device)


def check(stage, count):
    """Staged tensors equal the trained ones bit for bit, for every run; for `count` runs of each kind and model,
    the model built from the staged files gives the same logits as score_test.load_run, bit for bit."""
    import score_test
    entries = adapters()
    for _, result, weights_file, place in entries:
        staged = load_file(stage / REPO / place / "adapter.safetensors")
        trained = torch.load(weights_file, map_location="cpu")
        if staged.keys() != trained.keys() or not all(torch.equal(staged[k], trained[k]) for k in trained):
            sys.exit(f"{result['tag']}: staged tensors differ from the trained ones")
    print(f"{len(entries)} staged adapters equal the trained tensors")
    chosen = {}
    for study, result, weights_file, place in entries:
        args = result["args"]
        key = (study or "main", args["model"], args["kind"] if study is None else study_method(args))
        if len(chosen.setdefault(key, [])) < count:
            chosen[key].append((result, weights_file, place))
    prompt = "Question: A farmer has 12 cows and buys 7 more. How many cows does the farmer have?\nAnswer:"
    for (study, model_name, kind), picked in sorted(chosen.items()):
        for result, weights_file, place in picked:
            target = stage / REPO / place
            config = json.loads((target / "config.json").read_text())
            tok, hub_model = build(config, load_file(target / "adapter.safetensors"))
            ids = tok(prompt, return_tensors="pt")["input_ids"].cuda()
            with torch.no_grad():
                hub_logits = hub_model(input_ids=ids).logits
            del hub_model
            # the trained run, with its weights file given in full (RUNS_DIR / an absolute path is that path)
            _, trained_model = score_test.load_run({**result, "weights": str(weights_file)})
            with torch.no_grad():
                trained_logits = trained_model(input_ids=ids).logits
            del trained_model
            score_test.release_gpu()
            same = torch.equal(hub_logits, trained_logits)
            print(f"{study} {model_name} {kind} seed {result['args']['seed']}: {'EQUAL' if same else 'DIFFERENT'}",
                  flush=True)
            if not same:
                sys.exit("the staged adapter does not rebuild the trained model")


def upload(stage, user):
    from huggingface_hub import HfApi
    api = HfApi()
    repo_id = f"{user}/{REPO}"
    api.create_repo(repo_id, repo_type="model", private=False, exist_ok=True)
    # upload_large_folder resumes an interrupted upload; huggingface_hub 2.x removed it, so upload_folder there
    if hasattr(api, "upload_large_folder"):
        api.upload_large_folder(repo_id=repo_id, folder_path=stage / REPO, repo_type="model")
    else:
        api.upload_folder(repo_id=repo_id, folder_path=stage / REPO, repo_type="model",
                          commit_message="Trained adapters, model card")
    print(f"uploaded https://huggingface.co/{repo_id}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["export", "card", "check", "upload"])
    parser.add_argument("stage", type=Path)
    parser.add_argument("user", nargs="?")
    parser.add_argument("--runs", type=int, default=1, help="check: runs per method and model to rebuild on the GPU")
    a = parser.parse_args()
    if a.action in ("export", "card"):
        export(a.stage, weights_too=a.action == "export")
    elif a.action == "check":
        check(a.stage, a.runs)
    else:
        if not a.user:
            sys.exit("upload needs the Hub user name")
        upload(a.stage, a.user)


if __name__ == "__main__":
    main()
