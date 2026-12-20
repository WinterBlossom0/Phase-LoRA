# Phase LoRA

**Low-rank adapters in polar coordinates: every weight of the adapter becomes a magnitude and an angle. Same parameters, same expressiveness, better fine-tuning.**

**Paper:** [Phase LoRA: Low-Rank Adapters in Polar Coordinates](https://doi.org/10.5281/zenodo.24393045) (preprint, Zenodo, DOI [10.5281/zenodo.24393045](https://doi.org/10.5281/zenodo.24393045))
**Adapters:** the 360 adapters of the main experiment on Hugging Face: [WinterBlossom/phase-lora](https://huggingface.co/WinterBlossom/phase-lora)

## Highlights

- **The best of six adapters** across three models from two families (Qwen3-0.6B, Qwen3-1.7B, LFM3-1.7B) and four tasks: significantly ahead of LoRA, DoRA, PoLAR and Phase PoLAR, with exactly LoRA's number of parameters.
- **The phase version beats the original in 25 of 36 head-to-head comparisons** with LoRA, DoRA and PoLAR.
- **Up to +3.35 chrF++** in translation (Qwen3-0.6B) and **+5.5 points** on SVAMP math (LFM3-1.7B).
- **Forgets 1.5–3.7× less than LoRA** in 11 of 12 settings: the model stays much closer to the original on ordinary Wikipedia text.
- **Holds up when every method is tuned:** after a 25-try search each, no rival scores significantly higher, and Phase LoRA forgets significantly less than PoLAR, LoRA+ and Riemannian LoRA.
- **Wider learning-rate range:** a badly chosen learning rate costs Phase LoRA significantly fewer points than LoRA, DoRA, PoLAR, Riemannian LoRA and LoRA+; it keeps working where LoRA breaks (Qwen3-1.7B, ARC-Challenge at 3e-3: 78.1 vs 26.5).
- **Steadier:** Phase LoRA varies less between random seeds than LoRA in 10 of 12 settings.
- **Drop-in:** no extra parameters and no change to what the adapter can express. It also matched LoRA's best accuracy on Hugging Face PEFT's own benchmark and forgot less there too.

## How it works

Phase LoRA writes each entry of the low-rank factors as a complex number in polar form, $`\rho\,e^{i\varphi}`$, and uses the real part of the complex product as the weight update:

```math
\Delta W = \frac{\alpha}{r}\,\mathrm{Re}\!\left(A B^{H}\right), \qquad A = \rho_A e^{i\varphi_A},\quad B = \rho_B e^{i\varphi_B}
```

At complex rank r/2 this reaches exactly the updates that LoRA reaches at rank r, with exactly as many parameters. What changes is how the optimizer moves through them: it adjusts a magnitude and an angle for every entry instead of a raw value. The same idea gives Phase DoRA and Phase PoLAR.

## Results

Rank 64, mean of 5 seeds. Translation (En→Tsn = English→Setswana, En→Lug = English→Luganda) is scored in chrF++; SVAMP and ARC-Challenge in accuracy (%). **Bold** marks the best of the six adapters in each column. $\color{blue}{\text{Blue}}$: Phase LoRA is significantly better than that adapter in that model and task; $\color{red}{\text{red}}$: significantly worse (Welch, Holm-corrected over each adapter's 12 cells, p < 0.05; chosen after the results).

| Model | Adapter | Params | En→Tsn | En→Lug | SVAMP | ARC |
|---|---|:---:|:---:|:---:|:---:|:---:|
| Qwen3-0.6B | *Base model* | – | *8.8* | *9.5* | *0.3* | *62.6* |
| | LoRA | 9.18M | $\color{blue}{30.1}$ | 29.9 | 69.5 | 68.0 |
| | **Phase LoRA** | 9.18M | 33.5 | **31.2** | 71.9 | 68.7 |
| | DoRA | 9.26M | $\color{blue}{30.6}$ | 30.5 | 71.2 | 67.9 |
| | Phase DoRA | 9.26M | **33.6** | 31.1 | **72.1** | **68.9** |
| | PoLAR | 9.40M | $\color{blue}{32.4}$ | 30.8 | 68.9 | 67.4 |
| | Phase PoLAR | 9.40M | $\color{blue}{32.5}$ | 31.2 | 70.1 | 67.7 |
| Qwen3-1.7B | *Base model* | – | *11.2* | *12.6* | *1.0* | *80.1* |
| | LoRA | 12.85M | 32.6 | 31.5 | 76.5 | 79.3 |
| | **Phase LoRA** | 12.85M | **33.8** | 31.7 | 76.2 | **81.5** |
| | DoRA | 12.93M | $\color{blue}{32.6}$ | 31.1 | **78.1** | 79.1 |
| | Phase DoRA | 12.93M | 33.6 | **31.8** | 75.8 | 81.3 |
| | PoLAR | 13.07M | $\color{blue}{32.2}$ | 31.3 | 77.9 | 80.5 |
| | Phase PoLAR | 13.07M | $\color{blue}{32.1}$ | 31.3 | 77.0 | 80.8 |
| LFM3-1.7B | *Base model* | – | *10.2* | *14.5* | *6.3* | *69.9* |
| | LoRA | 4.69M | 33.6 | $\color{red}{\mathbf{31.6}}$ | 73.9 | 77.5 |
| | **Phase LoRA** | 4.69M | 33.0 | 29.9 | 79.4 | 79.0 |
| | DoRA | 4.71M | **33.7** | $\color{red}{31.4}$ | $\color{blue}{73.7}$ | 77.4 |
| | Phase DoRA | 4.71M | 33.1 | 29.7 | **79.9** | **79.0** |
| | PoLAR | 4.78M | 32.0 | 30.6 | 79.5 | 78.2 |
| | Phase PoLAR | 4.78M | $\color{blue}{31.3}$ | 30.3 | 75.9 | 78.4 |

| Phase LoRA vs | Effect | 95 % CI | p (Holm) |
|---|:---:|:---:|:---:|
| LoRA | $\color{blue}{\mathbf{+0.78}}$ | [+0.20, +1.37] | 0.019 |
| DoRA | $\color{blue}{\mathbf{+0.91}}$ | [+0.29, +1.53] | 0.014 |
| PoLAR | $\color{blue}{\mathbf{+1.14}}$ | [+0.61, +1.67] | 2 × 10⁻⁴ |
| Phase PoLAR | $\color{blue}{\mathbf{+1.42}}$ | [+0.92, +1.92] | 7 × 10⁻⁷ |
| Phase DoRA | +0.04 | [−0.33, +0.41] | 0.83 |

Over all three models and four tasks. The effect is how far Phase LoRA is ahead, in units of the normal run-to-run variation: 1 means ahead by about as much as one run typically differs from its method's average. $\color{blue}{\text{Blue}}$: significant (Holm, p < 0.05). Phase DoRA, the other phase adapter, is level with it.

### Forgetting

How much each fine-tuned model loses of its general language ability: how much worse it predicts ordinary Wikipedia text (the WikiText-103 test set) than the untouched base model, as the rise in loss per token, mean of 5 seeds. **Lower is better; bold marks the lowest of each model's column (before rounding).** $\color{blue}{\text{Blue}}$ and $\color{red}{\text{red}}$ as above.

| Model | Adapter | Setswana | Luganda | SVAMP | ARC |
|---|---|:---:|:---:|:---:|:---:|
| Qwen3-0.6B | LoRA | $\color{blue}{+3.57}$ | $\color{blue}{+4.20}$ | $\color{blue}{+0.40}$ | $\color{blue}{+0.045}$ |
| | Phase LoRA | +1.68 | +1.97 | **+0.19** | **+0.031** |
| | DoRA | $\color{blue}{+3.52}$ | $\color{blue}{+3.75}$ | $\color{blue}{+0.43}$ | $\color{blue}{+0.048}$ |
| | Phase DoRA | **+1.66** | +1.97 | +0.20 | +0.034 |
| | PoLAR | +1.69 | $\color{red}{+1.61}$ | +0.19 | +0.059 |
| | Phase PoLAR | +1.74 | $\color{red}{\mathbf{+1.50}}$ | $\color{blue}{+0.30}$ | $\color{blue}{+0.071}$ |
| Qwen3-1.7B | LoRA | $\color{blue}{+1.79}$ | $\color{blue}{+2.50}$ | $\color{blue}{+0.24}$ | $\color{blue}{+0.074}$ |
| | Phase LoRA | **+0.61** | +0.80 | **+0.07** | **+0.021** |
| | DoRA | $\color{blue}{+1.79}$ | $\color{blue}{+2.43}$ | $\color{blue}{+0.24}$ | $\color{blue}{+0.074}$ |
| | Phase DoRA | +0.62 | +0.74 | $\color{blue}{+0.33}$ | +0.021 |
| | PoLAR | $\color{blue}{+0.81}$ | **+0.72** | +0.13 | $\color{blue}{+0.039}$ |
| | Phase PoLAR | $\color{blue}{+0.77}$ | +0.74 | $\color{blue}{+0.19}$ | $\color{blue}{+0.045}$ |
| LFM3-1.7B | LoRA | $\color{blue}{+0.87}$ | $\color{red}{+1.38}$ | $\color{blue}{+0.90}$ | $\color{blue}{+0.069}$ |
| | Phase LoRA | **+0.39** | +3.89 | +0.24 | **+0.027** |
| | DoRA | $\color{blue}{+0.88}$ | $\color{red}{+1.49}$ | $\color{blue}{+0.84}$ | $\color{blue}{+0.068}$ |
| | Phase DoRA | +0.41 | +3.90 | +0.24 | +0.027 |
| | PoLAR | +0.43 | $\color{red}{\mathbf{+0.43}}$ | $\color{red}{\mathbf{+0.18}}$ | +0.051 |
| | Phase PoLAR | $\color{blue}{+0.45}$ | $\color{red}{+0.44}$ | $\color{blue}{+0.66}$ | $\color{blue}{+0.082}$ |

Phase LoRA forgets less than LoRA in 11 of the 12 columns and the least of all six in 7 of them (average place 2.0 of 6). The exception is LFM3-1.7B on Luganda, where it chose a higher learning rate. The base models score 2.539 (Qwen3-0.6B), 2.240 (Qwen3-1.7B) and 2.359 (LFM3-1.7B).

### Learning-rate range

Eight adapters on Qwen3-1.7B at six learning rates, 5 new seeds each. LoRA and Phase LoRA were planned; the other six were added after the LoRA and Phase LoRA results: each other method at its authors' settings, and Phase LoRA Dual with its angles' rate fixed at π/2 ([plan](docs/lr_study_plan.md)). Test accuracy (%) of the weights at the end of training, mean of 5 seeds.

$\color{blue}{\text{Blue}}$: Phase LoRA is significantly better at that rate; $\color{red}{\text{red}}$: significantly worse (Welch, Holm-corrected over each adapter's 12 cells, p < 0.05; planned for LoRA, chosen after the results for the others). \*: still improving when training stopped (in at least 3 of 5 runs).

**SVAMP**

| Learning rate | LoRA | Phase LoRA | DoRA | PoLAR | Riemannian LoRA | LoRA+ | Phase LoRA Dual† | DeLoRA |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| 1e-4 | $\color{red}{73.9}$ \* | 71.8\* | $\color{red}{74.4}$ | $\color{blue}{66.2}$ \* | 73.1\* | $\color{red}{76.5}$ | 75.5\* | $\color{red}{81.1}$ |
| 3e-4 | 75.7 | 74.5 | 76.3 | 73.9\* | 75.3 | $\color{red}{78.1}$ \* | 74.4\* | $\color{red}{80.3}$ |
| 1e-3 | 76.1\* | 76.4 | 76.9\* | 76.6\* | 76.3 | $\color{blue}{66.4}$ | 75.9\* | 78.0\* |
| 3e-3 | 64.0\* | 76.7 | $\color{blue}{63.1}$ \* | 79.1 | $\color{blue}{65.7}$ | $\color{blue}{0.0}$ | 74.0\* | 73.2\* |
| 1e-2 | 0.0 | 4.1\* | 0.0 | 1.7 | 0.4 | 0.0 | 0.0 | 53.6\* |
| 3e-2 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 42.5 |

**ARC-Challenge**

| Learning rate | LoRA | Phase LoRA | DoRA | PoLAR | Riemannian LoRA | LoRA+ | Phase LoRA Dual† | DeLoRA |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| 1e-4 | 81.5 | 81.2 | 81.6 | $\color{blue}{80.2}$ | 81.9 | 81.8 | $\color{red}{82.7}$ | 81.5 |
| 3e-4 | 81.6 | 81.7 | 81.9 | 81.3 | 82.1 | $\color{blue}{79.9}$ | $\color{red}{82.8}$ | 81.4 |
| 1e-3 | $\color{blue}{80.1}$ | 81.7 | 80.8 | 82.1 | $\color{blue}{79.1}$ | $\color{blue}{26.7}$ | 82.1 | $\color{blue}{79.2}$ |
| 3e-3 | $\color{blue}{26.5}$ | 78.1 | $\color{blue}{26.3}$ | 80.4 | $\color{blue}{61.2}$ | $\color{blue}{26.5}$ \* | 78.6\* | 46.5 |
| 1e-2 | 26.8 | 26.2 | 26.5\* | 26.5\* | 26.4\* | 26.5 | 25.8\* | 25.9 |
| 3e-2 | 26.5 | 26.5 | 26.4\* | 26.1\* | 26.5\* | 26.5 | 26.7 | 26.3 |

† Phase LoRA with separate learning rates for magnitudes and angles (defined under the tuned comparison); here the rate in the first column is the magnitudes', and the angles' rate stays at π/2 in every row. For LoRA+ the rate is A's; B's rate is 8 times A's.

- Phase LoRA works from 1e-4 to 3e-3. LoRA works from 1e-4 to 1e-3.
- At 3e-3 LoRA breaks: on ARC it only guesses (26.5); on SVAMP its score jumps between seeds (64.0 ± 7.3).
- With the learning rate picked on the development set for each seed, LoRA and Phase LoRA do not differ significantly (Phase LoRA minus LoRA: SVAMP +1.1 points, 95 % CI [−1.2, +3.5]; ARC −0.4, [−1.7, +0.9]; Holm p = 0.58).

Points below each adapter's own best learning rate, averaged over the six rates (lower is better); the extra points are averaged over both tasks. **Bold**: best per column; $\color{blue}{\text{blue}}$: Phase LoRA is significantly better.

| Adapter | SVAMP | ARC | Extra points lost vs Phase LoRA | p |
|---|:---:|:---:|:---:|:---:|
| **Phase LoRA** | 26.2 | **19.1** | – | – |
| LoRA | 27.8 | 27.8 | $\color{blue}{+5.1}$ | 0.006 |
| DoRA | 28.4 | 28.0 | $\color{blue}{+5.5}$ | 0.005 |
| PoLAR | 29.6 | 19.3 | $\color{blue}{+1.8}$ | 0.002 |
| Riemannian LoRA | 27.8 | 22.5 | $\color{blue}{+2.5}$ | 0.004 |
| LoRA+ | 41.3 | 37.1 | $\color{blue}{+16.6}$ | 0.0006 |
| Phase LoRA Dual | 25.9 | 19.7 | +0.1 | 0.74 |
| DeLoRA | **13.0** | 24.7 | −3.8 | 0.49 |

p: permutation test; LoRA's is the planned test, the six added adapters' are Holm-corrected over the six. Counted as the plan set out before the runs, LoRA and Phase LoRA have equally wide good zones (rates within 2 points of their best: SVAMP 2, ARC 3, for both); at the rates below their best rate, Phase LoRA loses 0.4 points more (averaged as in the table; p = 0.005).

### Tuned comparison

Qwen3-1.7B; each adapter tuned by its own 25-try search, then retrained on 5 new seeds. Accuracy (%), forgetting on Wikipedia text (lower is better) and MMLU change against the base model (higher is better). **Bold**: best per column (before rounding). $\color{blue}{\text{Blue}}$: Phase LoRA is significantly better on that task; $\color{red}{\text{red}}$: Phase LoRA is significantly worse (Welch per task, Holm-corrected over the 12 tests of each measure, p < 0.05; chosen after the results). DeLoRA was added after the other adapters' results.

| Adapter | SVAMP | ARC | Forgetting SVAMP | Forgetting ARC | MMLU SVAMP | MMLU ARC |
|---|:---:|:---:|:---:|:---:|:---:|:---:|
| LoRA | 78.7 | 82.4 | $\color{red}{\mathbf{+0.007}}$ | +0.008 | **−0.2** | +0.6 |
| **Phase LoRA** | 78.8 | 82.3 | +0.028 | +0.008 | −0.7 | +0.9 |
| DoRA | **80.1** | 82.4 | $\color{red}{+0.016}$ | $\color{red}{+0.006}$ | −0.4 | +0.8 |
| PoLAR | 78.9 | $\color{blue}{80.9}$ | $\color{blue}{+0.065}$ | +0.012 | −1.3 | +0.3 |
| Riemannian LoRA | 78.9 | 82.2 | $\color{blue}{+0.038}$ | $\color{blue}{+0.030}$ | −0.9 | +0.9 |
| LoRA+ | 78.7 | 82.3 | $\color{blue}{+0.085}$ | $\color{blue}{+0.022}$ | −1.4 | +0.6 |
| Phase LoRA Dual† | 77.6 | 82.4 | +0.135 | +0.003 | −2.2 | +0.9 |
| DeLoRA | 77.7 | **82.5** | $\color{red}{+0.007}$ | $\color{red}{\mathbf{+0.001}}$ | −0.9 | **+1.2** |

† Phase LoRA with separate learning rates for magnitudes and angles, added after the SVAMP results; its tests pool the two tasks, and only its MMLU change differs significantly from Phase LoRA's (lower, p = 0.04). The MMLU columns were added after the Wikipedia results.

---

## Use it

```python
from transformers import AutoModelForCausalLM
from phase_lora.train_utils import attach

model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-0.6B-Base").requires_grad_(False)
model = attach(model, kind="polar", r=64, alpha=64)   # Phase LoRA on q_proj and v_proj
```

| `kind` | Adapter |
|---|---|
| `additive` · `polar` | LoRA · Phase LoRA |
| `dora` · `phase_dora` | DoRA · Phase DoRA |
| `stiefel` · `phase_stiefel` | PoLAR · Phase PoLAR (also pass `lam`, the landing weight; the runs here pick it from {1e-3, 5e-3, 0.1, 0.5}) |

PoLAR's landing step runs inside the optimizer: train PoLAR and Phase PoLAR with `make_optimizer(params, lr, clip, landing=landing_modules(model))` from `phase_lora.train_utils`, where `params` is a list of the trainable parameters.

## Reproduce

```bash
uv sync --extra dev                  # exact library versions from uv.lock
source .venv/bin/activate
python -m pytest                     # CPU tests, under a minute
bash scripts/verify_baseline.sh      # retrains one stored LoRA run and compares, ~2 min on one GPU
bash scripts/reproduce.sh            # the full experiment, ~43 GPU-hours on one 16 GB GPU
python scripts/main_per_cell.py      # the blue and red marks of the main tables (after reproduce.sh)
python scripts/run_lr_study.py --phase all   # the learning-rate study, ~18 GPU-hours
python scripts/lr_study_analysis.py          # its statistics and figure
python scripts/run_gauntlet.py --phase all   # the tuned comparison; then --phase forgetting and gauntlet_analysis.py
python scripts/mmlu_0shot.py base runs/gauntlet/study/*_s1[2-6]_*.json && python scripts/mmlu_0shot.py --summary   # its MMLU change
```

LFM3-1.7B needs a newer transformers than the Qwen3 runs: build `.venv-lfm3` from `requirements-lfm3.txt` (commands at its top); the scripts pick it for the LFM3-1.7B runs.

`verify_baseline.sh` downloads the pinned data and the Qwen3 base models on its first run, retrains the stored LoRA run on SVAMP (Qwen3-0.6B, seed 1) and prints the stored and the new accuracy side by side: both 70.33, with 300/300 identical answers on an RTX 5080 Laptop GPU. `reproduce.sh` runs everything else (grid, main runs, scoring, forgetting, analysis) and resumes after a crash. The main experiment's forgetting numbers were measured on one NVIDIA H100 with `scripts/modal_forgetting.py`, the tuned comparison's on an RTX 5080 Laptop GPU with `scripts/forgetting.py`; `scripts/forgetting.py` measures them on any GPU, about 1.5 hours on a 16 GB laptop GPU. Every run's training record, per-item test scores and log are in `runs/`; the trained weights are not in git.

---

## PEFT benchmark

I also ran Phase LoRA and PoLAR on Hugging Face PEFT's own [MetaMathQA benchmark](https://github.com/huggingface/peft/tree/main/method_comparison/MetaMathQA): Llama-3.2-3B trained on MetaMathQA and tested on all 1319 GSM8K problems, on an NVIDIA L40S, the GPU of PEFT's official results. **Phase LoRA matched LoRA's best accuracy (51.7 vs 51.6) and forgot less than LoRA in all five settings.**

**Test accuracy** (higher is better):

| Setting | LoRA | Phase LoRA | PoLAR |
|---|:---:|:---:|:---:|
| Benchmark defaults (lr 1e-4, cosine, 5k steps, weight decay 0.1) | **46.2** | 45.3 | 38.1 |
| Defaults, weight decay 0 | **46.6** | 44.9 | 39.3 |
| lr 1e-3, plateau schedule, 10k steps, weight decay 0 | 44.1 | **50.3** | 48.1 |
| lr 1e-3, plateau schedule, 10k steps, weight decay 0.1 | 46.7 | **51.7** | 50.7 |
| lr 1e-3, plateau schedule, 10k steps, weight decay 0.5 | **51.6** | 48.7 | 44.3 |

**Forgetting**, the rise of the loss on Wikipedia text after training (lower is better):

| Setting | LoRA | Phase LoRA | PoLAR |
|---|:---:|:---:|:---:|
| Benchmark defaults | 0.051 | **0.044** | 0.057 |
| Defaults, weight decay 0 | 0.050 | **0.045** | 0.058 |
| lr 1e-3, plateau, 10k, weight decay 0 | 0.489 | 0.284 | **0.077** |
| lr 1e-3, plateau, 10k, weight decay 0.1 | 0.335 | 0.176 | **0.066** |
| lr 1e-3, plateau, 10k, weight decay 0.5 | 0.113 | 0.073 | **0.040** |

PEFT's official LoRA result at the defaults is 47.8 accuracy and 0.050 forgetting. Each cell is one run with one seed. The first two rows use the benchmark's own settings. **Plateau schedule:** a scheduler I added to the benchmark: a 10 % linear warmup, then the learning rate halves after two 250-step checks without a lower training loss; the same for every method. The settings after the first two rows were chosen while test results were visible.

```bash
git clone https://github.com/huggingface/peft && cd peft
git checkout 66a7c305bac9d7f8183b1f158280b77be971a3d4
git apply /path/to/Phase-LoRA/peft_benchmark/peft_methods.patch
pip install -e .
cd method_comparison/MetaMathQA
python run.py -v experiments/phase_lora/llama-3.2-3B-rank32
```

The patch adds `PhaseLoraConfig` and `PolarConfig` as regular PEFT methods (with tests), the plateau schedule and the experiment configs; PoLAR follows its [official code](https://github.com/kcc-lion/polar). Llama-3.2-3B is gated: accept its license on Hugging Face first. `modal_run.py` runs the same experiments on Modal L40S GPUs and expects a Modal volume `peft-bench-hf` holding the Llama-3.2-3B Hugging Face cache. Each folder in `peft_benchmark/results/` holds the result JSON, training log and exact-code record of one run.

---

## Experiment details

| | |
|---|---|
| **Models** | Qwen3-0.6B-Base, Qwen3-1.7B-Base, LFM3-1.7B-Base |
| **Tasks** | English→Setswana and English→Luganda (MAFAND-MT), SVAMP, ARC-Challenge |
| **Adapters** | rank 64 on `q_proj` and `v_proj` (LFM3-1.7B: its 11 attention layers); both adapters of a pair have the same parameter count |
| **Learning rate** | chosen per adapter, task and model from {3e-4, 1e-3, 3e-3, 1e-2} by the dev loss of a one-epoch run; LoRA and Phase LoRA picked the same rate in 11 of 12 settings |
| **Training** | Adam, cosine decay, 5 epochs, best-dev-loss checkpoint, 5 seeds |
| **Translation decoding** | greedy; a 4-gram may appear at most twice per reply |
| **Forgetting** | WikiText-103 test split (pinned revision, checksum), rows joined with blank lines, non-overlapping 2,048-token windows; mean next-token loss after fine-tuning minus the base model's |
| **Statistics** | per setup, scores standardized by the seed-to-seed SD; OLS with one effect per setup, HC3 errors, Holm correction; the Phase LoRA-vs-every-method comparison was added after the results |

Data and model revisions are pinned and checked by checksum (`data_manifest.json`, `scripts/prepare_models.py`).

**Scope.** With LFM3-1.7B the phase versions trail on translation (by 0.3–1.7 chrF++). The PoLAR pair is close. On the PEFT benchmark's default settings LoRA scores slightly higher (46.2 vs 45.3). The learning-rate study covers one model and two tasks; at its lowest rate Phase LoRA trails LoRA on SVAMP (71.8 vs 73.9); DeLoRA loses fewer points than Phase LoRA on SVAMP and more on ARC, and the average difference is not significant. Tuned, LoRA, DoRA and DeLoRA forget significantly less than Phase LoRA on WikiText.

## Repository layout

```
src/phase_lora/       the adapters: polar.py (Phase LoRA, Phase DoRA), stiefel.py (PoLAR, Phase PoLAR)
scripts/              data and model preparation, training, sweep, scoring, analysis, verify_baseline.sh
tests/                CPU tests
runs/                 every run's training record, test scores and log (runs/lr_study/, runs/gauntlet/: the two studies)
docs/                 the plan of the learning-rate study
peft_benchmark/       PEFT patch and MetaMathQA results
```

## Citation

```bibtex
@misc{ovalekar2026phaselora,
  title     = {Phase {LoRA}: Low-Rank Adapters in Polar Coordinates},
  author    = {Ovalekar, Vihaan},
  year      = {2026},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.24393045},
  url       = {https://doi.org/10.5281/zenodo.24393045}
}
```

## License

MIT for the code. The translation adapters are trained on MAFAND-MT (CC BY-NC 4.0), so they are for non-commercial use.
