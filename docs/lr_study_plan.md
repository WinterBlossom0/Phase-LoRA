# Learning-rate study: plan

Written on 2026-12-13, before the first training run of the study. The analysis in
`scripts/lr_study_analysis.py` follows this plan. A change after the first run is listed at the end, with its date.

## Question

Is Phase LoRA more robust to the choice of learning rate than LoRA?

"Robust" means: over a fixed window of six learning rates, the test score stays closer to the method's own best.

Origin: an exploratory look at the grid search of the main experiment. There, at learning rate 0.01, LoRA often
broke down while Phase LoRA kept training, and at 3e-4 Phase LoRA learned more slowly. Qwen3-1.7B-Base with SVAMP
and ARC-Challenge is where that contrast was largest in the grid (SVAMP at 0.01: development loss 1.70 for LoRA,
0.18 for Phase LoRA; ARC-Challenge at 3e-3: 0.71 and 0.28). Claims are limited to this model and these tasks.

## Design

| Item | Value |
|---|---|
| Model | Qwen3-1.7B-Base |
| Tasks | SVAMP, ARC-Challenge (same splits, prompts and scoring as the main experiment) |
| Methods | LoRA (PEFT), Phase LoRA |
| Learning rates | 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2 |
| Seeds | 6, 7, 8, 9, 10 at every learning rate (fresh: seeds 1-5 would repeat main runs exactly) |
| Everything else | as in the main experiment: rank 64, alpha 64, query and value projections, Adam, no weight decay, cosine decay, gradient clipping at 1.0, batches of at most 3,072 tokens, 5 epochs, development loss twice per epoch |

120 training runs. Code: `scripts/run_lr_study.py`. Results: `runs/lr_study/`.

Each run saves two sets of weights and gets two test scores:

- **best-dev**: the weights with the lowest development loss, as in the main experiment;
- **final**: the weights where training ended (for a run that diverged: the weights whose training loss was not finite; they are scored as they are).
  Weights that hold NaN produce fixed scores: 22.7 on ARC-Challenge (the answer is always the first option, "A")
  and 0 on SVAMP.

Reason for the final score: when a run never improves on the untrained model's development loss, its best-dev
weights are the untrained start. On ARC-Challenge the untrained Qwen3-1.7B-Base scores 80.1, the level of a trained
adapter, so the best-dev score would hide a run that broke down. The final score shows it. On ARC-Challenge the
final score also includes overfitting after the best epoch; it is not only a measure of breakdown.

## Primary analysis

**Robustness (H1).** For each method m and task d, let F(m, d, r) be the mean final test score over the five seeds
at learning rate r. The regret is

    R(m, d) = mean over the 6 rates r of [ max over r' of F(m, d, r') - F(m, d, r) ]

in accuracy points: the mean distance below the method's own best rate. The test statistic is

    D = mean over the 2 tasks of [ R(LoRA, d) - R(Phase LoRA, d) ]

D > 0 means Phase LoRA is more robust.

- p-value: permutation test, two-sided, 10,000 permutations. In each permutation, for every task, rate and seed,
  the method labels of the LoRA run and the Phase LoRA run (same seed, same data order) are swapped with
  probability 1/2; D is recomputed.
- 95% confidence interval: bootstrap, 10,000 draws; in every cell (method, task, rate) the five seeds are
  resampled with replacement. With five seeds the interval is approximate; the permutation p decides.
- Random generator seed 0 for both.
- Significance level 0.05.

**Tuned comparison (H2).** Each seed tunes its own learning rate: for each method, task and seed, the learning rate
with the lowest best development loss among the six (a diverged run counts as infinite loss) is selected, and that
run's best-dev test score is the result. This gives five scores per method and task. Per task: Welch's t-test,
Phase LoRA against LoRA, Holm correction over the 2 tasks. With five seeds per method, H2 detects differences
of about 3 points; a non-significant result is reported as a difference with its interval, not as equality.
H1 and H2 are two separate tests, each at level 0.05.

## Reading H1 (fixed before the runs)

A method whose usable rates sit higher also gets a lower regret in this window, without being wider: above the
best rate runs break down (score near the floor), below it they only learn slowly. So R splits into two parts that
add up to R: R_below sums the distances at the rates below the method's best rate, R_above at the rates above it
(both divided by 6). D_below and D_above are formed like D. Each gets a permutation p and an interval as above.

- **"Phase LoRA tolerates a wider range of learning rates"** only if H1 is significant with D > 0 and D_below
  is not significantly negative.
- If D > 0 is significant but D_below is significantly negative: "Phase LoRA tolerates higher learning rates;
  its usable range sits higher", not "wider".
- If D is not significant: no robustness claim. No secondary analysis can turn this into one.
- D per task, each with its own permutation p, is always reported. If the two tasks' D have opposite signs,
  both are reported and the average is not called a general result.
- The share of D from each rate is reported (the shares add up to D), so a result carried by one rate is visible.
- If D with final scores and D with best-dev scores disagree in sign, both are reported; the final-score D stays
  primary.
- H2 is reported as it comes, also where it differs from the main experiment.

## Secondary analyses (descriptive; only item 3 is corrected)

1. R and D with best-dev test scores instead of final scores. D cross-fitted: for each held-out seed the best
   rate is chosen on the other four seeds (this removes the upward bias of taking the maximum of noisy means).
2. Width of the good zone: the number of the 6 rates whose mean final score is within 2 points of the method's best.
3. Per rate and task: final-score difference Phase LoRA minus LoRA, Welch's t-test (12 tests, Holm-corrected).
4. Development-loss curves: best and final development loss per cell.
5. Failure counts per cell: diverged runs; runs that broke down (final development loss above the untrained
   development loss, or diverged); runs that never improved on the untrained development loss.
6. The learning rates that the seeds selected in H2.

## Exclusions

None. Every run of the design is analysed, including diverged runs.

- A run that crashes twice (not a divergence) is reported by name; its seed then counts as incomplete.
- Time limit (6 hours of compute): runs go seed by seed. If the limit stops the study, every analysis uses the
  complete seeds only (all 24 runs of a seed trained and scored), and the report says how many seeds that is.

## Changes after the first run

On 2026-12-13, before any run of the design (seeds 6-10), after a pilot and an independent code and methods review:

- Pilot: 8 runs (seed 1; learning rates 1e-3 and 3e-2; both methods and tasks), trained and scored to test the
  code. Kept apart in `runs/lr_study/pilot/` and not part of any analysis. Their test scores were not looked at.
  Seen while checking: none diverged; on SVAMP at 3e-2 neither method improved on the untrained development loss.
  The pilot reproduced the main run (LoRA, 1e-3, SVAMP, seed 1) bit for bit.
- Seeds changed from 1-5 to 6-10: seeds 1-5 would repeat main runs exactly at 1e-3, and seed 1 shares its start
  and data order with the grid search that suggested the study.
- Added: the section "Reading H1" (below/above split, per-task D, shares per rate, rules for mixed results),
  the cross-fitted D, the breakdown count, the floor scores of NaN weights (checked on NaN copies of two pilot
  runs: 22.7 and 0), the rules for crashed runs and the time limit, and the origin and scope of the question.
- Code: an untestable comparison (both samples constant and unequal) gets p = NaN and stays out of the Holm
  correction; the final development loss of a diverged run is infinite; score_test.py refuses runs outside its
  runs directory; the launcher honours a stop signal between scoring passes.

The plan and the code as they stood at the start of the runs are copied, with SHA-256 hashes, to
`runs/lr_study/frozen/`.

## Addition after the results (2026-12-15)

DoRA and PoLAR were added after the LoRA and Phase LoRA results above were known. Same design: Qwen3-1.7B, SVAMP
and ARC, the same six learning rates, seeds 6–10, rank 64, alpha = rank, every other setting as above. PoLAR's
landing weight is fixed at λ = 5e-3, the value its authors use for language models (arXiv 2506.03133, appendix
G.1 and F.5, and their official run scripts); only the learning rate varies. The planned tests above keep using
only the LoRA and Phase LoRA runs. The new methods get the same statistic D with each as the baseline in place of
LoRA (permutation p, bootstrap interval), Holm-corrected over the added methods; these are secondary results.

Riemannian LoRA was added after the DoRA and PoLAR results, in the same way: PEFT's LoRA with the Riemannian
preconditioner, its damping fixed at δ = 1e-6, the value its authors state for their language-generation runs
(arXiv 2402.02347, appendix E.1.1) and the default of the scaled AdamW in their official code.

LoRA+ was added after the Riemannian LoRA runs, in the same way: PEFT's LoRA with B's learning rate 8 times A's.
The ratio 8 is the LoRA+ paper's value for LoRA's own start, B = 0: "of order 2^2-2^3" (arXiv 2402.12354, section
5.3), and its best Llama-7b ratio with that start (figure 18b). As in the paper and its code, the study's learning
rate is A's rate.

Phase LoRA Dual was added after the LoRA+ runs, in the same way: Phase LoRA with the phase angles at their own
learning rate, fixed at 90° per unit of rate (π/2 in radians, the unit of the angles) at every swept rate. The
study's learning rate is the rate of the lengths.

DeLoRA was added after the Phase LoRA Dual runs, in the same way: PEFT's DeLoRA, written by its first author
(PEFT pull request 2780), with its start bound λ = 15, the default of that code and the value of its first author's
MetaMathQA benchmark setting; λ trains at the study's learning rate, as in that setting. DeLoRA has no alpha.

Chosen after all results, for the README's table: the per-rate test above (Welch, final weights, Holm over the 12
cells) with each added method in LoRA's place.
