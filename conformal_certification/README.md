# Conformal certification with costly Verifiers: offline and online experiments

Code behind the experiments section of the draft "Generation-Verification Gap" (Figures 1 and 2):
our offline procedure (Algorithm 1) and its online version (Algorithm 2), compared with AT (frozen),
Weaver and SSV (frozen) on GPQA, Qiskit QuantumKatas and MATH-500.
Everything runs on cached Generator outputs and Verifier scores already in `reports/`; nothing calls a model.
Outputs are in `reports/conformal_certification_20261130/`.

This folder is new; it does not change any existing file in the repository.

## Files

| Path | What it is |
| --- | --- |
| `run_ours.py` | Offline (Algorithm 1) and online (Algorithm 2). `RISK=fdr` (GPQA, Quantum Katas) or `RISK=fpr` (MATH-500). |
| `run_baselines.py` | AT (frozen), Weaver, SSV (frozen) on the same seeds, splits and per-call costs. |
| `common.py` | Shared helpers, unchanged from the earlier GPQA comparison script: binned likelihood tables, Benjamini–Hochberg on conformal p-values, the three baselines and their Cal selection rule. |
| `summarize.py` | Writes `summary.csv` (dataset × method × Generator × α; 300 rows). |
| `plot.py` | Writes `figures/risk_main.*` (Figure 1) and `figures/risk_by_generator.*` (Figure 2). PDFs are git-ignored here; PNGs are committed. |
| `checks/reproduce_check.py` | Reruns two replications per dataset and compares every number with the saved results. |
| `checks/conditional_fdr_check.py` | Exhaustive small-case check that BH on conformal p-values controls FDR conditionally on the pooled multiset (the property Theorem 1 uses when the cutoff depends on calibration and test tasks). |

## Data (already in this branch)

- GPQA: `reports/gpqa_online_20261110/rows` (445 questions × 10 samples × 3 Generators)
- Qiskit QuantumKatas: `reports/quantum_katas_online_20261109/rows` (322 tasks)
- MATH-500: `reports/math500_full_{gptoss,sonnet55,qwen3}_20261021`, `reports/math500_full_verification_20261021/signals.json`; per-call costs from `reports/math500_crossfit_20261021/analysis.json`

## Reproduce

From the repository root:

```bash
OUT=reports/conformal_certification_20261130
RISK=fdr python conformal_certification/run_ours.py gpqa $OUT/ours_gpqa.json 200 2
RISK=fdr python conformal_certification/run_ours.py qk   $OUT/ours_qk.json   200 2
RISK=fpr python conformal_certification/run_ours.py math $OUT/ours_math.json 200 2
RISK=fdr python conformal_certification/run_baselines.py gpqa $OUT/baselines_gpqa.json 200 2
RISK=fdr python conformal_certification/run_baselines.py qk   $OUT/baselines_qk.json   200 2
RISK=fpr python conformal_certification/run_baselines.py math $OUT/baselines_math.json 200 2
python conformal_certification/summarize.py && python conformal_certification/plot.py
```

Needs `numpy`, `scipy`, `matplotlib`. `run_ours.py` takes about 4 minutes per dataset on 2 cores, `run_baselines.py` about 15 seconds.
A fresh run also stores the online running curves (`run_fdp`, `run_cost`), about 90 MB per dataset; the committed JSON files leave them out.

## Protocol

- 200 replications per Generator, seed `9_000_000 + 100_000*g + r` (g = 0, 1, 2 for gpt-oss-120b, Claude Sonnet 5.5, Qwen3-235B).
- One output per question (GPQA: one of the ten at random); questions split into Fit 30% / Cal 40% / Test 30%.
- Verifiers (Mistral Small, Gemini Flash, Claude Haiku) queried from cheap to expensive; budget B = cost of the two cheapest per task.
- Confidence: b0 = clip(U, 0.01, 0.99); scores in 5 quantile bins; likelihood tables conditional on earlier bins and a tercile of U; shrinkage λ by 2-fold log loss on Fit.
- Routing: one-step value of information against a threshold averaged over 50 bootstrap predictions on Fit; the cutoff meets B on Cal ∪ Test.
- Offline certification: BH on conformal p-values (FDR) or class-conditional p-value ≤ α (FPR).
- Online: warm start from the offline run; a stream of 2000 tasks drawn with replacement from the non-Fit questions; γ = 0.05, η = 0.2·κ1/B.
- Baselines: rules fit on Fit, the working point chosen on Cal (most certified with Cal risk ≤ α and mean cost ≤ B).

## Results (mean of 3 Generators; `summary.csv` has every cell)

Realized risk / fraction certified at α = 0.05 and 0.10:

| Dataset (risk) | α | Offline | Online | AT | Weaver | SSV |
| --- | --- | --- | --- | --- | --- | --- |
| GPQA (FDR) | 0.05 | 0.034 / 0.30 | 0.036 / 0.28 | 0.047 / 0.09 | 0.063 / 0.12 | 0.008 / 0.02 |
| GPQA (FDR) | 0.10 | 0.088 / 0.61 | 0.099 / 0.61 | 0.078 / 0.34 | 0.094 / 0.29 | 0.067 / 0.34 |
| Quantum Katas (FDR) | 0.05 | 0.031 / 0.30 | 0.034 / 0.30 | 0.020 / 0.15 | 0.047 / 0.14 | 0.010 / 0.05 |
| Quantum Katas (FDR) | 0.10 | 0.079 / 0.53 | 0.088 / 0.54 | 0.044 / 0.33 | 0.093 / 0.33 | 0.044 / 0.24 |
| MATH-500 (FPR) | 0.05 | 0.001 / 0.00 | 0.033 / 0.09 | 0.000 / 0.00 | 0.058 / 0.09 | 0.087 / 0.14 |
| MATH-500 (FPR) | 0.10 | 0.009 / 0.04 | 0.070 / 0.16 | 0.000 / 0.00 | 0.106 / 0.13 | 0.146 / 0.20 |
