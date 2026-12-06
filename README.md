# A target-specific framework for benchmarking microbiome classifiers across heterogeneous inflammatory bowel disease cohorts

This repository accompanies the *Briefings in Bioinformatics* Problem Solving Protocol for target-specific cross-cohort microbiome benchmarking. It harmonizes shared species profiles across heterogeneous inflammatory bowel disease (IBD) cohorts, fits source-only classifiers under participant-grouped splitting, compares external predictions under an explicit five-tuple evaluation specification $\theta=(P,u,w,\rho,M)$ using shared target-participant cluster bootstrapping, and implements two closed-form attribution identities (recruitment-origin pair AUROC decomposition and two-stage longitudinal Brier decomposition) with paired bootstrap confidence intervals.

## Quick start

Run these commands from the repository root with Python 3.10 or later. The toy example uses two classifiers evaluated across two splits on 12 records from eight participants spanning two recruitment origins (`clinic_a`, `clinic_b`).

```bash
python -m pip install -e .
python scripts/score_fixed_predictions.py --predictions examples/fixed_predictions/predictions.csv --target-manifest examples/fixed_predictions/targets.csv --candidate procedure_a --references procedure_b --expected-fits 2 --n-bootstrap 5000 --seed 73 --output toy_scores.csv
python examples/fixed_predictions/check_output.py toy_scores.csv
python scripts/decompose_predictions.py --predictions examples/fixed_predictions/predictions.csv --target-manifest examples/fixed_predictions/targets.csv --candidate procedure_a --reference procedure_b --mode both
```

Specify a new file path for `--output`. `check_output.py` verifies all 18 paired target comparisons against expected values, and `decompose_predictions.py` partitions the pooled AUROC margin by recruitment origin pair and decomposes longitudinal Brier score shifts across record weighting, participant weighting and probability aggregation:

```text
AUROC decomposition (procedure_a - procedure_b): delta_pooled=-0.180556, delta_within=-0.180556, within_contrib=-0.090278, cross_contrib=-0.090278
Brier decomposition (procedure_a - procedure_b): stage_A=+0.037988, stage_B=+0.023397 (shift=-0.014591), stage_C=+0.017845 (shift=-0.005552)
```

## Reproduce real-study decompositions and synthetic truth tests directly

De-identified sample-level external predictions across all five evaluated classifiers, both transfer directions and ten source splits (92,300 rows) are packaged in `results/predictions/external_predictions_5models.csv.gz` so all manuscript decompositions and 5,000-draw conditional 95% intervals can be reproduced directly without model retraining (both `HMP2_to_Franzosa` / `Franzosa_to_HMP2` and `HMP2_to_PRISM` / `PRISM_to_HMP2` direction names are accepted):

```bash
python scripts/decompose_predictions.py --predictions results/predictions/external_predictions_5models.csv.gz --direction HMP2_to_Franzosa --candidate no_prior_gat --reference random_forest --mode auroc --bootstrap-draws 5000
python scripts/decompose_predictions.py --predictions results/predictions/external_predictions_5models.csv.gz --direction Franzosa_to_HMP2 --candidate no_prior_gat --reference random_forest --mode brier --bootstrap-draws 5000
python scripts/run_decomposition_validation.py --verify
```

## Reproduce full study tables, figures or evaluate custom predictions

The [reproducibility guide](docs/reproducibility.md) documents downloading the public HMP2 and Franzosa releases, harmonizing the 126 shared candidate species, running the cross-cohort benchmark and sensitivity suite (`scripts/run_benchmark_suite.py`), regenerating all vector figures (`scripts/generate_all_figures.py` and `scripts/plot_target_decisions.py`), and running the target scorer or closed-form decomposition CLI on your own external predictions.

To inspect the ten primary GATv2 versus random forest target comparisons (Table 4) and run the full verification and unit-test suite:

```bash
python scripts/show_target_decisions.py
python scripts/decompose_predictions.py --self-test
python scripts/run_decomposition_validation.py --verify
python repro/audits/validate_current_manuscript_index.py --root .
python -m pytest -q
```

All manuscript and supplementary display mappings are recorded in [results/display_sources.csv](results/display_sources.csv) and [repro/README.md](repro/README.md).

## Citation & License

Released under the [MIT License](LICENSE). Please cite the accompanying manuscript when using this software or benchmark results; machine-readable metadata are provided in [CITATION.cff](CITATION.cff).
