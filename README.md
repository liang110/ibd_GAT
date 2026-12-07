# A target-specific framework for benchmarking microbiome classifiers across heterogeneous inflammatory bowel disease cohorts

This repository accompanies the *Briefings in Bioinformatics* Problem Solving Protocol for target-specific cross-cohort microbiome benchmarking. It harmonizes shared species profiles across heterogeneous inflammatory bowel disease (IBD) cohorts, fits all five classifiers strictly on identical 80% participant-grouped source splits, evaluates external predictions under an explicit five-tuple specification $\theta=(P,u,w,\rho,\mathcal{M})$ with paired target-participant cluster bootstrapping, and implements two closed-form attribution identities (origin-pair AUROC decomposition and two-stage longitudinal Brier decomposition) across all $\binom{5}{2}=10$ model pairs.

## Level 1: Quick start (toy example)

Run from the repository root in Python 3.10+ (`python -m pip install -e .`). The toy dataset evaluates two classifiers across two splits on 12 records from eight participants spanning two recruitment origins (`clinic_a`, `clinic_b`):

```bash
python scripts/score_predictions.py --predictions examples/external_predictions/predictions.csv --target-manifest examples/external_predictions/targets.csv --candidate procedure_a --references procedure_b --expected-fits 2 --n-bootstrap 5000 --seed 73 --output toy_scores.csv
python examples/external_predictions/check_output.py toy_scores.csv
python scripts/decompose_predictions.py --predictions examples/external_predictions/predictions.csv --target-manifest examples/external_predictions/targets.csv --candidate procedure_a --reference procedure_b --mode both
```

## Level 2: Reproduce real-study decompositions and synthetic truth tests directly

De-identified sample-level external predictions across all five classifiers (`gatv2`, `elastic_net`, `random_forest`, `mlp`, `xgboost`), both transfer directions (`HMP2_to_Franzosa`, `Franzosa_to_HMP2`) and ten identical 80% participant-grouped source splits (92,300 rows) are packaged in `results/predictions/external_predictions_5models.csv.gz`:

```bash
python scripts/decompose_predictions.py --predictions results/predictions/external_predictions_5models.csv.gz --direction HMP2_to_Franzosa --candidate gatv2 --reference random_forest --mode auroc --bootstrap-draws 5000
python scripts/decompose_predictions.py --predictions results/predictions/external_predictions_5models.csv.gz --direction Franzosa_to_HMP2 --candidate gatv2 --reference random_forest --mode brier --bootstrap-draws 5000
python scripts/run_decomposition_validation.py --verify
```

## Level 3–4: Full verification suite, tables and figures

```bash
python scripts/show_target_decisions.py
python repro/audits/validate_manuscript_index.py --root .
python -m pytest -q
```

See [docs/reproducibility.md](docs/reproducibility.md) for downloading public HMP2 and Franzosa releases, regenerating all vector figures (`scripts/generate_all_figures.py`), and scoring custom classifier predictions. All 24 manuscript and supplementary displays are indexed in [results/display_sources.csv](results/display_sources.csv).

## License

Released under the [MIT License](LICENSE). Machine-readable citation metadata are provided in [CITATION.cff](CITATION.cff).
