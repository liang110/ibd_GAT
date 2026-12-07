# Study inputs, training and external scoring

Run commands from the repository root in an activated Python 3.10+ environment. Install input dependencies with `python -m pip install -e ".[input]"` and exact benchmark environment versions from [requirements-reproducibility.txt](../requirements-reproducibility.txt).

## 1. Prepare public inputs

Place the public HMP2 (`taxonomic_profiles_3.tsv.gz`, `hmp2_metadata_2018-08-20.csv`, optional `dysbiosis_scores.tsv`) and Franzosa (`41564_2018_306_MOESM6_ESM.xlsx`, sheet `dataset_s4`) files in `provider_files/` (checksums in [configs/data_catalog.json](../configs/data_catalog.json)):

```bash
python scripts/prepare_published_profiles.py --input-dir provider_files --output-dir prepared
```

## 2. Fit all five classifiers on identical 80% source splits

```bash
python -m pip install -e ".[model]"
python scripts/run_gatv2_transfer.py --contract-dir prepared/contract --prepared-dir prepared --output-dir run_primary --topology spearman --n-splits 10
python scripts/run_benchmark_suite.py --contract-dir prepared/contract --legacy-root provider_files --predictions-gz results/predictions/external_predictions_5models.csv.gz --output-dir run_benchmark_suite --workers 8
```

## 3. Reproduce synthetic truth controls, decompositions and figures

```bash
python scripts/run_decomposition_validation.py --verify
python scripts/generate_all_figures.py
```

## 4. Score or decompose custom classifier predictions

Supply a CSV or `.csv.gz` with columns `direction,split,model,sample_id,participant_id,outcome,probability` (optional `origin`) to `scripts/score_predictions.py` or `scripts/decompose_predictions.py`:

```bash
python scripts/score_predictions.py --predictions external_preds.csv --target-manifest targets.csv --candidate model_a --references model_b --expected-fits 10 --n-bootstrap 5000 --output scores.csv
python scripts/decompose_predictions.py --predictions external_preds.csv --direction HMP2_to_Franzosa --candidate model_a --reference model_b --mode auroc --bootstrap-draws 5000
```

All 24 manuscript and supplementary displays are mapped in [results/display_sources.csv](../results/display_sources.csv) and verified by [repro/README.md](../repro/README.md).
