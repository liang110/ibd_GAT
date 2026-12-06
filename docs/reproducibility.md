# Study inputs, training and external scoring

Run commands from the repository root in an activated Python 3.10+ environment. Install the package with `python -m pip install -e ".[input]"` to read the provider files. Exact pinned package versions from our Linux benchmark environment are listed in [requirements-reproducibility.txt](../requirements-reproducibility.txt).

## Prepare the public inputs

Download these files to a local directory named `provider_files`. The release catalogue records the expected filenames and SHA-256 fingerprints in [configs/data_catalog.json](../configs/data_catalog.json).

| Filename | Provider and contents |
| --- | --- |
| `taxonomic_profiles_3.tsv.gz` | HMP2 merged metagenomic taxonomic profiles. [IBDMDB release, 4 May 2018](https://g-227ca.190ebd.75bc.data.globus.org/ibdmdb/products/HMP2/MGX/2018-05-04/taxonomic_profiles_3.tsv.gz) |
| `hmp2_metadata_2018-08-20.csv` | Assay, sample, participant, visit, diagnosis, medication and read depth. [IBDMDB metadata, 20 August 2018](https://g-227ca.190ebd.75bc.data.globus.org/ibdmdb/metadata/hmp2_metadata_2018-08-20.csv) |
| `41564_2018_306_MOESM6_ESM.xlsx` | Species abundances, medication covariates and diagnosis for PRISM discovery and Netherlands validation, sheet `dataset_s4`. [Franzosa et al., Supplementary Dataset 4](https://www.nature.com/articles/s41564-018-0306-4#Sec35) |
| `dysbiosis_scores.tsv` (optional) | Included sample IDs for the read-depth sensitivity analysis. [Published HMP2 scores](https://forum.biobakery.org/uploads/short-url/umwfR0kDJ6s5RXHwtIMgLaOEoOI.tsv) |

```bash
python scripts/prepare_published_profiles.py --input-dir provider_files --output-dir prepared
```

Choose a new output directory. The importer writes the sample manifests and abundance matrices and checks their sample-keyed values against the ordered 126-taxon panel. HMP2 contributes 1,626 eligible profiles from 130 participants after exclusion of 12 profiles with zero mass over the shared species. Franzosa contributes one profile per participant from 155 PRISM discovery participants and 65 Netherlands validation participants. To verify the 1,595 published depth-qualified IDs, add `--published-dysbiosis-ids provider_files/dysbiosis_scores.tsv`.

## Fit the source models and unified sensitivity suites

Install PyTorch, PyTorch Geometric and XGBoost (`torch==2.6.0`, `torch-geometric==2.6.1` and `xgboost==2.1.4` in [requirements-reproducibility.txt](../requirements-reproducibility.txt)).

```bash
python -m pip install -e ".[model]"
python scripts/run_no_prior_gat_transfer.py --contract-dir prepared/contract --prepared-dir prepared --output-dir run_primary --topology spearman --n-splits 10
python scripts/run_v7_unified_suite.py --provider-dir provider_files --prepared-dir prepared --output-dir run_v7_unified --workers 28
```

`run_no_prior_gat_transfer.py` fits primary minibatch GATv2, elastic net and random forest across ten participant-grouped source splits (also supporting `--topology shuffled` degree-preserving double-edge swaps and `--topology identity` self-loop graphs). `run_v7_unified_suite.py` reproduces the 92,300-row primary ledger alongside unified 80%-split XGBoost, unweighted EN/RF, 20%-validation Platt slope and `StratifiedGroupKFold` diagnostics, scalar versus `+8D` taxon-embedding minibatch topology interventions, HMP2 single-baseline-visit (`160` vs `1,600` updates) and Franzosa `270`-epoch (`1,620` updates) controls, 75-row unmapped Franzosa taxonomic audits, `136`-species homotypic-synonym and dual-cohort `eta_i >= 50%` retraining, medication/antibiotic-free sensitivity, and cross-cohort graph Jaccard overlap. [Training configurations](../repro/audits/training_configuration.json) · [Topology settings](../results/topology/training.json)

## Reproduce synthetic known-truth validation and manuscript figures

```bash
python scripts/run_decomposition_validation.py --verify
python scripts/plot_target_decisions.py --root . --output-dir figures
python scripts/generate_all_figures.py
```

## Score and decompose external predictions

De-identified real-study external predictions across all five classifiers (`no_prior_gat`, `elastic_net`, `random_forest`, `capacity_matched_no_message_passing` and `xgboost`) are provided in `results/predictions/external_predictions_5models.csv.gz` (92,300 rows) for direct verification without retraining (accepting both `HMP2_to_Franzosa` / `Franzosa_to_HMP2` and `HMP2_to_PRISM` / `PRISM_to_HMP2`):

```bash
python scripts/decompose_predictions.py --predictions results/predictions/external_predictions_5models.csv.gz --direction HMP2_to_Franzosa --candidate no_prior_gat --reference random_forest --mode auroc --bootstrap-draws 5000
python scripts/decompose_predictions.py --predictions results/predictions/external_predictions_5models.csv.gz --direction Franzosa_to_HMP2 --candidate no_prior_gat --reference random_forest --mode brier --bootstrap-draws 5000
python scripts/score_fixed_predictions.py --predictions run_primary/paired_predictions.csv --prepared-dir prepared --candidate no_prior_gat --references random_forest elastic_net --expected-fits 10 --n-bootstrap 5000 --output external_scores.csv
```

For an additional classifier, supply its CSV or `.csv.gz` after `--predictions` alongside the other model files (one row per direction, fit, classifier and target record).

| Input | Required columns |
| --- | --- |
| Predictions | `direction,split,model,sample_id,participant_id,outcome,probability` (optional `origin`) |
| Target manifest (`--target-manifest`, alternative to `--prepared-dir`) | `direction,sample_id,participant_id,outcome,origin` |

Code `outcome` as `0` or `1` and supply predicted probability for class `1`. All compared models must cover the identical target panel in every split. Leave `origin` blank for targets without recruitment strata. `score_fixed_predictions.py` computes AUROC, average precision, Brier score and paired contrasts with shared target-participant cluster bootstrap intervals. `decompose_predictions.py` computes exact recruitment-pair AUROC attribution (Eqs. 11–12) and two-stage longitudinal Brier decomposition (Eqs. 13a–14b) with optional `--bootstrap-draws` paired target-participant confidence intervals.

To evaluate HMP2 read-depth inclusion and equal-collection weighting sensitivity:

```bash
python scripts/score_hmp2_collection_sensitivity.py --predictions run_primary/paired_predictions.csv --metadata provider_files/hmp2_metadata_2018-08-20.csv --published-scores provider_files/dysbiosis_scores.tsv --output hmp2_sensitivity.csv
```

All packaged tables, figure source files and verification commands are indexed in [results/display_sources.csv](../results/display_sources.csv) and [repro/README.md](../repro/README.md).
