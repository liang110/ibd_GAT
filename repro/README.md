# Verify study results

Run from the repository root:

```bash
python repro/audits/validate_manuscript_index.py --root .
python -m pytest -q
```

[results/display_sources.csv](../results/display_sources.csv) maps all 24 manuscript and supplementary displays (Figures 1–6, Tables 1–4, Supplementary Tables S1–S11 and Supplementary Figures S1–S3). The audit verifies the 92,300-row unified 80%-split prediction table, cross-table zero-drift alignment, all 10 pairwise AUROC and Brier decompositions, 140 graph inputs (85,995 directed edges) and known-truth synthetic controls.
