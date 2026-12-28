# Experiment {{experiment_name}}

## What this experiment tests

State the one hypothesis in a sentence: *"CatBoost with ordinal weights beats the
baseline on macro F1."* One experiment = one method tested, not one training run.

## What makes it different from the other experiments

| Compared with | Difference |
|---|---|
| `experiments/<other>` | what this one changes (model, features, weights, split, technique) |

This section is mandatory. An experiment that cannot name its difference from
the others is a duplicate, not an experiment.

## Data

- Sources: `<ref or file>` for train, valid, test.
- Split: explicit sources, or `method: random` with `test_size=<x>`,
  `stratify=<col>`, `group=<col>`, `key=<col>`.
- Rows: train `<n>`, valid `<n>`, test `<n>`.
- Target: `<column>`. Classes: `<labels>`.

## Method

- Entry point: `src/<script>.py` or `experiments/<name>/<script>.py`.
- Model and technique: `<family>`, `<loss>`, `<class weights>`,
  `<regularization>`, `<thresholds>`, `<calibration>`, `<conformal>`.
- What is optimised: `<primary metric>` on `<split>`.

## Result (test only)

| Metric | Test |
|---|---|
| accuracy | `<value>` |
| balanced accuracy | `<value>` |
| macro F1 | `<value>` |
| QWK | `<value>` |
| within-1 accuracy | `<value>` |

The numbers come from `kalibrium run report <run> --split test`. Never quote a
train or validation number as the result.

## Figures

`graphs/test/confusion_pair.png`, `graphs/test/reliability.png`,
`graphs/test/conformal_coverage_*.png`.

## Reproduce

```bash
kalibrium split show experiments/{{experiment_name}}/config.yaml
python src/<script>.py --config experiments/{{experiment_name}}/config.yaml \
  --experiment {{experiment_name}}
kalibrium run report <run> --split test
```
