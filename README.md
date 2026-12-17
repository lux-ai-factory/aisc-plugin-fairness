# Fairness Awareness

Fairness Awareness evaluates ONNX classification models using per-group
classification metrics and disparities between groups. It uses
[aisc-plugin-interface](https://github.com/lux-ai-factory/aisc-plugin-interface).

## Inputs

| Input | Format | Required |
|---|---|---|
| `model` | ONNX classification model | Yes |
| `train-dataset` | CSV or Parquet | Yes |
| `test-dataset` | CSV or Parquet | Yes |
| `datashape` | AISC Data Shape component | Yes |

The test dataset supplies the rows used to score the model. Data Shape identifies
the target, model inputs in model-column order, an optional date column, and
categorical attributes to compare. Categories use their Data Shape
`category_mapping` labels when available. Mark a categorical attribute as
`ignore` to compare its groups without passing that column to the model.
Target labels should match the class indices in the model's probability output.

## Evaluate

```bash
uv sync
```

```python
from fairness_awareness import ClassificationFairnessPlugin

plugin = ClassificationFairnessPlugin()
plugin.set_input_content("model", model_bytes)
plugin.set_input_content("train-dataset", train_bytes)
plugin.set_input_content("test-dataset", test_bytes)
plugin.set_input_content("datashape", datashape_bytes)

measures = plugin.export_metrics(plugin.evaluate({}))
```

With a date column, set `frequency` (for example `7D`) and `window_size`
(for example `14 days`) to compare group scores and disparities over time.
The group and disparity line charts use the window start date.
The plugin scores and exports every complete window. With either setting empty,
it scores the full test dataset in one batch and shows bar charts. AISC versions
with facet support show a separate panel for each feature in the group charts.

Each group gets Accuracy, Precision, Recall, F1-Score, MCC, and Count.
Precision, Recall, and F1-Score are weighted, and MCC is scaled to `[0, 1]`.
The per-feature disparity metrics compare demographic parity, disparate impact,
accuracy, balanced accuracy, MCC, precision, F1, recall, specificity,
false-positive rate, and false-negative rate. For binary models, demographic
parity and disparate impact use the positive-class prediction rate. For
multiclass models, they use the worst class across groups. The legacy
single-group convention reports zero disparities when there is only one group.

The plugin exports group and disparity measures to AISC for the charts. AISC
applies its configured request size limit to measurement uploads.
Existing AISC registrations use the same
`fairness-awareness` package and `ClassificationFairnessPlugin` entry point.
Attach a Data Shape with the intended roles and label mappings before
running an evaluation with the updated plugin.

## Verify

```bash
uv run ruff check .
uv run ruff format --check .
uv run ty check .
uv run python -m pytest -q
```

Tests generate their ONNX model, datasets, Data Shape, and config fixtures under
`tests/files/`. Run `uv run python tests/generate_files.py` to regenerate them.
