# Fairness Awareness

A Python plugin for ML model fairness evaluation for classification. Built on the [aisc-plugin-interface](https://github.com/lux-ai-factory/aisc-plugin-interface) framework.

## Features

- **Classification Fairness**: Compares model performance across different selected categories of specified interest feature
- **Multiple input formats**: CSV and Parquet datasets, ONNX models

![Example Results](./media/example-results.png)

## Installation

```bash
uv sync
```

## Development

### Project Structure

```
src/fairness_awareness/
├── __init__.py                    # Public exports
├── model_input_provider.py        # ONNX model wrapper
├── utils.py                       # Shared utilities
└── classification/
    ├── config_form.py             # Pydantic config + UI schema
    ├── base_plugin.py             # Abstract base class
    └── plugin.py                  # ClassificationFairnessPlugin
```

### Use

The feature list comes from a project **datashape** component, bound to the
plugin's `datashape` input (ADR 0009). The project derives it once from the
dataset (Project Settings → AI System → *DataShape (from dataset)*); the plugin
no longer derives it from the uploaded dataset.

Feature checks operate on the datashape's semantic types and per-feature roles:
- The target is the datashape feature whose role is `target`; it must be numeric.
  Only classification is supported.
- The date is the datashape feature whose role is `date`; it is optional and must
  have semantic type `datetime`.
- Input features cannot be `datetime`.

Target and date are no longer plugin configuration fields; mark them in the
project's AI System settings (the per-feature `Role` dropdown).
