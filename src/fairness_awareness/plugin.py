from collections.abc import Iterable
from typing import cast

from aisc_plugin_interface import (
    BaseEvaluationPlugin,
    ChartType,
    InputType,
    MetricVisualization,
    PluginFeatureFlags,
    evaluation_input,
)

from .config import ConfigForm
from .input_providers.dataframe_provider import DataFrameProvider
from .input_providers.onnx_provider import OnnxInputProvider
from .utils import (
    DISPARITY_METRIC_NAMES,
    PER_GROUP_METRICS,
    DateWindow,
    EvaluationOutput,
    add_metrics,
    evaluate_windows,
    predict_classes,
    prepare_windows,
    read_datashape,
)


@add_metrics
@evaluation_input(
    name="datashape",
    label="Data Shape",
    input_type=InputType.DATASHAPE,
    required=True,
)
@evaluation_input(
    name="test-dataset",
    label="Test Dataset",
    input_provider_class=DataFrameProvider,
    input_type=InputType.DATASET,
    required=True,
)
@evaluation_input(
    name="train-dataset",
    label="Train Dataset",
    input_provider_class=DataFrameProvider,
    input_type=InputType.DATASET,
    required=True,
)
@evaluation_input(
    name="model",
    label="Model",
    input_provider_class=OnnxInputProvider,
    input_type=InputType.MODEL,
    required=True,
)
class ClassificationFairnessPlugin(BaseEvaluationPlugin[ConfigForm]):
    plugin_name = "Classification Fairness"
    ui_icon = "balance"

    description = (
        "Evaluates the fairness of a trained ONNX classification model by measuring "
        "per-group classification metrics against sensitive attributes.\n\n"
        "**Configuration:**\n\n"
        "- **Frequency** — data frequency of batch starts for time-series analysis "
        "(e.g. `30D`, `1M`). Leave empty to evaluate the whole test set at once.\n"
        "- **Window Size** — duration of each analysis window (e.g. `90 days`); "
        "together with Frequency this splits the evaluation into sliding time windows.\n\n"
        "**Try it:** upload train/test datasets and an ONNX model, and attach the "
        "project's **Data Shape**.  The sensitive-attribute columns (categorical "
        "features) are parsed from the data shape, and group labels are read from "
        "its category mapping."
    )

    @property
    def feature_flags(self) -> PluginFeatureFlags:
        return PluginFeatureFlags(show_dimensions_visualisation=True)

    @classmethod
    def metric_names(cls) -> list[str]:
        return [*PER_GROUP_METRICS, *DISPARITY_METRIC_NAMES]

    def evaluate(self, config_data: dict) -> EvaluationOutput:
        config = self.validate_config_form_data(config_data)
        target, date_column, model_features, sensitive_features = read_datashape(
            self.get_input_data("datashape")
        )

        if self.get_input_data("train-dataset") is None:
            raise ValueError("The Train Dataset input is required for evaluation.")
        dataset = self.get_input_data("test-dataset")
        if dataset is None:
            raise ValueError("The Test Dataset input is required for evaluation.")
        session = self.get_input_data("model")
        if session is None:
            raise ValueError("The Model input is required for evaluation.")

        windows = prepare_windows(dataset, date_column, config)
        y_true, y_pred, n_classes = predict_classes(session, dataset, model_features, target)
        progress_windows = cast(
            Iterable[DateWindow],
            self.progress_bar(windows, desc="Fairness metrics"),
        )
        return evaluate_windows(
            dataset, y_true, y_pred, n_classes, sensitive_features, progress_windows
        )

    def get_metric_visualizations(self, config_data: dict) -> list[MetricVisualization]:
        windowed = bool(config_data.get("frequency") and config_data.get("window_size"))
        chart_type = ChartType.LINE if windowed else ChartType.BARS
        description = "Each point marks the start of an analysis window." if windowed else None
        display_titles = {
            "disparity_f1": "F1-Score",
            "disparity_mcc": "MCC",
            "disparity_fnr": "FNR",
            "disparity_fpr": "FPR",
        }
        group_layout = (
            {"facet_by_dimension": ["feature"]}
            if "facet_by_dimension" in MetricVisualization.model_fields
            else {"group_by_dimensions": ["feature"]}
        )
        return [
            MetricVisualization.model_validate(
                dict(
                    chart_type=chart_type,
                    title=f"Fairness by Group - {name}",
                    description=description,
                    metrics=[name],
                    metric_label_dimension="group",
                    **group_layout,
                )
            )
            for name in PER_GROUP_METRICS
        ] + [
            MetricVisualization(
                chart_type=chart_type,
                title="Disparity "
                + display_titles.get(
                    name, name.removeprefix("disparity_").replace("_", " ").title()
                ),
                description=description,
                metrics=[name],
                metric_label_dimension="feature",
            )
            for name in DISPARITY_METRIC_NAMES
        ]
