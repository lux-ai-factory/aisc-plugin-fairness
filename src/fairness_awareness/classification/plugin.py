from aisc_plugin_interface import metric, Measure, MetricVisualization, ChartType

from .base_plugin import BaseClassificationFairnessPlugin
from ..model_input_provider import OnnxModelSession
from ..utils import check_features


class ClassificationFairnessPlugin(BaseClassificationFairnessPlugin):
    """Classification Fairness plugin."""

    plugin_name = "Classification Fairness"
    ui_icon = "balance"

    description = """
    Checks whether a classifier performs evenly across groups. For every feature it
    splits the test rows into groups (the distinct values of a categorical feature,
    or quartile bins of a numeric one) and reports **Accuracy**, **F1**,
    **Precision**, **Recall** and **MCC** per group, against the same metrics for
    the whole (baseline) set.

    ## What you need

    | Slot | Bind an AI component |
    | --- | --- |
    | `model` | A **Model** component, ONNX file (the `onnx` adapter yields an `onnx-session`). |
    | `test-dataset` | A **Dataset** component with labelled test rows (table adapter, e.g. `csv`). |
    | `datashape` | The project's **Data Shape**, derived from a dataset; mark each feature's **Role** and **Type** in AI System settings. |

    ## Set up

    1. Under *Project settings → AI System*, add the **Model** (ONNX file) and
       **Dataset** (format `csv`) components, plus a **Data Shape** derived from the
       dataset.
    2. In the Data Shape, set each feature's **Role** (`feature`, `target`, `date`,
       `ignore`) and **Type**. Mark exactly one **target** role; a **date** role is
       optional.
    3. No project settings or secrets are required under *Settings → Configuration
       data*.
    4. Start the evaluation and bind the model to `model`, the dataset to
       `test-dataset` and the Data Shape to `datashape`.

    ## Config

    This plugin has no configurable fields: the target, date and feature list all
    come from the Data Shape.

    ## Notes

    - A `datashape` input is required and exactly one feature must be marked with
      the **target** role.
    - The target must be numeric.
    - A **date** role is optional; when present it must be a datetime feature.
    - A datetime feature that is not marked as the `date` role is rejected.
    - Every other feature is treated as a potential protected group.
    """

    METRIC_NAMES = ["accuracy", "f1", "precision", "recall", "mcc"]

    # ========================== Evaluation ==========================

    def evaluate(self, config_data: dict) -> dict[str, list[Measure]]:
        measures: dict[str, list[Measure]] = dict.fromkeys(self.METRIC_NAMES, [])

        from onnxruntime import InferenceSession
        import numpy as np
        import pandas as pd
        from sklearn.metrics import (
            accuracy_score,
            precision_score,
            recall_score,
            f1_score,
            matthews_corrcoef,
        )

        self.logger.info("Starting classification fairness evaluation")

        # Config setup
        self.validate_config_form_data(config_data)

        # The datashape is a project component bound to the "datashape" input
        # (ADR 0009); the plugin no longer derives it from the dataset.
        datashape = self.get_input_datashape("datashape")
        if datashape is None:
            self.logger.error("Datashape input is required")
            return {name: [] for name in self.METRIC_NAMES}
        features = datashape.features

        # Target and date come from the datashape's per-feature roles, not
        # from plugin config (ADR 0009).
        target_feature = datashape.get_target_feature()
        if target_feature is None:
            self.logger.error(
                "No target feature: mark one datashape feature with role 'target'"
            )
            return {name: [] for name in self.METRIC_NAMES}
        date_feature = datashape.get_date_feature()
        target_feature_name = target_feature.name

        column_feature_names, failure = check_features(
            features, target_feature, date_feature, self.logger
        )

        if failure:
            return {name: [] for name in self.METRIC_NAMES}

        self.logger.debug(
            "Prepared %d features",
            len(column_feature_names),
        )

        # Dataset
        try:
            df_test = self.get_input_data("test-dataset")
        except Exception:
            self.logger.exception("Failed to load test dataset")
            raise
        assert isinstance(df_test, pd.DataFrame)
        x_test_np = df_test[column_feature_names].to_numpy().astype(np.float32)
        y_true = df_test[target_feature_name].to_numpy().astype(np.int64)

        # ONNX runtime
        try:
            session = self.get_input_data("model")
        except Exception:
            self.logger.exception("Failed to load ONNX model")
            raise
        assert isinstance(session, InferenceSession)
        model_session = OnnxModelSession(session)

        y_pred_proba = model_session.predict(x_test_np, probabilities=True)
        y_pred = np.argmax(y_pred_proba, axis=1)

        baseline_accuracy = accuracy_score(y_true, y_pred)
        baseline_f1 = f1_score(y_true, y_pred, zero_division=0, average="weighted")
        baseline_precision = precision_score(
            y_true, y_pred, zero_division=0, average="weighted"
        )
        baseline_recall = recall_score(
            y_true, y_pred, zero_division=0, average="weighted"
        )
        baseline_mcc = (matthews_corrcoef(y_true, y_pred) + 1) / 2

        baseline_scores = {
            "accuracy": baseline_accuracy,
            "f1": baseline_f1,
            "precision": baseline_precision,
            "recall": baseline_recall,
            "mcc": baseline_mcc,
        }

        # ADDED FIX: Use metric_name instead of hardcoding "accuracy"
        for metric_name in self.METRIC_NAMES:
            measures[metric_name].append(
                Measure(
                    name=metric_name,
                    score=baseline_scores[metric_name],
                    dimensions={"feature_group": "baseline", "feature": "N/A"},
                    unit="percentage",
                )
            )

        # For each selected feature
        for column_feature_name in column_feature_names:
            feature = next((f for f in features if f.name == column_feature_name), None)
            if feature is None:
                continue

            unique_val_count = df_test[feature.name].nunique()
            if feature.semantic_type == "categorical" or unique_val_count < 4:
                groups = df_test[feature.name].astype(str)
            else:
                try:
                    binned = pd.qcut(df_test[feature.name], q=4, duplicates="drop")

                    unique_bins = sorted(binned.dropna().unique())
                    num_bins = len(unique_bins)

                    if num_bins == 4:
                        prefix = "Q"
                    elif num_bins == 3:
                        prefix = "Tertile "
                    elif num_bins == 2:
                        prefix = "Half "
                    else:
                        prefix = "Bin "

                    interval_mapping = {}
                    for i, interval in enumerate(unique_bins):
                        left = round(interval.left, 2)
                        right = round(interval.right, 2)
                        interval_mapping[interval] = (
                            f"{prefix}{i + 1} ({left} - {right})"
                        )

                    groups = binned.map(interval_mapping).astype(str)
                except ValueError:
                    groups = df_test[feature.name].astype(str)

            for group in sorted(groups.unique()):
                self.logger.debug(
                    f"Calculating metrics for group '{group}' in feature '{feature.name}'"
                )

                mask = groups == group
                y_true_group = y_true[mask]
                y_pred_group = y_pred[mask]

                if len(y_true_group) == 0:
                    continue

                group_scores = {
                    "accuracy": accuracy_score(y_true_group, y_pred_group),
                    "f1": f1_score(
                        y_true_group,
                        y_pred_group,
                        zero_division=0,
                        average="weighted",
                    ),
                    "precision": precision_score(
                        y_true_group,
                        y_pred_group,
                        zero_division=0,
                        average="weighted",
                    ),
                    "recall": recall_score(
                        y_true_group,
                        y_pred_group,
                        zero_division=0,
                        average="weighted",
                    ),
                    "mcc": (matthews_corrcoef(y_true_group, y_pred_group) + 1) / 2,
                }

                for metric_name in self.METRIC_NAMES:
                    measures[metric_name].append(
                        Measure(
                            name=metric_name,
                            score=group_scores[metric_name],
                            dimensions={
                                "feature_group": str(group),
                                "feature": feature.name,
                            },
                            unit="percentage",
                        )
                    )

        self.logger.info("Classification fairness evaluation completed")

        return measures

    # ========================== Metrics ==========================

    @metric("accuracy")
    def accuracy_metric(
        self, evaluation_output: dict[str, list[Measure]]
    ) -> list[Measure]:
        return evaluation_output["accuracy"]

    @metric("f1")
    def f1_metric(self, evaluation_output: dict[str, list[Measure]]) -> list[Measure]:
        return evaluation_output["f1"]

    @metric("precision")
    def recision_metric(
        self, evaluation_output: dict[str, list[Measure]]
    ) -> list[Measure]:
        return evaluation_output["precision"]

    @metric("recall")
    def recall_metric(
        self, evaluation_output: dict[str, list[Measure]]
    ) -> list[Measure]:
        return evaluation_output["recall"]

    @metric("mcc")
    def mcc_metric(self, evaluation_output: dict[str, list[Measure]]) -> list[Measure]:
        return evaluation_output["mcc"]

    # ========================== Visualization ==========================

    def get_metric_visualizations(self, config_data: dict) -> list[MetricVisualization]:
        self.validate_config_form_data(config_data)

        metric_visualizations: list[MetricVisualization] = []

        metric_visualization = MetricVisualization(
            title="Baseline",
            chart_type=ChartType.RADAR,
            metrics=[
                "accuracy",
                "f1",
                "precision",
                "recall",
                "mcc",
            ],
            filter_dimensions={"feature": ["N/A"]},
        )
        metric_visualizations.append(metric_visualization)

        # The feature list comes from the project datashape input (ADR 0009).
        datashape = self.get_input_datashape("datashape")
        features = datashape.features if datashape is not None else []
        target_feature = (
            datashape.get_target_feature() if datashape is not None else None
        )
        date_feature = datashape.get_date_feature() if datashape is not None else None
        special_feature_names = {
            feature.name
            for feature in (target_feature, date_feature)
            if feature is not None
        }

        for feature in features:
            if feature.name in special_feature_names:
                continue

            metric_visualization = MetricVisualization(
                title=f"Feature ({feature.name})",
                chart_type=ChartType.RADAR,
                metrics=[
                    "accuracy",
                    "f1",
                    "precision",
                    "recall",
                    "mcc",
                ],
                filter_dimensions={"feature": [feature.name, "N/A"]},
                group_by_dimension_keys=["feature_group"],
            )
            metric_visualizations.append(metric_visualization)

        return metric_visualizations
