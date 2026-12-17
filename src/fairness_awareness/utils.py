import re
from collections.abc import Iterable
from datetime import datetime
from typing import TYPE_CHECKING, Any, Protocol

from aisc_plugin_interface import Measure, MetricDirection, metric

from .input_providers.onnx_provider import OnnxModelSession

if TYPE_CHECKING:
    import numpy as np
    import pandas as pd
    from numpy.typing import NDArray
    from onnxruntime import InferenceSession

    from .config import ConfigForm

PER_GROUP_METRICS = {
    "Accuracy": "accuracy",
    "Precision": "precision",
    "Recall": "recall",
    "F1-Score": "f1",
    "MCC": "mcc",
    "Count": "count",
}
GAP_METRICS = (
    "accuracy",
    "balanced_accuracy",
    "mcc",
    "precision",
    "f1",
    "recall",
    "specificity",
    "fpr",
    "fnr",
)
DISPARITY_METRIC_NAMES = (
    "disparity_demographic_parity",
    "disparity_disparate_impact",
    *(f"disparity_{name}" for name in GAP_METRICS),
)
type EvaluationOutput = dict[str, list[dict[str, Any]]]
type DateWindow = tuple[datetime, NDArray[np.bool_]]


class _HasMetricNames(Protocol):
    @classmethod
    def metric_names(cls) -> list[str]: ...


def add_metrics[T: _HasMetricNames](cls: type[T]) -> type[T]:
    for name in cls.metric_names():

        @metric(name)
        def export(self, evaluation_output: EvaluationOutput | None, _name=name) -> list[Measure]:
            if evaluation_output is None:
                return []
            return [Measure(name=_name, **record) for record in evaluation_output.get(_name, [])]

        setattr(cls, f"export_metric_{name}", export)
    return cls


def read_datashape(
    payload: object,
) -> tuple[str, str | None, list[str], dict[str, dict[str, str]]]:
    """Read column roles and label mappings from a full or features-only Data Shape."""
    if payload is None:
        raise ValueError("The Data Shape input is required for evaluation.")

    entries = payload.get("features") if isinstance(payload, dict) else None
    if not isinstance(entries, list) or not entries:
        raise ValueError("The Data Shape input carries no features.")

    features = [
        item for item in entries if isinstance(item, dict) and isinstance(item.get("name"), str)
    ]
    targets = [item["name"] for item in features if item.get("role") == "target"]
    if len(targets) != 1 or not targets[0]:
        raise ValueError("The Data Shape must designate one target column.")

    model_features = [item["name"] for item in features if item.get("role") == "feature"]
    if not model_features:
        raise ValueError("The Data Shape must designate the model input columns.")

    date_column = next((item["name"] for item in features if item.get("role") == "date"), None)
    sensitive_features = {}
    for item in features:
        if item.get("semantic_type") == "categorical" and item.get("role") not in (
            "target",
            "date",
        ):
            mapping = item.get("category_mapping")
            sensitive_features[item["name"]] = (
                {str(value): str(label) for value, label in mapping.items() if label is not None}
                if isinstance(mapping, dict)
                else {}
            )

    return targets[0], date_column, model_features, sensitive_features


def prepare_windows(
    dataset: "pd.DataFrame", date_column: str | None, config: "ConfigForm"
) -> list[DateWindow]:
    import numpy as np
    import pandas as pd

    if dataset.empty:
        raise ValueError("The Test Dataset is empty.")

    if date_column is not None and date_column not in dataset:
        raise ValueError(f"The Test Dataset is missing the date column {date_column!r}.")
    dates = pd.to_datetime(dataset[date_column]) if date_column is not None else None
    last_date = dates.max() if dates is not None else None
    if dates is None or not config.frequency or not config.window_size:
        date = last_date.to_pydatetime() if isinstance(last_date, pd.Timestamp) else datetime.now()
        return [(date, np.ones(len(dataset), dtype=bool))]

    if not isinstance(last_date, pd.Timestamp):
        raise ValueError("Time-windowed evaluation requires non-empty dates in the Test Dataset.")

    duration = pd.Timedelta(config.window_size)
    if pd.isna(duration) or duration <= pd.Timedelta(0):
        raise ValueError("The analysis window size must be a positive duration.")

    frequency = config.frequency
    if re.fullmatch(r"\d*M", frequency):
        # The golden UI uses the former pandas month-end spelling.
        frequency += "E"

    first_day = dates.min().normalize()
    end_of_data = last_date.normalize() + pd.DateOffset(days=1)
    windows = []
    for start in pd.date_range(first_day, end_of_data, freq=frequency):
        end = start + duration
        if end > end_of_data:
            break
        mask = (dates >= start) & (dates < end)
        if mask.any():
            windows.append((start.to_pydatetime(), mask.to_numpy(dtype=bool)))

    if not windows:
        raise ValueError("No test samples fall within the configured analysis windows.")
    return windows


def predict_classes(
    session: "InferenceSession",
    dataset: "pd.DataFrame",
    model_features: list[str],
    target: str,
) -> "tuple[NDArray, NDArray, int]":
    import numpy as np

    missing = [column for column in [*model_features, target] if column not in dataset]
    if missing:
        raise ValueError(f"The Test Dataset is missing columns: {', '.join(missing)}.")

    probabilities = OnnxModelSession(session).predict_proba(dataset[model_features])
    return dataset[target].to_numpy(), np.argmax(probabilities, axis=1), probabilities.shape[1]


def classification_scores(y_true: "NDArray", y_pred: "NDArray") -> dict[str, float]:
    import numpy as np
    from sklearn.metrics import (
        accuracy_score,
        confusion_matrix,
        f1_score,
        matthews_corrcoef,
        precision_score,
        recall_score,
    )

    labels = np.union1d(y_true, y_pred)
    if labels.size == 1:
        # All rows are correctly classified, and MCC has zero variance.
        confusion = np.array([[len(y_true)]])
        mcc = 0.0
    else:
        confusion = confusion_matrix(y_true, y_pred, labels=labels)
        mcc = float(matthews_corrcoef(y_true, y_pred))
    true_positive = confusion.diagonal()
    false_positive = confusion.sum(axis=0) - true_positive
    actual_counts = confusion.sum(axis=1)
    false_negative = actual_counts - true_positive
    true_negative = confusion.sum() - true_positive - false_positive - false_negative

    def mean_rate(numerator: "NDArray", denominator: "NDArray") -> float:
        rates = np.divide(
            numerator, denominator, out=np.zeros(len(numerator)), where=denominator > 0
        )
        return float(rates.mean())

    negatives = true_negative + false_positive
    observed = actual_counts > 0
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": mean_rate(true_positive[observed], actual_counts[observed]),
        "mcc": (mcc + 1) / 2,
        "precision": float(precision_score(y_true, y_pred, zero_division=0, average="weighted")),
        "f1": float(f1_score(y_true, y_pred, zero_division=0, average="weighted")),
        "recall": float(recall_score(y_true, y_pred, zero_division=0, average="weighted")),
        "specificity": mean_rate(true_negative, negatives),
        "fpr": mean_rate(false_positive, negatives),
        "fnr": mean_rate(false_negative, actual_counts),
        "count": float(len(y_true)),
    }


def disparity_scores(
    groups: list[dict[str, float]], distributions: "list[NDArray]", n_classes: int
) -> dict[str, float]:
    import numpy as np

    if len(groups) < 2:
        return dict.fromkeys(DISPARITY_METRIC_NAMES, 0.0)

    rates = np.stack(distributions)
    if n_classes == 2:
        positive_rates = rates[:, 1]
        largest_rate = positive_rates.max()
        smallest_rate = positive_rates.min()
        demographic_parity = float(largest_rate - smallest_rate)
        disparate_impact = float(smallest_rate / largest_rate) if largest_rate > 0 else 0.0
    else:
        largest_rates = rates.max(axis=0)
        smallest_rates = rates.min(axis=0)
        demographic_parity = float((largest_rates - smallest_rates).max())
        ratios = np.divide(
            smallest_rates,
            largest_rates,
            out=np.ones_like(largest_rates),
            where=largest_rates > 0,
        )
        disparate_impact = float(ratios.min())

    disparities = {
        "disparity_demographic_parity": demographic_parity,
        "disparity_disparate_impact": disparate_impact,
    }
    for metric_name in GAP_METRICS:
        values = [group[metric_name] for group in groups]
        disparities[f"disparity_{metric_name}"] = max(values) - min(values)
    return disparities


def evaluate_windows(
    dataset: "pd.DataFrame",
    y_true: "NDArray",
    y_pred: "NDArray",
    n_classes: int,
    sensitive_features: dict[str, dict[str, str]],
    windows: Iterable[DateWindow],
) -> EvaluationOutput:
    """Score each analysis window in chronological order."""
    import numpy as np

    results: EvaluationOutput = {name: [] for name in (*PER_GROUP_METRICS, *DISPARITY_METRIC_NAMES)}
    for date, window in windows:
        batch = dataset.loc[window]
        batch_true, batch_pred = y_true[window], y_pred[window]

        for feature, labels in sensitive_features.items():
            if feature not in batch:
                continue

            scores_by_group = []
            distributions = []
            values = batch[feature]
            for value in values.dropna().unique():
                mask = values.eq(value).to_numpy(dtype=bool, na_value=False)
                predicted = batch_pred[mask]
                scores = classification_scores(batch_true[mask], predicted)
                scores_by_group.append(scores)
                distributions.append(np.bincount(predicted, minlength=n_classes) / len(predicted))
                group = labels.get(str(value), f"category={value}")
                for name, key in PER_GROUP_METRICS.items():
                    results[name].append(
                        dict(
                            score=scores[key],
                            time=date,
                            dimensions={"feature": feature, "group": group},
                            direction=MetricDirection.NEUTRAL
                            if key == "count"
                            else MetricDirection.HIGHER_IS_BETTER,
                        )
                    )

            if scores_by_group:
                for name, score in disparity_scores(
                    scores_by_group, distributions, n_classes
                ).items():
                    results[name].append(
                        dict(
                            score=score,
                            time=date,
                            dimensions={"feature": feature},
                            direction=MetricDirection.HIGHER_IS_BETTER
                            if name == "disparity_disparate_impact"
                            else MetricDirection.LOWER_IS_BETTER,
                        )
                    )

    return results
