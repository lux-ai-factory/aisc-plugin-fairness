import uuid
from enum import Enum
from typing import TYPE_CHECKING, Protocol, TypeVar

from pydantic import BaseModel, Field, field_serializer

if TYPE_CHECKING:
    from numpy.typing import NDArray


class _HasMetricNames(Protocol):
    @classmethod
    def metric_names(cls) -> list[str]: ...


T = TypeVar("T", bound=_HasMetricNames)


class FeatureType(str, Enum):
    INTEGER = "Integer"
    FLOAT = "Float"
    CATEGORICAL = "Categorical"
    DATE = "Date"


class Feature(BaseModel):
    pid: uuid.UUID = Field(default_factory=uuid.uuid4)
    name: str = Field(...)
    min: float = Field(...)
    max: float = Field(...)
    type: FeatureType = Field(...)
    label_mapping: dict[str, str] | None = None

    @field_serializer("pid")
    def serialize_pid(self, pid: uuid.UUID | None) -> str | None:
        return str(pid) if pid is not None else None


# ==================== Data Utils ====================


def check_features(config, logger) -> tuple[list[str], list[str], bool]:
    """Validates features and returns (feature_names, interest_feature_names, failure_flag)."""
    
    # Target must be of type INTEGER or CATEGORICAL
    target_feature_name = config.target_feature
    target_feature = next((f for f in config.features if f.name == target_feature_name), None)
    if target_feature is None:
        logger.error("Target feature not found in features list.")
        return ([], [], True)
    if target_feature.type not in (FeatureType.INTEGER, FeatureType.CATEGORICAL):
        logger.error("Target feature '%s' must be of type INTEGER or CATEGORICAL.", target_feature_name)
        return ([], [], True)

    # Date feature must be of type DATE if specified
    date_feature_name = config.date_feature
    if date_feature_name is not None:
        date_feature = next((f for f in config.features if f.name == date_feature_name), None)
        if date_feature is None:
            logger.error("Date feature not found in features list.")
            return ([], [], True)
        if date_feature.type != FeatureType.DATE:
            logger.error("Date feature '%s' must be of type DATE.", date_feature_name)
            return ([], [], True)
    
    # Features of interest must be of type INTEGER or CATEGORICAL if specified
    interest_feature_names = config.interest_features
    if not interest_feature_names:
        logger.error("At least one interest feature must be specified.")
        return ([], [], True)
    for feature_name in interest_feature_names:
        feature = next((f for f in config.features if f.name == feature_name), None)
        if feature is None:
            logger.error("Interest feature '%s' not found in features list.", feature_name)
            return ([], [], True)
        if feature.type not in (FeatureType.INTEGER, FeatureType.CATEGORICAL):
            logger.error(
                "Interest feature '%s' must be of type INTEGER or CATEGORICAL.",
                feature_name,
            )
            return ([], [], True)

    # Prepare features
    column_feature_names = []
    failure = False

    # Verify feature types
    for feature in config.features:
        # Exclude target and date feature
        if feature.name in (target_feature_name, date_feature_name):
            continue

        # Check input feature types
        match feature.type:
            case FeatureType.DATE:
                logger.error(
                    "Feature '%s' is of type DATE but is not marked as the date feature.",
                    feature.name,
                )
                failure = True

        # Populate lists of features
        column_feature_names.append(feature.name)

    return (column_feature_names, interest_feature_names, failure)


def parse_label_mappings(mappings_str: str | None) -> dict[str, dict[str, str]]:
    """Parse a JSON string into {feature_name: {value_str: label_str}}."""
    if not mappings_str:
        return {}
    import json

    try:
        data = json.loads(mappings_str)
        if not isinstance(data, dict):
            return {}
        return {
            feat: {str(k): str(v) for k, v in mapping.items()}
            for feat, mapping in data.items()
            if isinstance(mapping, dict)
        }
    except (json.JSONDecodeError, ValueError):
        return {}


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
