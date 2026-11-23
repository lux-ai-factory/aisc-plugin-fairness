from typing import Protocol, TypeVar

from aisc_plugin_interface import Feature


class _HasMetricNames(Protocol):
    @classmethod
    def metric_names(cls) -> list[str]: ...


T = TypeVar("T", bound=_HasMetricNames)


# ==================== Data Utils ====================


def check_features(
    features: list[Feature], config, logger
) -> tuple[list[str], bool]:
    """Validates features against the project datashape.

    ``features`` is the datashape's feature list (ADR 0009). Returns
    ``(feature_names, failure_flag)``.
    """

    # Target must be a numeric feature.
    target_feature_name = config.target_feature
    target_feature = next(
        (f for f in features if f.name == target_feature_name), None
    )
    if target_feature is None:
        logger.error("Target feature not found in features list.")
        return [], True
    if target_feature.semantic_type != "numeric":
        logger.error(
            "Target feature '%s' must be numeric, got '%s'.",
            target_feature_name,
            target_feature.semantic_type,
        )
        return [], True

    # Date feature must be a datetime feature if specified.
    date_feature_name = config.date_feature
    if date_feature_name is not None:
        date_feature = next(
            (f for f in features if f.name == date_feature_name), None
        )
        if date_feature is None:
            logger.error("Date feature not found in features list.")
            return [], True
        if date_feature.semantic_type != "datetime":
            logger.error(
                "Date feature '%s' must be of type datetime, got '%s'.",
                date_feature_name,
                date_feature.semantic_type,
            )
            return [], True

    # Prepare features
    column_feature_names = []
    failure = False

    # Verify feature types
    for feature in features:
        # Exclude target and date feature
        if feature.name in (target_feature_name, date_feature_name):
            continue

        # Input features cannot be datetimes
        if feature.semantic_type == "datetime":
            logger.error(
                "Feature '%s' is a datetime but is not marked as the date feature.",
                feature.name,
            )
            failure = True

        # Populate lists of features
        column_feature_names.append(feature.name)

    return column_feature_names, failure
