import logging
from datetime import datetime, timezone
from uuid import uuid4

import numpy as np
import pandas as pd
from aisc_plugin_interface.models.datashape import DataShape, Feature

from fairness_awareness.classification import plugin as plugin_module
from fairness_awareness.classification.config_form import ConfigForm
from fairness_awareness.classification.plugin import ClassificationFairnessPlugin
from fairness_awareness.utils import check_features


def make_feature(
    name: str,
    *,
    semantic_type: str = "numeric",
    role: str = "feature",
) -> Feature:
    return Feature(
        name=name,
        dtype="float64",
        semantic_type=semantic_type,
        role=role,
        null_count=0,
        unique_count=10,
    )


def make_datashape(features: list[Feature]) -> DataShape:
    return DataShape(
        source_dataset_pid=uuid4(),
        source_format="csv",
        derived_at=datetime.now(timezone.utc),
        row_count=100,
        features=features,
    )


def test_config_form_no_longer_exposes_target_or_date():
    plugin = ClassificationFairnessPlugin()

    schema = plugin.get_config_form_schema()

    assert "target_feature" not in schema["properties"]
    assert "date_feature" not in schema["properties"]
    assert ConfigForm().model_dump() == {}


def test_check_features_uses_role_resolved_target_and_date():
    target = make_feature("target", role="target")
    date = make_feature("date", semantic_type="datetime", role="date")
    group = make_feature("group")

    names, failure = check_features(
        [target, date, group], target, date, logging.getLogger("test")
    )

    assert names == ["group"]
    assert failure is False


def test_check_features_rejects_non_numeric_target(caplog):
    target = make_feature("target", semantic_type="categorical", role="target")
    group = make_feature("group")

    with caplog.at_level(logging.ERROR):
        names, failure = check_features(
            [target, group], target, None, logging.getLogger("test")
        )

    assert names == []
    assert failure is True
    assert "must be numeric" in caplog.text


def test_check_features_rejects_non_datetime_date(caplog):
    target = make_feature("target", role="target")
    date = make_feature("date", semantic_type="categorical", role="date")
    group = make_feature("group")

    with caplog.at_level(logging.ERROR):
        names, failure = check_features(
            [target, date, group], target, date, logging.getLogger("test")
        )

    assert names == []
    assert failure is True
    assert "must be of type datetime" in caplog.text


def test_evaluate_without_target_role_fails_without_guessing(caplog):
    datashape = make_datashape(
        [
            make_feature("group"),
            make_feature("date", semantic_type="datetime", role="date"),
        ]
    )
    plugin = ClassificationFairnessPlugin()
    plugin.set_input_content("datashape", datashape.model_dump())

    with caplog.at_level(logging.ERROR):
        result = plugin.evaluate({})

    assert all(measures == [] for measures in result.values())
    assert "target" in caplog.text.lower()


def test_evaluate_resolves_target_from_datashape_role(monkeypatch):
    class DummyInferenceSession:
        pass

    class DummyModelSession:
        def __init__(self, session):
            pass

        def predict(self, x, probabilities=True):
            return np.array(
                [[0.8, 0.2] if i % 2 == 0 else [0.2, 0.8] for i in range(len(x))]
            )

    monkeypatch.setattr("onnxruntime.InferenceSession", DummyInferenceSession)
    monkeypatch.setattr(plugin_module, "OnnxModelSession", DummyModelSession)

    target = make_feature("target", role="target")
    group = make_feature("group")
    datashape = make_datashape([target, group])
    df_test = pd.DataFrame(
        {
            "target": [0, 1, 0, 1],
            "group": [1.0, 2.0, 1.0, 2.0],
        }
    )

    plugin = ClassificationFairnessPlugin()
    plugin.set_input_content("datashape", datashape.model_dump())
    plugin.set_input_content("test-dataset", df_test)
    plugin.set_input_content("model", DummyInferenceSession())

    result = plugin.evaluate({})

    assert result["accuracy"]
    assert {measure.dimensions["feature"] for measure in result["accuracy"]} == {
        "N/A",
        "group",
    }


def test_visualizations_exclude_target_and_date_roles():
    target = make_feature("target", role="target")
    date = make_feature("date", semantic_type="datetime", role="date")
    group = make_feature("group")
    datashape = make_datashape([target, date, group])

    plugin = ClassificationFairnessPlugin()
    plugin.set_input_content("datashape", datashape.model_dump())

    visualizations = plugin.get_metric_visualizations({})
    titles = {visualization.title for visualization in visualizations}

    assert "Feature (group)" in titles
    assert "Feature (target)" not in titles
    assert "Feature (date)" not in titles
