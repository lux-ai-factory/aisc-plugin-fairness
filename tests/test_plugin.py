import json

import generate_files
import numpy as np
import pandas as pd
import pytest
from aisc_plugin_interface import ChartType, DataShape, MetricDirection, MetricVisualization

from fairness_awareness.classification.plugin import ClassificationFairnessPlugin
from fairness_awareness.config import ConfigForm
from fairness_awareness.input_providers.dataframe_provider import DataFrameProvider
from fairness_awareness.utils import (
    classification_scores,
    disparity_scores,
    evaluate_windows,
    prepare_windows,
)

GROUP_METRICS = {"Accuracy", "Precision", "Recall", "F1-Score", "MCC", "Count"}
DISPARITIES = {
    "disparity_demographic_parity",
    "disparity_disparate_impact",
    "disparity_accuracy",
    "disparity_balanced_accuracy",
    "disparity_mcc",
    "disparity_precision",
    "disparity_f1",
    "disparity_recall",
    "disparity_specificity",
    "disparity_fpr",
    "disparity_fnr",
}
INPUTS = {"datashape", "test-dataset", "train-dataset", "model"}


def test_plugin_metadata(plugin):
    assert type(plugin) is ClassificationFairnessPlugin
    assert plugin.plugin_name == "Classification Fairness"
    assert set(plugin.get_metrics()) == GROUP_METRICS | DISPARITIES
    assert {definition.name for definition in plugin.input_definitions} == INPUTS
    assert all(definition.required for definition in plugin.input_definitions)
    assert plugin.export_metrics(None) == []


def test_config_state_uses_static_schema(plugin):
    data, schema, ui_schema = plugin.on_config_change(None)
    assert data is None
    assert set(schema["properties"]) == {"frequency", "window_size"}
    assert ui_schema == {}
    assert plugin.validate_config_form_data({}).model_dump() == {
        "frequency": "",
        "window_size": "",
    }
    saved_config = {"frequency": "7D", "window_size": "14 days"}
    assert plugin.on_config_change(saved_config)[0] == saved_config


def test_large_measurement_payload_includes_all_windows(plugin):
    dataset = pd.DataFrame(
        {
            "date": pd.date_range("2020-01-01", periods=6).repeat(2),
            "group": ["A", "B"] * 6,
        }
    )
    truth = np.tile([0, 0, 1, 1], 3)
    labels: dict[str, str] = {"A": "a" * 75_000, "B": "b" * 75_000}
    windows = prepare_windows(dataset, "date", ConfigForm(frequency="2D", window_size="2 days"))
    results = evaluate_windows(dataset, truth, truth, 2, {"group": labels}, windows)

    measures = plugin.export_metrics(results)
    assert len(measures) == 23 * len(windows)
    assert {measure.name for measure in measures} == GROUP_METRICS | DISPARITIES
    assert {measure.time for measure in measures} == {date for date, _ in windows}
    payload = {"0" * 36: [measure.model_dump(mode="json") for measure in measures]}
    assert len(json.dumps(payload).encode()) > 2_500_000


@pytest.mark.parametrize(
    ("config", "chart_type"),
    [({}, ChartType.BARS), ({"frequency": "7D", "window_size": "14 days"}, ChartType.LINE)],
)
@pytest.mark.parametrize("supports_facets", [False, True])
def test_metric_visualizations(plugin, config, chart_type, supports_facets, monkeypatch):
    class FacetedVisualization(MetricVisualization):
        facet_by_dimension: list[str] | None = None

    if supports_facets:
        monkeypatch.setattr("fairness_awareness.plugin.MetricVisualization", FacetedVisualization)

    charts = plugin.get_metric_visualizations(config)
    assert len(charts) == 17
    metric_charts = {chart.metrics[0]: chart for chart in charts}
    assert set(metric_charts) == GROUP_METRICS | DISPARITIES
    titles = {name: chart.title for name, chart in metric_charts.items()}
    assert titles["disparity_f1"] == "Disparity F1-Score"
    assert titles["disparity_mcc"] == "Disparity MCC"
    assert titles["disparity_fnr"] == "Disparity FNR"
    assert titles["disparity_fpr"] == "Disparity FPR"
    for name, chart in metric_charts.items():
        assert chart.chart_type == chart_type
        if name in GROUP_METRICS:
            assert chart.metric_label_dimension == "group"
            if supports_facets:
                assert chart.model_dump()["facet_by_dimension"] == ["feature"]
                assert chart.group_by_dimensions is None
            else:
                assert chart.group_by_dimensions == ["feature"]
        else:
            assert chart.metric_label_dimension == "feature"
            assert chart.title is not None and chart.title.startswith("Disparity ")


def test_evaluate_requires_datashape(plugin):
    with pytest.raises(ValueError, match="The Data Shape input is required"):
        plugin.evaluate({})


@pytest.mark.parametrize("case", ["default", "no_date"])
def test_evaluate_with_all_inputs(plugin, case):
    folder = generate_files.FILES / case
    for name, filename in (
        ("model", "model.onnx"),
        ("train-dataset", "train.csv"),
        ("test-dataset", "test.csv"),
    ):
        plugin.set_input_content(name, (folder / filename).read_bytes())

    shape = json.loads((folder / "datashape.json").read_text())
    for feature in shape["features"]:
        if feature["name"] == "purpose":
            feature["category_mapping"]["Debt Consolidation"] = "Debt"
    config = json.loads((folder / "config.json").read_text())
    if case == "default":
        config.update(frequency="7D", window_size="14 days")
        shape = DataShape.model_validate(
            {
                **shape,
                "source_dataset_pid": "00000000-0000-0000-0000-000000000001",
                "source_format": "csv",
                "derived_at": "2020-03-01T00:00:00Z",
                "row_count": 40,
            }
        ).model_dump(mode="json")

    plugin.set_input_content("datashape", json.dumps(shape).encode("utf-8"))
    artifacts: dict[str, bytes] = {}
    progress = []
    plugin._set_artifact_callback(artifacts.__setitem__)
    plugin._set_progress_callback(progress.append)

    results = plugin.evaluate(config)

    assert set(results) == GROUP_METRICS | DISPARITIES
    assert all(results.values())
    measures = plugin.export_metrics(results)
    assert {measure.name for measure in measures} == GROUP_METRICS | DISPARITIES
    expected_directions = dict.fromkeys(GROUP_METRICS, MetricDirection.HIGHER_IS_BETTER)
    expected_directions.update(dict.fromkeys(DISPARITIES, MetricDirection.LOWER_IS_BETTER))
    expected_directions["Count"] = MetricDirection.NEUTRAL
    expected_directions["disparity_disparate_impact"] = MetricDirection.HIGHER_IS_BETTER
    for measure in measures:
        assert measure.direction == expected_directions[measure.name]
        assert set(measure.dimensions) == (
            {"feature", "group"} if measure.name in GROUP_METRICS else {"feature"}
        )

    counts = results["Count"]
    assert {entry["dimensions"]["group"] for entry in counts} == {"Debt", "Medical", "Rent", "Own"}
    dates = {entry["time"] for entry in counts}
    assert len(dates) == (4 if case == "default" else 1)
    assert len(counts) == 4 * len(dates)
    assert {entry["score"] for entry in counts} == {7 if case == "default" else 20}
    assert len(results["disparity_accuracy"]) == 2 * len(dates)
    assert progress[-1].progress == 1

    assert artifacts == {}


def test_date_windows_keep_predictions_aligned():
    dataset = pd.DataFrame(
        {
            "date": pd.date_range("2020-01-01", periods=4).repeat(2),
            "group": ["A", "B"] * 4,
        }
    )
    truth = np.array([0, 0, 1, 1, 0, 0, 1, 1])
    predictions = np.array([0, 0, 1, 1, 1, 0, 0, 1])
    order = [4, 0, 5, 1, 6, 2, 7, 3]
    dataset = dataset.iloc[order]
    windows = prepare_windows(dataset, "date", ConfigForm(frequency="2D", window_size="2 days"))

    results = evaluate_windows(dataset, truth[order], predictions[order], 2, {"group": {}}, windows)

    assert {
        (record["time"].day, record["dimensions"]["group"]): record["score"]
        for record in results["Accuracy"]
    } == {
        (1, "category=A"): 1.0,
        (1, "category=B"): 1.0,
        (3, "category=A"): 0.0,
        (3, "category=B"): 1.0,
    }
    assert [record["score"] for record in results["disparity_accuracy"]] == [0.0, 1.0]


def test_overlapping_windows_with_the_same_last_row_have_distinct_dates():
    dataset = pd.DataFrame({"date": pd.to_datetime(["2020-01-01", "2020-01-04", "2020-01-07"])})
    windows = prepare_windows(dataset, "date", ConfigForm(frequency="1D", window_size="4 days"))

    assert [date.day for date, _ in windows] == [1, 2, 3, 4]
    np.testing.assert_array_equal(windows[1][1], windows[2][1])


@pytest.mark.parametrize("file_format", ["csv", "parquet"])
def test_dataset_provider(file_format):
    frame = pd.DataFrame({"value": [1.5, 2.5]})
    content = frame.to_csv(index=False).encode() if file_format == "csv" else frame.to_parquet()
    assert content is not None
    pd.testing.assert_frame_equal(DataFrameProvider(content).get_data(), frame)


@pytest.mark.parametrize(
    ("distribution_a", "distribution_b", "impact"),
    [([0.5, 0.5], [0.25, 0.75], 2 / 3), ([0.5, 0.5, 0], [0.75, 0.25, 0], 0.5)],
)
def test_disparity_formulas(distribution_a, distribution_b, impact):
    truth = np.array([0, 0, 1, 1])
    groups = [
        classification_scores(truth, truth),
        classification_scores(truth, np.array([1, 1, 0, 1])),
    ]
    distributions = [np.array(distribution_a), np.array(distribution_b)]
    scores = disparity_scores(groups, distributions, len(distribution_a))

    assert set(scores) == DISPARITIES
    assert scores["disparity_demographic_parity"] == pytest.approx(0.25)
    assert scores["disparity_disparate_impact"] == pytest.approx(impact)
    assert scores["disparity_accuracy"] == pytest.approx(0.75)
    assert scores["disparity_fpr"] == pytest.approx(0.75)
    assert scores["disparity_fnr"] == pytest.approx(0.75)
    assert disparity_scores(groups[:1], distributions[:1], len(distribution_a)) == dict.fromkeys(
        DISPARITIES, 0.0
    )


@pytest.mark.filterwarnings("error:A single label was found")
@pytest.mark.parametrize("label", [0, 2])
def test_classification_scores_for_single_label_groups(label):
    observed = np.full(3, label)

    assert classification_scores(observed, observed) == {
        "accuracy": 1.0,
        "balanced_accuracy": 1.0,
        "mcc": 0.5,
        "precision": 1.0,
        "f1": 1.0,
        "recall": 1.0,
        "specificity": 0.0,
        "fpr": 0.0,
        "fnr": 0.0,
        "count": 3.0,
    }


@pytest.mark.filterwarnings("error:y_pred contains classes not in y_true")
@pytest.mark.parametrize(
    ("truth", "predictions", "expected"),
    [
        ([0, 0, 0, 0], [0, 0, 1, 1], 0.5),
        ([0, 0, 0, 1], [0, 0, 2, 2], 1 / 3),
    ],
)
def test_balanced_accuracy_for_predictions_of_unobserved_classes(truth, predictions, expected):
    scores = classification_scores(np.array(truth), np.array(predictions))

    assert scores["balanced_accuracy"] == pytest.approx(expected)
