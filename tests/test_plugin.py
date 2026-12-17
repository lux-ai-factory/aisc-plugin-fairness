import numpy as np
import pandas as pd
import pytest

from fairness_awareness.input_providers.dataframe_provider import DataFrameProvider
from fairness_awareness.utils import classification_scores, disparity_scores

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
