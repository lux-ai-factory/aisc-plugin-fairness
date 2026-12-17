import pandas as pd
import pytest

from fairness_awareness.input_providers.dataframe_provider import DataFrameProvider


@pytest.mark.parametrize("file_format", ["csv", "parquet"])
def test_dataset_provider(file_format):
    frame = pd.DataFrame({"value": [1.5, 2.5]})
    content = frame.to_csv(index=False).encode() if file_format == "csv" else frame.to_parquet()
    assert content is not None
    pd.testing.assert_frame_equal(DataFrameProvider(content).get_data(), frame)
