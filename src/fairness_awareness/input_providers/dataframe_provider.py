import io
from typing import TYPE_CHECKING

from aisc_plugin_interface import BaseInputProvider

if TYPE_CHECKING:
    import pandas as pd


class DataFrameProvider(BaseInputProvider):
    def _read_data(self, file_content: bytes) -> "pd.DataFrame":
        import pandas as pd

        with io.BytesIO(file_content) as stream:
            if file_content.startswith(b"PAR1"):
                return pd.read_parquet(stream)
            return pd.read_csv(stream)
