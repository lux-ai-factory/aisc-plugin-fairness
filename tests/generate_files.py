"""Generate deterministic test fixtures under tests/files/<case>/.

Each case folder is self-contained: an ONNX classification model, train + test
CSV datasets, a features+target(+date) datashape payload with the sensitive
attributes as ``ignore``-role categoricals, and a webapp-importable
``config.json`` built from the real ``ConfigForm`` model.

Regenerate with:

    uv run python tests/generate_files.py

A tests/conftest.py hook regenerates missing fixtures automatically at
collection time, so a fresh clone only needs ``uv sync && pytest``.
"""

from __future__ import annotations

import io
import json
from pathlib import Path

import numpy as np
import pandas as pd

from fairness_awareness.config import ConfigForm

FILES = Path(__file__).resolve().parent / "files"

RNG = np.random.default_rng(42)

N_FEATURES = 8

PURPOSE_VALUES = ["Debt Consolidation", "Medical"]
HOME_OWNERSHIP_VALUES = ["Rent", "Own"]


def onnx_model_bytes(n_features: int = N_FEATURES, n_classes: int = 2) -> bytes:
    """Build a small synthetic ONNX linear classifier (also used by unit tests)."""
    from onnx import TensorProto, helper

    X = helper.make_tensor_value_info("input", TensorProto.FLOAT, [None, n_features])
    Y = helper.make_tensor_value_info("logits", TensorProto.FLOAT, [None, n_classes])

    W = (RNG.standard_normal((n_features, n_classes)) * 0.1).astype(np.float32)
    b = np.zeros(n_classes, dtype=np.float32)

    W_init = helper.make_tensor(
        "W", TensorProto.FLOAT, [n_features, n_classes], W.flatten().tolist()
    )
    b_init = helper.make_tensor("b", TensorProto.FLOAT, [n_classes], b.tolist())

    matmul = helper.make_node("MatMul", ["input", "W"], ["matmul_out"])
    add = helper.make_node("Add", ["matmul_out", "b"], ["logits"])

    graph = helper.make_graph([matmul, add], "synthetic_model", [X], [Y], [W_init, b_init])

    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    # onnx emits IR 14 by default; onnxruntime 1.25 supports only <= IR 13.
    model.ir_version = 7
    return model.SerializeToString()


def dataset_bytes(
    n_features: int = N_FEATURES, n_rows: int = 60, include_date: bool = False
) -> bytes:
    """Deterministic binary classification CSV with two sensitive attributes.

    Sensitive attributes and target alternate deterministically so every group
    contains both target classes (sklearn metrics need two classes).
    """
    data: dict[str, object] = {}
    for i in range(n_features):
        data[f"feat{i}"] = RNG.uniform(0, 100, n_rows)
    data["purpose"] = [PURPOSE_VALUES[i % 2] for i in range(n_rows)]
    data["home_ownership"] = [HOME_OWNERSHIP_VALUES[i % 2] for i in range(n_rows)]
    data["target"] = [(i // 2) % 2 for i in range(n_rows)]
    if include_date:
        data["date"] = pd.date_range("2020-01-01", periods=n_rows, freq="D")
    return pd.DataFrame(data).to_csv(index=False).encode("utf-8")


def datashape_payload(csv_bytes: bytes) -> dict:
    """Derive a datashape payload from CSV bytes.

    Sensitive attributes (``purpose``, ``home_ownership``) are included as
    categorical features with ``category_mapping`` so the plugin can label
    groups, but get role ``ignore`` so the ONNX model only consumes the numeric
    features.
    """
    df = pd.read_csv(io.BytesIO(csv_bytes))
    features = []
    for col_name in df.columns:
        col_data = df[col_name]
        dtype = str(col_data.dtype)
        if pd.api.types.is_datetime64_any_dtype(col_data):
            semantic_type = "datetime"
        elif is_string_dtype(col_data) or col_data.nunique() <= 20:
            semantic_type = "categorical"
        else:
            semantic_type = "numeric"

        if col_name == "target":
            role = "target"
        elif col_name == "date":
            role = "date"
        elif semantic_type == "categorical":
            role = "ignore"
        else:
            role = "feature"

        entry: dict = {
            "name": col_name,
            "dtype": dtype,
            "semantic_type": semantic_type,
            "role": role,
            "null_count": int(col_data.isna().sum()),
            "unique_count": int(col_data.nunique()),
        }
        if semantic_type == "numeric":
            entry.update(
                {
                    "min": float(col_data.min()),
                    "max": float(col_data.max()),
                    "mean": float(col_data.mean()),
                    "std": float(col_data.std()),
                }
            )
        else:
            categories = [c for c in col_data.dropna().unique().tolist()]
            entry["categories"] = categories
            entry["category_mapping"] = {str(c): str(c) for c in categories}
        features.append(entry)
    return {"features": features}


def is_string_dtype(col_data: pd.Series) -> bool:
    """True for object-dtype and pandas' native ``str`` dtype columns."""
    return pd.api.types.is_object_dtype(col_data) or pd.api.types.is_string_dtype(col_data)


def _write_case(name: str, *, test_csv: bytes, train_csv: bytes) -> None:
    out = FILES / name
    out.mkdir(parents=True, exist_ok=True)
    (out / "model.onnx").write_bytes(onnx_model_bytes())
    (out / "train.csv").write_bytes(train_csv)
    (out / "test.csv").write_bytes(test_csv)
    (out / "datashape.json").write_text(json.dumps(datashape_payload(test_csv)) + "\n")
    (out / "config.json").write_text(json.dumps(ConfigForm().model_dump(), indent=2) + "\n")


def main() -> None:
    FILES.mkdir(parents=True, exist_ok=True)

    # default: happy path with a date axis on the test set.
    _write_case(
        "default",
        train_csv=dataset_bytes(n_rows=40),
        test_csv=dataset_bytes(n_rows=40, include_date=True),
    )

    # no_date: whole test set evaluated in a single window.
    _write_case(
        "no_date",
        train_csv=dataset_bytes(n_rows=40),
        test_csv=dataset_bytes(n_rows=40),
    )

    print(f"Generated cases under {FILES}")


if __name__ == "__main__":
    main()
