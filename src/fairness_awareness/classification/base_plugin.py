from abc import abstractmethod
from typing import Any

from aisc_plugin_interface import (
    BaseEvaluationPlugin,
    PluginFeatureFlags,
    InputType,
    evaluation_input,
)

from .config_form import ConfigForm, FORM_UI_SCHEMA


@evaluation_input(
    name="model",
    label="Model",
    accepts=["onnx-session"],
    input_type=InputType.MODEL,
)
@evaluation_input(
    name="test-dataset",
    label="Test Dataset",
    accepts=["table"],
    input_type=InputType.DATASET,
)
@evaluation_input(
    name="datashape",
    label="Data shape",
    input_type=InputType.DATASHAPE,
    required=True,
)
class BaseClassificationFairnessPlugin(BaseEvaluationPlugin[ConfigForm]):
    """Base class for fairness evaluation plugins."""

    form_ui_schema = FORM_UI_SCHEMA

    @property
    def feature_flags(self) -> PluginFeatureFlags:
        # The project derives the datashape; the plugin no longer parses one
        # from the uploaded dataset (ADR 0009).
        return PluginFeatureFlags(
            can_parse_config_from_dataset=False,
        )

    @abstractmethod
    def evaluate(self, config_data: dict[str, Any]) -> dict[str, dict[str, Any]]:
        raise NotImplementedError
