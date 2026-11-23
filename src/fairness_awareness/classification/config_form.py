from typing import Any

from pydantic import BaseModel, Field, model_validator


# The feature list is no longer part of the config: it is the project's
# datashape input (ADR 0009). Only the target/date selections remain here.
FORM_UI_SCHEMA: dict[str, dict[str, Any]] = {}


class ConfigForm(BaseModel):
    target_feature: str | None = Field(default=None, title="Target Feature")
    date_feature: str | None = Field(default=None, title="Date Feature")

    @model_validator(mode="after")
    def validate_special_features(self) -> "ConfigForm":
        self.target_feature = self.target_feature or None
        self.date_feature = self.date_feature or None

        # Target and date are matched against the datashape at evaluation time
        # (see ``check_features``); here we only enforce the local invariant.
        if (
            self.target_feature is not None
            and self.target_feature == self.date_feature
        ):
            raise ValueError("Target feature must be different from date feature.")

        return self
