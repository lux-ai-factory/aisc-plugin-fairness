from typing import Any

from pydantic import BaseModel


# The feature list and the target/date selections are no longer part of the
# config: they come from the project's datashape input (ADR 0009). The target
# and date are the datashape features whose role is "target"/"date".
FORM_UI_SCHEMA: dict[str, dict[str, Any]] = {}


class ConfigForm(BaseModel):
    """Plugin configuration.

    Target and date are resolved from the datashape's per-feature roles, so
    there are no target/date fields here (ADR 0009).
    """
