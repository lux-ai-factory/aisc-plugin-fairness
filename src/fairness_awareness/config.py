from pydantic import BaseModel, Field


class ConfigForm(BaseModel):
    """Plugin configuration for fairness evaluation.

    The data shape (features, target, date) is an AI component owned by the
    project and consumed as a ``datashape`` evaluation input at run time — it is
    intentionally NOT part of the plugin configuration.  The sensitive-attribute
    columns are parsed from the data shape's categorical features.
    """

    frequency: str = Field(
        default="",
        title="Frequency",
        description="Spacing between analysis window starts.",
        examples=["7D", "30D", "1ME"],
    )

    window_size: str = Field(
        default="",
        title="Window Size",
        description="Duration of each analysis window.",
        examples=["14 days", "90 days"],
    )
