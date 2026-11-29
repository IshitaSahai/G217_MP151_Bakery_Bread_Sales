from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints


class PredictionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)

    outlet: Literal["Station Road", "Mall Road", "College Gate"] = Field(
        description="Patna bakery outlet identifier."
    )
    day_type: Literal["weekday", "weekend", "festival"] = Field(
        description="Normalized calendar day classification."
    )
    price_rs: float = Field(ge=10, description="Bread unit selling price in Indian rupees.")
    temp_c: float = Field(description="Daily ambient temperature in degrees Celsius.")
    footfall_index: float = Field(ge=0, description="Relative daily customer footfall index.")
    competitor_shops: int = Field(ge=0, description="Number of competing bakeries nearby.")
    shelf_hours: float = Field(ge=0, le=25, description="Hours bread remains on the shelf.")
    orders_previous_day: int = Field(ge=0, description="Confirmed loaf orders from the previous day.")


class PredictionResponse(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)

    prediction: float = Field(ge=0, description="Predicted daily bread sales in loaves (clipped at zero).")
    model_version: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)] = Field(
        description="Active model version identifier."
    )
    mode: Literal["champion", "demo"] = Field(description="Serving mode used to generate the prediction.")
