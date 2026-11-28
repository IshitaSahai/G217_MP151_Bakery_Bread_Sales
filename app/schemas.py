from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class PredictionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)

    outlet: Literal["Station Road", "Mall Road", "College Gate"]
    day_type: Literal["weekday", "weekend", "festival"]
    price_rs: float = Field(ge=10)
    temp_c: float
    footfall_index: float = Field(ge=0)
    competitor_shops: int = Field(ge=0)
    shelf_hours: float = Field(ge=0, le=25)
    orders_previous_day: int = Field(ge=0)


class PredictionResponse(BaseModel):
    prediction: float
    model_version: str
    mode: Literal["champion", "demo"]
