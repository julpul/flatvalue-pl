"""Request and response schemas shared by the API and the UI."""

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from flatvalue.data.contract import (
    AREA_BOUNDS,
    CENTRE_DISTANCE_BOUNDS,
    FEATURE_COLUMNS,
    FLOOR_BOUNDS,
    FLOOR_COUNT_BOUNDS,
    MAX_BUILD_YEAR,
    MIN_BUILD_YEAR,
    POI_DISTANCE_BOUNDS,
    ROOMS_BOUNDS,
    Bounds,
    City,
)


def _ranged(bounds: Bounds, description: str, default: Any = ...) -> Any:
    lower = "gt" if bounds.min_exclusive else "ge"
    return Field(
        default,
        description=description,
        le=bounds.max_value,
        **{lower: bounds.min_value},
    )


def _poi_distance(description: str) -> Any:
    return _ranged(
        POI_DISTANCE_BOUNDS,
        f"{description} in km. Optional: the feature builder imputes it.",
        default=None,
    )


class ApartmentFeatures(BaseModel):
    """Input of ``POST /predict``: what a user knows about an apartment."""

    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "example": {
                "city": "krakow",
                "square_meters": 52.0,
                "rooms": 3,
                "floor": 4,
                "floor_count": 10,
                "build_year": 1975,
                "centre_distance": 2.5,
                "school_distance": 0.7,
                "clinic_distance": 1.2,
                "post_office_distance": 0.4,
                "kindergarten_distance": 0.5,
                "restaurant_distance": 0.3,
                "college_distance": 3.1,
                "pharmacy_distance": 0.8,
                "has_parking_space": True,
                "has_balcony": False,
                "has_elevator": True,
            }
        },
    )

    city: City = Field(description="City, one of the 15 cities in the dataset.")
    square_meters: float = _ranged(AREA_BOUNDS, "Usable area in m2.")
    rooms: int = _ranged(ROOMS_BOUNDS, "Number of rooms.")
    floor: int = _ranged(FLOOR_BOUNDS, "Floor of the apartment, 0 = ground floor.")
    floor_count: int | None = _ranged(
        FLOOR_COUNT_BOUNDS, "Number of floors in the building.", default=None
    )
    build_year: int = Field(
        ge=MIN_BUILD_YEAR,
        le=MAX_BUILD_YEAR,
        description="Year the building was completed.",
    )
    centre_distance: float = _ranged(
        CENTRE_DISTANCE_BOUNDS, "Distance to the city centre in km."
    )
    school_distance: float | None = _poi_distance("Distance to the nearest school")
    clinic_distance: float | None = _poi_distance("Distance to the nearest clinic")
    post_office_distance: float | None = _poi_distance(
        "Distance to the nearest post office"
    )
    kindergarten_distance: float | None = _poi_distance(
        "Distance to the nearest kindergarten"
    )
    restaurant_distance: float | None = _poi_distance(
        "Distance to the nearest restaurant"
    )
    college_distance: float | None = _poi_distance("Distance to the nearest college")
    pharmacy_distance: float | None = _poi_distance("Distance to the nearest pharmacy")
    has_parking_space: bool = Field(description="Parking space included.")
    has_balcony: bool = Field(description="Apartment has a balcony.")
    has_elevator: bool = Field(description="Building has an elevator.")

    @model_validator(mode="after")
    def _floor_within_building(self) -> "ApartmentFeatures":
        if self.floor_count is not None and self.floor > self.floor_count:
            raise ValueError(
                f"floor ({self.floor}) cannot be above floor_count "
                f"({self.floor_count})"
            )
        return self


class FeatureContribution(BaseModel):
    """SHAP contribution of one feature to a single prediction."""

    feature: str = Field(description="Feature name from the data contract.")
    value: float = Field(description="Contribution to the price in PLN (+/-).")

    @field_validator("feature")
    @classmethod
    def _known_feature(cls, name: str) -> str:
        if name not in FEATURE_COLUMNS:
            raise ValueError(f"{name!r} is not a model feature")
        return name


class PredictionResponse(BaseModel):
    """Output of ``POST /predict``; base price + contributions = price."""

    request_id: str = Field(
        description="Identifier of this prediction, also written to the log (T17)."
    )
    price_pln: float = Field(gt=0, description="Estimated total price in PLN.")
    model_version: str = Field(description="Model Registry version that answered.")
    data_version: str = Field(description="Hash of the training data (T08).")
    base_price_pln: float | None = Field(
        default=None,
        description="SHAP base value: average prediction on the training data.",
    )
    contributions: list[FeatureContribution] = Field(
        default_factory=list,
        description="SHAP contributions in PLN, sorted by absolute value.",
    )


class ModelInfo(BaseModel):
    """Output of ``GET /model-info``: which model serves predictions."""

    model_name: str = Field(description="Name in the MLflow Model Registry.")
    model_version: str = Field(description="Registry version number.")
    alias: str = Field(description="Registry alias, e.g. `champion`.")
    data_version: str = Field(description="Hash of the training data (T08).")
    metrics: dict[str, float] = Field(
        default_factory=dict, description="Evaluation metrics, e.g. MAE, MAPE."
    )


class HealthResponse(BaseModel):
    """Output of ``GET /health``."""

    status: Literal["ok"] = "ok"
    model_loaded: bool = Field(description="Whether a model is ready to predict.")
