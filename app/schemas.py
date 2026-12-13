from pydantic import BaseModel, Field


class NicheFeatures(BaseModel):
    category_slug: str = Field(..., min_length=1, examples=["Tires"])
    brand: str = Field(default="unknown", min_length=1, examples=["Нижнекамскшина"])
    min_price: float = Field(..., gt=0, examples=[53750.0])
    price_ratio_to_cat: float = Field(default=1.0, gt=0, examples=[1.25])
    rating: float = Field(default=0.0, ge=0.0, le=5.0, examples=[4.8])
    reviews_count: int = Field(default=0, ge=0, examples=[17])
    reviews_gain_prev_7d: int = Field(default=0, ge=0, examples=[2])


class PredictResponse(BaseModel):
    predicted_reviews_gain_7d: float
    model_path: str
