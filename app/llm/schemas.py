from typing import Literal

from pydantic import BaseModel, Field


class ModelRef(BaseModel):
    """The model to use; the backend chooses it and sends it with every request."""

    provider: Literal["openai", "ollama"]
    model_name: str = Field(min_length=1)


class ModelCheckResponse(BaseModel):
    available: bool
    detail: str | None = Field(default=None, description="Why the model cannot be used")
