from pydantic import BaseModel, Field

from app.llm.schemas import ModelRef


class SummarizeRequest(ModelRef):
    text: str
    language: str = Field(default="vi", description="Language code: vi, en, ...")


class SummarizeResponse(BaseModel):
    summary_text: str
    model_name: str
    prompt_version: str
