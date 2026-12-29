import logging

from fastapi import HTTPException

from app.core.constants import DEFAULT_LANG
from app.llm.models import model_label
from app.summarize.pipeline import generate_summary
from app.summarize.prompts import SUMMARY_PROMPT_VERSION

logger = logging.getLogger(__name__)


class SummarizeService:
    def summarize(
        self, text: str, provider: str, model: str, language: str = DEFAULT_LANG
    ) -> dict:
        if not text or not text.strip():
            raise HTTPException(status_code=400, detail="Text must not be empty")

        try:
            result = generate_summary(provider, model, text, language)
        except Exception as e:
            logger.error("Summarization failed: %s", e)
            raise HTTPException(
                status_code=502, detail=f"LLM error ({provider}): {str(e)}"
            )

        return {
            "summary_text": result.summary_text,
            "model_name": model_label(provider, model),
            "prompt_version": SUMMARY_PROMPT_VERSION,
            "usage": result.usage.as_dict(),
        }


summarize_service = SummarizeService()
