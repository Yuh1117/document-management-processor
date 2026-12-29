from fastapi import APIRouter, Depends

from app.api.deps import get_summarize_service, verify_api_key
from app.summarize.schemas import SummarizeRequest, SummarizeResponse
from app.summarize.service import SummarizeService

router = APIRouter(dependencies=[Depends(verify_api_key)])


@router.post("/summarize", response_model=SummarizeResponse)
def summarize(
    req: SummarizeRequest,
    summarize_service: SummarizeService = Depends(get_summarize_service),
):
    result = summarize_service.summarize(
        req.text, req.provider, req.model_name, req.language
    )
    return SummarizeResponse(**result)
