from fastapi import APIRouter, Depends

from app.api.deps import verify_api_key
from app.llm.models import check_model
from app.llm.schemas import ModelCheckResponse, ModelRef

router = APIRouter(dependencies=[Depends(verify_api_key)])


@router.post("/models/check", response_model=ModelCheckResponse)
def check(req: ModelRef):
    problem = check_model(req.provider, req.model_name)
    return ModelCheckResponse(available=problem is None, detail=problem)
