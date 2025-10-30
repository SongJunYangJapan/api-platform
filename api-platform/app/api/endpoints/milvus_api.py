import logging
from typing import Optional
from fastapi import FastAPI, APIRouter, Form, HTTPException
from pydantic import BaseModel
from . import milvus_client

router = APIRouter()
from app.core.logger import logger

# ==== 请求 & 响应模型直接写这里 ====
class QueryRequest(BaseModel):
    id: int

class SearchRequest(BaseModel):
    vector: list[float]
    top_k: int = 3

@router.post("/init")
def init_collection():
    msg = milvus_client.init_collection()
    logger.info(msg)
    return {"message": msg}

# 用于 JSON 上传
class SearchRequest(BaseModel):
    text: str
    top_k: Optional[int] = 1  # 默认值 1

# 接口函数
@router.post("/simple/search")
def search(
    text: str = Form(None), 
    req: SearchRequest = None
):
    # 优先使用 JSON
    query_text = req.text if req else text
    top_k = req.top_k if req else 1

    results = milvus_client.search_simple_similar_text(query_text, top_k)
    return {"results": results}

@router.post("/common/search")
def search(
    text: str = Form(None), 
    req: SearchRequest = None
):
    # 优先使用 JSON
    query_text = req.text if req else text
    top_k = req.top_k if req else 1

    results = milvus_client.search_common_similar_text(query_text, top_k)
    return {"results": results}