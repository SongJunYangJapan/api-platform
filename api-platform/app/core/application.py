from fastapi import FastAPI

from app.api.endpoints import hello
from app.api.endpoints import milvus_api


def create_api():
    api = FastAPI()

    api.include_router(hello.router)
    api.include_router(milvus_api.router)

    return api
