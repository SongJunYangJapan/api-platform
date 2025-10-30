FROM tiangolo/uvicorn-gunicorn-fastapi:python3.11

WORKDIR /app

COPY ./app /app/app
COPY ./pyproject.toml ./poetry.lock* /app/

RUN python3 -m pip install --upgrade pip \
    && pip install  --no-cache-dir -i https://pypi.tuna.tsinghua.edu.cn/simple  "marshmallow<4.0" "pymilvus==2.4.0" fastapi uvicorn pandas sentence-transformers torch openpyxl

# ==========================
# 复制本地模型到镜像
# ==========================
# 假设你本地模型在 ./models/BAAI/bge-large-zh-v1.5
COPY ./models /app/models

# 可选：设置 HF_HOME 指向镜像内模型目录
ENV HF_HOME=/app/models
ENV TRANSFORMERS_OFFLINE=1
ENV SENTENCE_TRANSFORMERS_HOME=/app/models

EXPOSE 80
CMD ["/start-reload.sh"]
