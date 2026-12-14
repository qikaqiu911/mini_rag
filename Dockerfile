FROM python:3.12-slim

WORKDIR /app

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1

# 国内构建用镜像源，海外可删掉 -i 参数
COPY requirements.txt .
RUN pip install -i https://mirrors.aliyun.com/pypi/simple -r requirements.txt

COPY app ./app
COPY web ./web
COPY scripts ./scripts
COPY data/raw ./data/raw
COPY data/eval ./data/eval

EXPOSE 8000

# 向量库挂载在 /app/data/chroma，由 volume 持久化
CMD ["uvicorn", "app.api:app", "--host", "0.0.0.0", "--port", "8000"]
