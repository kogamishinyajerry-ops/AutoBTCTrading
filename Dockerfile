# ==========================================
# Nexus-BTC Backend Core 
# ==========================================
FROM python:3.11-slim as backend

# 设置时区及无缓冲终端
ENV TZ=UTC PATH="/app/venv/bin:$PATH" PYTHONUNBUFFERED=1

WORKDIR /app/backend

# 安装编译依赖 (针对 C++ 扩展如 numpy, lightgbm, ccyx)
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# 先复印需求清单以利用 Docker 构建缓存
COPY backend/requirements.txt .
RUN python -m venv /app/venv && \
    pip install --no-cache-dir -r requirements.txt

# 复制代码体
COPY backend /app/backend
# 确保 PYTHONPATH 能找到 core 目录
ENV PYTHONPATH="/app"

# 默认启动协调中心 (Orchestrator) 
CMD ["python", "main.py"]

# ==========================================
# Nexus-BTC Frontend Cockpit
# ==========================================
FROM node:20-alpine as frontend

WORKDIR /app/frontend

COPY frontend-latest/package.json frontend-latest/package-lock.json ./
RUN npm ci --legacy-peer-deps

COPY frontend-latest .
# 生产级 Next.js 构建
RUN npm run build

# 暴露 3000 端口
EXPOSE 3000

CMD ["npm", "start"]
