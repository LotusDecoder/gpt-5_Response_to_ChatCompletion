FROM python:3.12-slim

LABEL name="gpt-5_Response_to_ChatCompletion" \
      version="1.0.0" \
      description=""

# 设置时区
ENV TZ=Asia/Shanghai
RUN ln -snf /usr/share/zoneinfo/$TZ /etc/localtime && echo $TZ > /etc/timezone

WORKDIR /workspace

COPY requirements.txt .
COPY start.sh .

# 安装系统依赖
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    git \
    tmux \
    && rm -rf /var/lib/apt/lists/*

# 安装 Python 包
RUN pip install --no-cache-dir -r requirements.txt 

# 设置启动脚本权限
RUN chmod +x start.sh

# 设置容器启动命令
CMD ["./start.sh"]
