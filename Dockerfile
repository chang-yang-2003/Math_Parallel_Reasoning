# PR_SFT_F: Budget-Aware Math Graph Planner SFT
#
# 基于 VeRL 官方 base image。用于构建自包含镜像推送到内部 registry。
# 日常使用推荐直接用 run.sh (不需要 build 镜像)。
#
# 构建:  docker build -t pr-sft-f:latest .
# 运行:  docker compose up -d && docker compose exec verl bash

FROM verlai/verl:base-verl0.5-cu126-cudnn9.8-torch2.7.1-fa2.7.4

ENV PYTHONUNBUFFERED=1
ENV HYDRA_FULL_ERROR=1
ENV HF_HUB_ENABLE_HF_TRANSFER=1
ENV HF_ENDPOINT=https://hf-mirror.com

# 额外依赖 + pin transformers<5.0
COPY requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt && rm /tmp/requirements.txt

# 安装 verl fork (--no-deps: base image 已有全部依赖)
RUN git clone --depth 1 https://github.com/bigai-nlco/Native-Parallel-Reasoner.git /opt/npr && \
    cd /opt/npr/npr-zero && \
    pip install --no-deps -e .

WORKDIR /workspace/PR_SFT_F

COPY tools/ /workspace/PR_SFT_F/tools/
COPY scripts/ /workspace/PR_SFT_F/scripts/
COPY README_sft_graph_planner.md /workspace/PR_SFT_F/

CMD ["bash"]
