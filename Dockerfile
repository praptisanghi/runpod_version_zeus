# Pure-RL Zeus trainer. One image for RunPod, GCP (Compute Engine / GKE) or any NVIDIA box.
#   docker build -t zeus-pure-rl .
#   docker run --rm --gpus all --shm-size=8g -v $PWD/runs:/workspace/runs -e STEPS=20000000 zeus-pure-rl
# Code lives in /opt (a volume mounted at /workspace, as RunPod does, would hide it); runs go to
# /workspace/runs.  CPU-only box: build with --build-arg BASE_IMAGE=python:3.12-slim and
# add `pip install torch --index-url https://download.pytorch.org/whl/cpu` (see README).
#
# Base image: CUDA 12.8 build of torch, needed for RunPod's Blackwell GPUs (RTX 5090, B200) and
# still fine on Ampere/Ada/Hopper (A40, RTX 4090, L40S, H100). Needs host driver >= 570;
# for older RunPod hosts, filter by CUDA version in the deploy UI or pass an older BASE_IMAGE.
ARG BASE_IMAGE=pytorch/pytorch:2.7.1-cuda12.8-cudnn9-runtime
FROM ${BASE_IMAGE}
ENV PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 RUNS_DIR=/workspace/runs \
    DEBIAN_FRONTEND=noninteractive
# openssh-server: RunPod "Connect -> SSH over exposed TCP" (key comes from $PUBLIC_KEY at start).
# MuJoCo runs headless here (no rendering), so no GL libraries are needed.
RUN apt-get update && apt-get install -y --no-install-recommends openssh-server tini \
    && rm -rf /var/lib/apt/lists/* \
    && sed -i 's/^#\?PermitRootLogin.*/PermitRootLogin prohibit-password/; s/^#\?PasswordAuthentication.*/PasswordAuthentication no/' /etc/ssh/sshd_config
WORKDIR /opt/zeus-pure-rl
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
# Safety net: strip CRLF in case the build context came from a Windows checkout without .gitattributes.
RUN find . -name '*.sh' -exec sed -i 's/\r$//' {} + && chmod +x scripts/*.sh \
    && mkdir -p /workspace/runs \
    && python -c "import mujoco, stable_baselines3, torch; print('torch', torch.__version__, 'mujoco', mujoco.__version__)" \
    && python tests/golden.py check
EXPOSE 22 6006
# tini reaps the SubprocVecEnv workers and passes SIGTERM (pod Stop / spot reclaim) to the
# entrypoint, which forwards it to the trainer: it checkpoints and exits; relaunching resumes.
ENTRYPOINT ["/usr/bin/tini", "--"]
CMD ["bash", "scripts/runpod_start.sh"]
