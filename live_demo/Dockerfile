FROM python:3.11-slim-bookworm
RUN apt-get update && apt-get install -y --no-install-recommends libasound2 libsdl2-2.0-0 libgl1 libglib2.0-0 && rm -rf /var/lib/apt/lists/*
RUN python -m pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch==2.10.0 && python -m pip install --no-cache-dir vizdoom==1.3.3 numpy==2.4.2 Pillow==12.1.1
WORKDIR /app
COPY env env
COPY tools tools
COPY evaluate.py evaluation_data.py networks.py provenance.py ./
COPY validation/defense_20261202/build_videos.py validation/defense_20261202/
COPY validation/study_l4_20261202/heldout_all_conditions.csv.manifest.json validation/study_l4_20261202/
COPY validation/study_l4_20261202/policies/ddqn_grouped_burst25_L4_seed3.pt validation/study_l4_20261202/policies/ddqn_per_burst25_L4_seed3.pt validation/study_l4_20261202/policies/
COPY results/final/heldout/eval_heldout.csv.manifest.json results/final/heldout/
COPY results/final/checkpoints/ddqn_grouped_burst25_L4_seed0.pt results/final/checkpoints/ddqn_per_burst25_L4_seed0.pt results/final/checkpoints/
COPY live_demo/index.html live_demo/server.py live_demo/
USER 65534:65534
WORKDIR /tmp
ENV HOME=/tmp
CMD ["python", "/app/live_demo/server.py", "--host", "0.0.0.0"]
