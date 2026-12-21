# Image for untrusted code: generated repairs and uploaded training files.
# It holds nothing of ours: no source code, no keys, no data. The limits (no network,
# read-only root, no capabilities, memory / CPU / time) are set at run time in
# shagent/repairs/isolation.py.
FROM python:3.12-slim
RUN pip install --no-cache-dir "numpy>=1.26" "pandas>=2.1" "pyarrow>=14" \
    "scikit-learn>=1.4" "pillow>=10"
USER 65534:65534
WORKDIR /work
