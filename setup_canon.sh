#!/bin/bash
# Linux x64, Python 3.10. Use UV_OFFLINE=1 to replay from the local uv cache.
set -eu
env_dir=${1:?Specify a new environment directory}
if [ -e "$env_dir" ] || [ -L "$env_dir" ]; then
  echo "Choose a new environment directory" >&2
  exit 1
fi
bash "$(dirname "$0")/setup_profiles.sh" "${2:-}"
uv venv --python python3.10 "$env_dir"
uv pip install --python "$env_dir" numpy==1.26.4 scipy==1.13.1 setuptools==80.10.2 cython==3.0.12 wheel==0.48.0
uv pip install --python "$env_dir" --index-url https://download.pytorch.org/whl/cpu torch==2.5.1+cpu torchaudio==2.5.1+cpu
uv pip install --python "$env_dir" --no-build-isolation nnsvs==0.1.1 nnmnkwii==0.1.3 pyworld==0.3.5 \
  pysinsy==0.0.5 pysptk==1.0.1 hydra-core==1.3.2 omegaconf==2.3.0 librosa==0.11.0 h5py
# The reviewed wheel cache holds the binaries but not the resolver metadata.
uv pip install --python "$env_dir" --only-binary=:all: --no-deps onnx==1.17.0 onnxruntime==1.20.1 \
  flatbuffers==26.12.11 coloredlogs==15.0.1 humanfriendly==10.1
uv pip check --python "$env_dir"
