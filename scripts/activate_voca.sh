#!/usr/bin/env bash
# Source this from the project root in Ubuntu, including in new shells.
source "$HOME/miniforge3/etc/profile.d/conda.sh" || return 1
conda activate "$HOME/miniforge3/envs/voca" || return 1
export TF_FORCE_GPU_ALLOW_GROWTH=true
export PYTHONNOUSERSITE=1
# Prefer CUDA binaries and libraries from this environment over system toolkits.
nvidia_dir="$CONDA_PREFIX/lib/python3.10/site-packages/nvidia"
if [[ -x "$nvidia_dir/cuda_nvcc/bin/ptxas" && ":$PATH:" != *":$nvidia_dir/cuda_nvcc/bin:"* ]]; then
    export PATH="$nvidia_dir/cuda_nvcc/bin:$PATH"
fi
for lib in "$nvidia_dir"/*/lib; do
    if [[ -d "$lib" && ":${LD_LIBRARY_PATH:-}:" != *":$lib:"* ]]; then
        export LD_LIBRARY_PATH="$lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    fi
done
unset lib nvidia_dir
