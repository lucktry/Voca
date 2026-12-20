#!/usr/bin/env bash
# Run from Ubuntu in WSL2. Leave the Windows and system Python installs alone.
set -euo pipefail
cd "$HOME"
base="$HOME/miniforge3"
if [[ ! -x "$base/bin/conda" ]]; then
    version=26.9.4-2
    file="Miniforge3-$version-Linux-x86_64.sh"
    sha256=bbaf16b3897da24c4be50315934ba74848f617b4495982841d6a0a60e0edbbdf
    installer=$(mktemp --suffix=.sh)
    trap 'rm -f -- "$installer"' EXIT
    curl --fail --location --retry 3 --connect-timeout 20 --silent --show-error \
        "https://github.com/conda-forge/miniforge/releases/download/$version/$file" -o "$installer"
    echo "$sha256  $installer" | sha256sum -c -
    bash "$installer" -b -p "$base"
fi
"$base/bin/conda" --version
env_dir="$base/envs/voca"
if [[ ! -x "$env_dir/bin/python" ]]; then
    "$base/bin/conda" create --quiet --yes --prefix "$env_dir" \
        --override-channels -c conda-forge python=3.10 pip
fi
"$env_dir/bin/python" -c 'import sys; print(sys.executable, sys.version); assert sys.version_info[:2] == (3, 10)'
