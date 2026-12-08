#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

DEBUG=0
for arg in "$@"; do
    case "$arg" in
        --debug) DEBUG=1 ;;
        *) echo "Unknown build flag: $arg" >&2; exit 1 ;;
    esac
done

mkdir -p shaders/spv build

echo "[build] Compiling GLSL compute shaders -> SPIR-V (Vulkan 1.3)..."
shopt -s nullglob
shader_count=0
for src in shaders/*.comp; do
    base="$(basename "$src" .comp)"
    out="shaders/spv/${base}.spv"
    if [[ ! -f "$out" || "$src" -nt "$out" || "shaders/common.glsl" -nt "$out" ]]; then
        glslangValidator -V --target-env vulkan1.3 -Ishaders "$src" -o "$out"
    fi
    shader_count=$((shader_count + 1))
    # Multi-token (B<=4, weight-reusing) variant of every gemv_* kernel -> gemv4_*.spv
    if [[ "$base" == gemv_* ]]; then
        out4="shaders/spv/gemv4_${base#gemv_}.spv"
        if [[ ! -f "$out4" || "$src" -nt "$out4" || "shaders/common.glsl" -nt "$out4" ]]; then
            glslangValidator -V --target-env vulkan1.3 -Ishaders -DGEMV_NB=4 "$src" -o "$out4"
        fi
        shader_count=$((shader_count + 1))
    fi
done
echo "[build] Compiled/verified ${shader_count} shaders."

if [[ -f src/cpu/avx2_kernels.c ]]; then
    echo "[build] Compiling Zen 3 AVX2 C kernels..."
    if [[ "$DEBUG" == "1" ]]; then
        gcc -O2 -g -march=znver3 -mavx2 -mfma -mf16c -Wall -Wextra -c src/cpu/avx2_kernels.c -o build/avx2_kernels.o
    else
        gcc -O3 -march=znver3 -mavx2 -mfma -mf16c -fno-math-errno -Wall -Wextra -c src/cpu/avx2_kernels.c -o build/avx2_kernels.o
    fi
    ar rcs build/libavx2_kernels.a build/avx2_kernels.o
fi

echo "[build] Building Odin binary -> ./chud..."
if [[ "$DEBUG" == "1" ]]; then
    odin build src -out:chud -debug -o:minimal -extra-linker-flags:"-lm -lpthread"
else
    odin build src -out:chud -o:speed -no-bounds-check -extra-linker-flags:"-lm -lpthread"
fi

echo "[build] Done: $ROOT/chud"
