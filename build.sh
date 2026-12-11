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
    if [[ ! -f "$out" || "$src" -nt "$out" || "shaders/common.glsl" -nt "$out" || "shaders/gemv_main.glsl" -nt "$out" ]]; then
        glslangValidator -V --target-env vulkan1.3 -Ishaders "$src" -o "$out"
    fi
    shader_count=$((shader_count + 1))
    # Every gemv_<fmt> also yields (all with 4 tokens per workgroup, see shaders/gemv_main.glsl):
    #   gemv4_<fmt>  multi-token gemv | moe_gu_<fmt> fused gate+up+SwiGLU | moe_dn_<fmt> fused down
    #   moe_gu1_/moe_dn1_ are the 1-token-per-group variants (groups hit by a single token)
    if [[ "$base" == gemv_* ]]; then
        fmt="${base#gemv_}"
        variants=("gemv4:-DGEMV_NB=4")
        case "$fmt" in
            q8_0|q4_k|q5_k|q6_k|iq4_xs|iq3_xxs|iq3_s|iq2_xs|iq2_s)
                variants+=("moe_gu:-DGEMV_NB=4 -DMOE_GU" "moe_dn:-DGEMV_NB=4 -DMOE_DN" \
                           "moe_gu1:-DGEMV_NB=1 -DMOE_GU" "moe_dn1:-DGEMV_NB=1 -DMOE_DN")
                ;;
        esac
        for variant in "${variants[@]}"; do
            vname="${variant%%:*}"
            vdefs="${variant#*:}"
            outv="shaders/spv/${vname}_${fmt}.spv"
            if [[ ! -f "$outv" || "$src" -nt "$outv" || "shaders/common.glsl" -nt "$outv" || "shaders/gemv_main.glsl" -nt "$outv" ]]; then
                # shellcheck disable=SC2086
                glslangValidator -V --target-env vulkan1.3 -Ishaders $vdefs "$src" -o "$outv"
            fi
            shader_count=$((shader_count + 1))
        done
    fi
    # exl3_gemv -> exl3_gemv_k*_* (1 token/workgroup) and exl3_gemv4_k*_* (4 tokens);
    # exl3_gemm -> exl3_gemm_k*_* (32 tokens, prefill). Both include shaders/exl3_common.glsl.
    if [[ "$base" == "exl3_gemv" || "$base" == "exl3_gemm" ]]; then
        if [[ "$base" == "exl3_gemv" ]]; then nb_pairs=("exl3_gemv:1" "exl3_gemv4:4"); else nb_pairs=("exl3_gemm:32"); fi
        for cb in "mcg:1" "mul1:2"; do
            cbname="${cb%%:*}"
            cbid="${cb#*:}"
            for ka in 2 3 4 6 8; do
                for nb_pair in "${nb_pairs[@]}"; do
                    vname="${nb_pair%%:*}"
                    nb="${nb_pair#*:}"
                    outv="shaders/spv/${vname}_k${ka}_${cbname}.spv"
                    if [[ ! -f "$outv" || "$src" -nt "$outv" || "shaders/exl3_common.glsl" -nt "$outv" ]]; then
                        glslangValidator -V --target-env vulkan1.3 -Ishaders -DEXL3_KA=${ka} -DEXL3_HALF=0 -DEXL3_CB=${cbid} -DEXL3_NB=${nb} "$src" -o "$outv"
                    fi
                    shader_count=$((shader_count + 1))
                done
            done
        done
    fi
done
echo "[build] Compiled/verified ${shader_count} shaders."

if [[ -f src/cpu/avx2_kernels.c ]]; then
    echo "[build] Compiling Zen 3 AVX2 C kernels..."
    objs=()
    for csrc in src/cpu/avx2_kernels.c src/cpu/avx2_exl3.c src/cpu/avx2_vision.c; do
        if [[ -f "$csrc" ]]; then
            cbase="$(basename "$csrc" .c)"
            obj="build/${cbase}.o"
            if [[ "$DEBUG" == "1" ]]; then
                gcc -O2 -g -march=znver3 -mavx2 -mfma -mf16c -Wall -Wextra -c "$csrc" -o "$obj"
            else
                gcc -O3 -march=znver3 -mavx2 -mfma -mf16c -fno-math-errno -Wall -Wextra -c "$csrc" -o "$obj"
            fi
            objs+=("$obj")
        fi
    done
    ar rcs build/libavx2_kernels.a "${objs[@]}"
fi

echo "[build] Building Odin binary -> ./chud..."
if [[ "$DEBUG" == "1" ]]; then
    odin build src -out:chud -debug -o:minimal -extra-linker-flags:"-lm -lpthread"
else
    odin build src -out:chud -o:speed -no-bounds-check -extra-linker-flags:"-lm -lpthread"
fi

echo "[build] Done: $ROOT/chud"
