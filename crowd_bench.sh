#!/usr/bin/env bash
# =============================================================================
# SiliconLLM Crowdsourced Apple Silicon & Cluster Benchmark + Profiling Kit
# =============================================================================
# One-command bootstrap & runner for ANY Apple Silicon Mac (M1..M5 Base/Pro/Max/Ultra,
# 8 GiB - 512 GiB UMA) or multi-Mac cluster (Thunderbolt 4/5 IP, TB5 RDMA, Ethernet).
#
# Usage examples:
#   ./crowd_bench.sh                                     # Auto-tiered local run
#   ./crowd_bench.sh --quick --submit-issue              # ~60s run + GitHub Issue
#   ./crowd_bench.sh --full --submit-pr                  # Full suite + GitHub PR
#   ./crowd_bench.sh --cluster mini2.local,mini3.local   # Multi-Mac cluster profile
#   ./crowd_bench.sh --compare-installed                 # Also benchmark ollama / llama-bench
#   ./crowd_bench.sh --dry-run                           # Preview plan without downloading/running
# =============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
NATIVE_DIR="${SCRIPT_DIR}/native"
VENV_DIR="${SCRIPT_DIR}/.venv-crowd"

# -----------------------------------------------------------------------------
# 1. Validate Apple Silicon macOS host
# -----------------------------------------------------------------------------
OS_NAME="$(uname -s)"
ARCH_NAME="$(uname -m)"
if [[ "${OS_NAME}" != "Darwin" || "${ARCH_NAME}" != "arm64" ]]; then
  echo "[ERROR] SiliconLLM crowd_bench.sh requires macOS on Apple Silicon (Darwin arm64)." >&2
  echo "        Detected: ${OS_NAME} ${ARCH_NAME}" >&2
  exit 1
fi

# -----------------------------------------------------------------------------
# 2. Parse wrapper-specific flags while forwarding all flags to Python
# -----------------------------------------------------------------------------
CUSTOM_PYTHON=""
NO_BUILD=0
DRY_RUN=0
FORWARD_ARGS=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    --python)
      if [[ $# -lt 2 ]]; then
        echo "[ERROR] --python requires a path argument" >&2
        exit 2
      fi
      CUSTOM_PYTHON="$2"
      shift 2
      ;;
    --python=*)
      CUSTOM_PYTHON="${1#*=}"
      shift
      ;;
    --no-build)
      NO_BUILD=1
      FORWARD_ARGS+=("$1")
      shift
      ;;
    --dry-run)
      DRY_RUN=1
      FORWARD_ARGS+=("$1")
      shift
      ;;
    -h|--help)
      cat <<'EOF'
SiliconLLM Crowdsourced Apple Silicon Benchmark & Profiling Kit

Usage:
  ./crowd_bench.sh [options]

Options:
  --quick                    Fast ~60s tiny-tier benchmark (0.6B / 1B)
  --full                     Full matrix including 70B on >=64 GiB or clusters
  --tier auto|tiny|small|medium|large
                             Override UMA auto-tier selection (default: auto)
  --models M1,M2,...         Comma-separated Hugging Face model IDs or local paths
  --cluster H1,H2,...        Comma-separated SSH peer hostnames/IPs (sanitized in output)
  --compare-installed        Also benchmark installed ollama / llama-bench if on PATH
  --dump-memory              Save full sanitized vmmap/footprint dumps & 20ms power/clock timeseries
  --deep-profile             Include --dump-memory + live 1ms CPU sample & xctrace Metal System Trace
  --submit-issue             Submit sanitized report as a GitHub Issue (via gh or URL+clipboard)
  --submit-pr                Submit sanitized report as a GitHub PR (clean branch + gh)
  --open-browser             Open pre-populated GitHub Issue URL in browser if gh is unavailable
  --dry-run                  Print hardware fingerprint & planned matrix without running models
  --no-build                 Skip compiling native/*.dylib targets
  --python PATH              Use an explicit Python interpreter
  --max-new-tokens N         Override decode tokens per prompt (default: 128; 64 for --quick)
  -h, --help                 Show this help message
EOF
      exit 0
      ;;
    *)
      FORWARD_ARGS+=("$1")
      shift
      ;;
  esac
done

# -----------------------------------------------------------------------------
# 3. Resolve or bootstrap Python environment with MLX + mlx-lm
# -----------------------------------------------------------------------------
python_has_mlx() {
  local py="$1"
  [[ -x "${py}" ]] && "${py}" -c "import mlx.core, mlx_lm, numpy, psutil" >/dev/null 2>&1
}

PY_BIN=""
if [[ -n "${CUSTOM_PYTHON}" ]]; then
  if [[ ! -x "${CUSTOM_PYTHON}" ]]; then
    echo "[ERROR] --python interpreter not executable: ${CUSTOM_PYTHON}" >&2
    exit 1
  fi
  PY_BIN="${CUSTOM_PYTHON}"
elif [[ -n "${VIRTUAL_ENV:-}" ]] && python_has_mlx "${VIRTUAL_ENV}/bin/python"; then
  PY_BIN="${VIRTUAL_ENV}/bin/python"
elif [[ -x "${SCRIPT_DIR}/.venv/bin/python" ]] && python_has_mlx "${SCRIPT_DIR}/.venv/bin/python"; then
  PY_BIN="${SCRIPT_DIR}/.venv/bin/python"
elif [[ -x "${VENV_DIR}/bin/python" ]] && python_has_mlx "${VENV_DIR}/bin/python"; then
  PY_BIN="${VENV_DIR}/bin/python"
elif command -v python3 >/dev/null 2>&1 && python_has_mlx "$(command -v python3)"; then
  PY_BIN="$(command -v python3)"
elif [[ "${DRY_RUN}" -eq 1 ]] && command -v python3 >/dev/null 2>&1; then
  # Allow --dry-run to work immediately even before bootstrapping .venv-crowd
  PY_BIN="$(command -v python3)"
else
  echo "[crowd_bench] Bootstrapping isolated Python environment in ${VENV_DIR}..."
  if command -v uv >/dev/null 2>&1; then
    uv venv "${VENV_DIR}"
    uv pip install --python "${VENV_DIR}/bin/python" \
      "mlx>=0.32.0" "mlx-lm>=0.32.0" numpy psutil huggingface_hub transformers
  else
    BASE_PY="$(command -v python3 || true)"
    if [[ -z "${BASE_PY}" ]]; then
      echo "[ERROR] python3 not found on PATH. Install Xcode Command Line Tools or Python 3.10+." >&2
      exit 1
    fi
    "${BASE_PY}" -m venv "${VENV_DIR}"
    "${VENV_DIR}/bin/pip" install --upgrade pip >/dev/null
    "${VENV_DIR}/bin/pip" install \
      "mlx>=0.32.0" "mlx-lm>=0.32.0" numpy psutil huggingface_hub transformers
  fi
  PY_BIN="${VENV_DIR}/bin/python"
fi

echo "[crowd_bench] Using Python: ${PY_BIN}"

# -----------------------------------------------------------------------------
# 4. Graceful per-dylib native compilation (supports M1..M5 & macOS 15..27)
# -----------------------------------------------------------------------------
BUILD_CAPS="{}"

build_target() {
  local name="$1"
  shift
  if [[ ! -f "${NATIVE_DIR}/${name}" ]] || [[ "${FORCE_REBUILD:-0}" -eq 1 ]]; then
    if (cd "${NATIVE_DIR}" && "$@") >/dev/null 2>&1; then
      echo "  [OK]   ${name}"
      return 0
    else
      echo "  [SKIP] ${name} (optional or unsupported on this macOS/Xcode toolchain)"
      return 1
    fi
  else
    echo "  [CACHED] ${name}"
    return 0
  fi
}

if [[ "${NO_BUILD}" -eq 0 && "${DRY_RUN}" -eq 0 && -d "${NATIVE_DIR}" ]]; then
  echo "[crowd_bench] Checking/building native Apple Silicon dylibs (graceful per-target fallback)..."
  BRAND="$(sysctl -n machdep.cpu.brand_string 2>/dev/null || echo "Apple")"
  CAND_CPU="native"
  case "${BRAND}" in
    *"M5"*) CAND_CPU="apple-m5" ;;
    *"M4"*) CAND_CPU="apple-m4" ;;
    *"M3"*) CAND_CPU="apple-m3" ;;
    *"M2"*) CAND_CPU="apple-m2" ;;
    *"M1"*) CAND_CPU="apple-m1" ;;
    *"A19"*) CAND_CPU="apple-a19" ;;
    *"A18"*) CAND_CPU="apple-a18" ;;
  esac

  if echo "int main(){return 0;}" | clang++ -x c++ - -mcpu="${CAND_CPU}" -o /dev/null >/dev/null 2>&1; then
    MCPU_FLAG="-mcpu=${CAND_CPU}"
  else
    MCPU_FLAG="-mcpu=apple-m1"
  fi

  MLX_DIR="$("${PY_BIN}" -c "import mlx; print(list(mlx.__path__)[0])" 2>/dev/null || true)"

  CAP_IOREPORT=false
  CAP_UMA_ENGRAM=false
  CAP_FAST_GPTQ=false
  CAP_SILICON_ENGINE=false
  CAP_ANE_EAGLE=false
  CAP_METAL4=false
  CAP_RDMA=false
  CAP_BITPLANE=false
  CAP_GRAMMAR=false
  CAP_GGUF=false
  CAP_ICB=false
  CAP_NVME=false

  if build_target "libioreport_telemetry.dylib" \
    clang++ -O3 -std=c++20 -fobjc-arc -shared \
      -Wl,-install_name,@rpath/libioreport_telemetry.dylib \
      -framework Foundation -framework Metal -framework IOKit -L/usr/lib -lIOReport \
      ioreport_telemetry.mm -o libioreport_telemetry.dylib; then
    CAP_IOREPORT=true
  fi

  if build_target "libuma_engram.dylib" \
    clang++ -O3 -std=c++20 ${MCPU_FLAG} -dynamiclib \
      -Wl,-install_name,@rpath/libuma_engram.dylib \
      uma_engram.cpp -o libuma_engram.dylib; then
    CAP_UMA_ENGRAM=true
  fi

  if build_target "libfast_gptq.dylib" \
    clang++ -O3 -std=c++20 ${MCPU_FLAG} -DACCELERATE_NEW_LAPACK -framework Accelerate -dynamiclib \
      -Wl,-install_name,@rpath/libfast_gptq.dylib \
      fast_gptq.cpp -o libfast_gptq.dylib; then
    CAP_FAST_GPTQ=true
  fi

  if [[ -n "${MLX_DIR}" && "${CAP_UMA_ENGRAM}" == "true" ]]; then
    if build_target "libsilicon_engine.dylib" \
      clang++ -O3 -std=c++20 ${MCPU_FLAG} -fPIC -shared \
        -Wl,-install_name,@rpath/libsilicon_engine.dylib \
        -I"${MLX_DIR}/include" -L"${MLX_DIR}/lib" \
        -Wl,-rpath,"${MLX_DIR}/lib" -Wl,-rpath,@loader_path \
        -lmlx -L. -luma_engram \
        silicon_engine.cpp -o libsilicon_engine.dylib; then
      CAP_SILICON_ENGINE=true
    fi
  fi

  if build_target "libane_eagle.dylib" \
    clang++ -O3 -std=c++20 -fobjc-arc -shared \
      -Wl,-install_name,@rpath/libane_eagle.dylib \
      -framework Foundation -framework CoreML -framework IOSurface -framework CoreVideo -framework Metal \
      ane_bridge.mm -o libane_eagle.dylib; then
    CAP_ANE_EAGLE=true
  fi

  if build_target "libbitplane_spec.dylib" \
    clang++ -O3 -std=c++20 -fobjc-arc -shared \
      -Wl,-install_name,@rpath/libbitplane_spec.dylib \
      -framework Foundation -framework Metal \
      bitplane_self_spec.mm -o libbitplane_spec.dylib; then
    CAP_BITPLANE=true
  fi

  # Optional Metal 4 (<metal_tensor> / MTLLanguageVersion4_0) — gracefully skipped on M1-M4 / macOS 15
  if build_target "libmetal4_v4.dylib" \
    clang++ -O3 -std=c++20 -fobjc-arc -shared \
      -Wl,-install_name,@rpath/libmetal4_v4.dylib \
      -framework Foundation -framework Metal \
      metal4_v4_runtime.mm -o libmetal4_v4.dylib; then
    CAP_METAL4=true
  fi

  # Optional Thunderbolt 5 RDMA (jaccl/librdma) — gracefully skipped when headers/libs absent
  if [[ -n "${MLX_DIR}" ]]; then
    if build_target "libsilicon_rdma.dylib" \
      clang++ -O3 -std=c++20 ${MCPU_FLAG} -fPIC -shared \
        -Wl,-install_name,@rpath/libsilicon_rdma.dylib \
        -I"${MLX_DIR}/include" -I"${MLX_DIR}/include/mlx/distributed/jaccl/lib" \
        -L"${MLX_DIR}/lib" -Wl,-rpath,"${MLX_DIR}/lib" -Wl,-rpath,@loader_path \
        -lmlx -ljaccl \
        silicon_rdma.cpp -o libsilicon_rdma.dylib; then
      CAP_RDMA=true
    fi
  fi

  if build_target "libgrammar_spec.dylib" \
    clang++ -O3 -std=c++20 ${MCPU_FLAG} -dynamiclib \
      -Wl,-install_name,@rpath/libgrammar_spec.dylib \
      grammar_spec.cpp -o libgrammar_spec.dylib; then
    CAP_GRAMMAR=true
  fi

  if build_target "libgguf_loader.dylib" \
    clang++ -O3 -std=c++20 ${MCPU_FLAG} -dynamiclib \
      -Wl,-install_name,@rpath/libgguf_loader.dylib \
      gguf_loader.cpp -o libgguf_loader.dylib; then
    CAP_GGUF=true
  fi

  if build_target "libicb_graph_runner.dylib" \
    clang++ -O3 -std=c++20 -fobjc-arc -shared \
      -Wl,-install_name,@rpath/libicb_graph_runner.dylib \
      -framework Foundation -framework Metal \
      icb_graph_runner.mm -o libicb_graph_runner.dylib; then
    CAP_ICB=true
  fi

  if build_target "libnvme_streamer.dylib" \
    clang++ -O3 -std=c++20 -fobjc-arc -shared \
      -Wl,-install_name,@rpath/libnvme_streamer.dylib \
      -framework Foundation -framework Metal \
      nvme_expert_streamer.mm -o libnvme_streamer.dylib; then
    CAP_NVME=true
  fi

  BUILD_CAPS="{\"mcpu_flag\":\"${MCPU_FLAG}\",\"libioreport_telemetry\":${CAP_IOREPORT},\"libuma_engram\":${CAP_UMA_ENGRAM},\"libfast_gptq\":${CAP_FAST_GPTQ},\"libsilicon_engine\":${CAP_SILICON_ENGINE},\"libane_eagle\":${CAP_ANE_EAGLE},\"libbitplane_spec\":${CAP_BITPLANE},\"libmetal4_v4\":${CAP_METAL4},\"libsilicon_rdma\":${CAP_RDMA},\"libgrammar_spec\":${CAP_GRAMMAR},\"libgguf_loader\":${CAP_GGUF},\"libicb_graph_runner\":${CAP_ICB},\"libnvme_streamer\":${CAP_NVME}}"
fi

export SILICON_BUILD_CAPS_JSON="${BUILD_CAPS}"

# -----------------------------------------------------------------------------
# 5. Launch Python community benchmark & profiling orchestrator
# -----------------------------------------------------------------------------
exec "${PY_BIN}" "${SCRIPT_DIR}/benchmarks/community_bench.py" "${FORWARD_ARGS[@]}"
