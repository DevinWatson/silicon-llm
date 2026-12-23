#!/bin/sh
set -e
cd "$(dirname "$0")"

# Auto-resolve Python interpreter with `mlx` installed
if [ -n "${PYTHON:-}" ] && [ -x "${PYTHON}" ]; then
  PY_BIN="${PYTHON}"
elif [ -n "${VIRTUAL_ENV:-}" ] && [ -x "${VIRTUAL_ENV}/bin/python" ]; then
  PY_BIN="${VIRTUAL_ENV}/bin/python"
elif [ -x "../.venv/bin/python" ]; then
  PY_BIN="../.venv/bin/python"
else
  PY_BIN="$(command -v python3)"
fi

MLX_DIR=$("${PY_BIN}" -c "import mlx; print(list(mlx.__path__)[0])")

# Portable Apple Silicon CPU tuning across M1..M5 and A18/A19 (MacBook Neo) families
BRAND=$(sysctl -n machdep.cpu.brand_string 2>/dev/null || echo "Apple")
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

clang++ -O3 -std=c++20 ${MCPU_FLAG} -DACCELERATE_NEW_LAPACK -framework Accelerate -dynamiclib \
  -Wl,-install_name,@rpath/libfast_gptq.dylib \
  fast_gptq.cpp -o libfast_gptq.dylib

clang++ -O3 -std=c++20 ${MCPU_FLAG} -dynamiclib \
  -Wl,-install_name,@rpath/libuma_engram.dylib \
  uma_engram.cpp -o libuma_engram.dylib

clang++ -O3 -std=c++20 ${MCPU_FLAG} -fPIC -shared \
  -Wl,-install_name,@rpath/libsilicon_engine.dylib \
  -I"${MLX_DIR}/include" \
  -L"${MLX_DIR}/lib" \
  -Wl,-rpath,"${MLX_DIR}/lib" \
  -Wl,-rpath,@loader_path \
  -lmlx -L. -luma_engram \
  silicon_engine.cpp -o libsilicon_engine.dylib

clang++ -O3 -std=c++20 ${MCPU_FLAG} -fobjc-arc -shared \
  -Wl,-install_name,@rpath/libioreport_telemetry.dylib \
  -framework Foundation -framework Metal -framework IOKit -L/usr/lib -lIOReport \
  ioreport_telemetry.mm -o libioreport_telemetry.dylib

clang++ -O3 -std=c++20 ${MCPU_FLAG} -fPIC -shared \
  -Wl,-install_name,@rpath/libsilicon_rdma.dylib \
  -I"${MLX_DIR}/include" \
  -I"${MLX_DIR}/include/mlx/distributed/jaccl/lib" \
  -L"${MLX_DIR}/lib" \
  -Wl,-rpath,"${MLX_DIR}/lib" \
  -Wl,-rpath,@loader_path \
  -lmlx -ljaccl \
  silicon_rdma.cpp -o libsilicon_rdma.dylib

clang++ -O3 -std=c++20 -fobjc-arc -shared \
  -Wl,-install_name,@rpath/libane_eagle.dylib \
  -framework Foundation -framework CoreML -framework IOSurface -framework CoreVideo -framework Metal \
  ane_bridge.mm -o libane_eagle.dylib

clang++ -O3 -std=c++20 -fobjc-arc -shared \
  -Wl,-install_name,@rpath/libmetal4_v4.dylib \
  -framework Foundation -framework Metal \
  metal4_v4_runtime.mm -o libmetal4_v4.dylib

clang++ -O3 -std=c++20 -fobjc-arc -shared \
  -Wl,-install_name,@rpath/libbitplane_spec.dylib \
  -framework Foundation -framework Metal \
  bitplane_self_spec.mm -o libbitplane_spec.dylib

clang++ -O3 -std=c++20 ${MCPU_FLAG} -dynamiclib \
  -Wl,-install_name,@rpath/libgrammar_spec.dylib \
  grammar_spec.cpp -o libgrammar_spec.dylib

clang++ -O3 -std=c++20 ${MCPU_FLAG} -dynamiclib \
  -Wl,-install_name,@rpath/libgguf_loader.dylib \
  gguf_loader.cpp -o libgguf_loader.dylib

clang++ -O3 -std=c++20 -fobjc-arc -shared \
  -Wl,-install_name,@rpath/libicb_graph_runner.dylib \
  -framework Foundation -framework Metal \
  icb_graph_runner.mm -o libicb_graph_runner.dylib

clang++ -O3 -std=c++20 -fobjc-arc -shared \
  -Wl,-install_name,@rpath/libnvme_streamer.dylib \
  -framework Foundation -framework Metal \
  nvme_expert_streamer.mm -o libnvme_streamer.dylib

if xcrun --show-sdk-path 2>/dev/null | xargs -I{} test -d "{}/System/Library/Frameworks/CoreAI.framework"; then
  xcrun swiftc -O -whole-module-optimization -parse-as-library -emit-library \
    -Xlinker -install_name -Xlinker @rpath/libcoreai_ane.dylib \
    -framework Foundation -framework Metal -framework CoreAI \
    coreai_ane_bridge.swift -o libcoreai_ane.dylib
  COREAI_BUILT="libcoreai_ane.dylib"
else
  COREAI_BUILT=""
fi

echo "Built native Apple Silicon v5.4 dylibs (${BRAND}, ${MCPU_FLAG}) in $(pwd):"
ls -lh libfast_gptq.dylib libuma_engram.dylib libsilicon_engine.dylib libioreport_telemetry.dylib libsilicon_rdma.dylib libane_eagle.dylib libmetal4_v4.dylib libbitplane_spec.dylib libgrammar_spec.dylib libgguf_loader.dylib libicb_graph_runner.dylib libnvme_streamer.dylib ${COREAI_BUILT}
