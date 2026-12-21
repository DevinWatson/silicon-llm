"""SiliconLLM v5.0 Trace-Once Metal 4 ICB Graph Compiler & 2027 Post-AR Accelerators."""
from __future__ import annotations

from compiler.graph_ir import (
    CANONICAL_OPS,
    IROp,
    IRNode,
    SiliconGraphIR,
    TensorSpec,
)
from compiler.mlx_tracer import (
    CompiledOpaqueNode,
    GGUFInspector,
    SiliconUniversalCompiler,
    discover_mlx_lm_architectures,
)
from compiler.post_ar_ops import (
    ContinuousDepthBatcher,
    DStreamerDiffusionEngine,
    DStreamerStats,
    SLCLoopedEngine,
    SsmDeltaNetRunner,
    TernaryHadamardEngine,
)

__all__ = [
    "CANONICAL_OPS",
    "IROp",
    "IRNode",
    "TensorSpec",
    "SiliconGraphIR",
    "CompiledOpaqueNode",
    "GGUFInspector",
    "SiliconUniversalCompiler",
    "discover_mlx_lm_architectures",
    "DStreamerDiffusionEngine",
    "DStreamerStats",
    "SLCLoopedEngine",
    "ContinuousDepthBatcher",
    "TernaryHadamardEngine",
    "SsmDeltaNetRunner",
]
