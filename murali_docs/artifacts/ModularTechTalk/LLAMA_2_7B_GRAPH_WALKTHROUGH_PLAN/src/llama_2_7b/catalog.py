"""Source catalog for the offline Llama 2 reader. No network or MAX required."""
from pathlib import Path
import hashlib
import json
import re

HERE = Path(__file__).resolve().parent
TASK = HERE.parents[1]
REPO = TASK.parents[3]
OUT = TASK / "link_htmls" / "llama_2_7b"
REVISION = "610f7111836d9a950d45ba52ec9b3e0ed589fe3f"

PATHS = {
    "heads_custom": "max/python/max/graph/ops/custom.py",
    "heads_cache_inputs": "max/python/max/nn/kv_cache/input_types.py",
    "heads_cast": "max/kernels/src/internal_utils/fp8_utils.mojo",
    "heads_complex": "Mojo/stdlib/std/complex/complex.mojo",
    "heads_simd": "Mojo/stdlib/std/simd.mojo",
    "heads_pointer": "Mojo/stdlib/std/memory/pointer.mojo",
    "heads_pdl": "max/mojo/max/gpu/primitives/grid_controls.mojo",
    "heads_cuda_targets": "max/mojo/max/_plugin/cuda/targets.mojo",
    "q_vendor_matmul": "max/kernels/src/linalg/matmul/vendor/matmul.mojo",
    "q_vendor_blas": "max/kernels/src/linalg/matmul/vendor/blas.mojo",
    "kernel_tokenizer": "max/python/max/pipelines/lib/tokenizer.py",
    "kernel_chat_encoder": "max/python/max/pipelines/lib/_chat_encoder.py",
    "kernel_serve_tokens": "max/python/max/serve/pipelines/llm.py",
    "kernel_detokenizer": "max/python/max/serve/pipelines/incremental_detokenizer.py",
    "kernel_argmax_cpu": "max/kernels/src/nn/argmaxmin.mojo",
    "arch": "max/python/max/pipelines/architectures/llama3/arch.py",
    "config": "max/python/max/pipelines/architectures/llama3/model_config.py",
    "model": "max/python/max/pipelines/architectures/llama3/model.py",
    "llama": "max/python/max/pipelines/architectures/llama3/llama3.py",
    "adapter": "max/python/max/pipelines/architectures/llama3/weight_adapters.py",
    "batch": "max/python/max/pipelines/architectures/llama3/batch_processor.py",
    "pipeline": "max/python/max/pipelines/lib/pipeline_variants/text_generation.py",
    "pipeline_utils": "max/python/max/pipelines/lib/utils.py",
    "response_utils": "max/python/max/pipelines/lib/pipeline_variants/utils.py",
    "scheduler": "max/python/max/serve/scheduler/text_generation_scheduler.py",
    "batch_constructor": "max/python/max/serve/scheduler/batch_constructor/text_batch_constructor.py",
    "spec": "max/python/max/pipelines/lib/graph_specs.py",
    "pipeline_config": "max/python/max/pipelines/lib/config/config.py",
    "model_config": "max/python/max/pipelines/lib/config/model_config.py",
    "hf": "max/python/max/pipelines/weights/hf_utils.py",
    "batch_types": "max/python/max/pipelines/lib/interfaces/batch_processor.py",
    "planner": "max/python/max/pipelines/kv_cache/memory_planner.py",
    "sampler": "max/python/max/pipelines/sampling/sampling.py",
    "sampling_processor": "max/python/max/pipelines/sampling/sampling_logits_processor.py",
    "transformer": "max/python/max/nn/transformer/transformer.py",
    "attention": "max/python/max/nn/attention/attention_with_rope.py",
    "linear": "max/python/max/nn/linear.py",
    "rope": "max/python/max/nn/rotary_embedding.py",
    "norm": "max/python/max/nn/norm/rms_norm.py",
    "rms_graph": "max/python/max/graph/ops/rms_norm.py",
    "rms_fusion": "GraphCompiler/lib/MODialect/Patterns/Fusion.cpp",
    "rms_numerics": "Mojo/stdlib/std/utils/numerics.mojo",
    "rms_fused_residual": "max/kernels/src/state_space/rms_norm_fused_residual.mojo",
    "kv": "max/python/max/nn/kv_cache/cache_params.py",
    "attn_metadata": "max/python/max/nn/kv_cache/utils.py",
    "kernels": "max/python/max/nn/kernels.py",
    "graph": "max/python/max/graph/graph.py",
    "graph_value": "max/python/max/graph/value.py",
    "graph_constant": "max/python/max/graph/ops/constant.py",
    "graph_gather": "max/python/max/graph/ops/gather.py",
    "q_graph_concat": "max/python/max/graph/ops/concat.py",
    "q_graph_transpose": "max/python/max/graph/ops/transpose.py",
    "mojo_materialization": "Mojo/docs/site/manual/metaprogramming/materialization.mdx",
    "mojo_materialize": "Mojo/stdlib/std/builtin/value.mojo",
    "mojo_copyable": "Mojo/stdlib/std/traits/copyable.mojo",
    "mojo_simd_length": "Mojo/stdlib/std/builtin/simd_length.mojo",
    "mojo_register_abi": "Mojo/docs/compiler/overviews/LifeOfMojoRegPassableArgs.md",
    "mojo_fn_declarations": "Mojo/docs/site/reference/function-declarations.mdx",
    "mojo_closures": "Mojo/docs/site/manual/functions/closures.mdx",
    "mojo_coord": "Mojo/stdlib/std/utils/coord.mojo",
    "mojo_optional": "Mojo/stdlib/std/collections/optional.mojo",
    "mojo_origin": "Mojo/stdlib/std/origin/__init__.mojo",
    "mojo_cpu_parallel": "max/mojo/max/algorithm/backend/cpu/parallelize.mojo",
    "graph_nonzero": "max/python/max/graph/ops/nonzero.py",
    "gather_tensor_access": "max/kernels/src/graph_compiler/extensibility/managed_tensor_slice.mojo",
    "gather_index_tensor": "max/kernels/src/nn/index_tensor.mojo",
    "gather_shard_and_stack": "max/kernels/src/nn/shard_and_stack.mojo",
    "gather_tile": "max/kernels/src/nn/tile.mojo",
    "gather_mogg_ops": "GraphCompiler/lib/MOGGDialect/MOGGOps.cpp",
    "gather_input_stager": "max/python/max/pipelines/graph_input_stager.py",
    "gather_driver_buffer": "max/python/max/driver/buffer.py",
    "gather_lowering_state": "GraphCompiler/lib/Interfaces/LoweringState.cpp",
    "gather_kernel_args": "GraphCompiler/lib/MOGGDialect/Analysis/KernelDeclAdaptor.cpp",
    "gather_epilogue_kind": "GraphCompiler/lib/MAPDialect/Dialect/MAPOpsLowerableToMOGG.cpp",
    "gather_map_test": "GraphCompiler/test/mo-opt/Conversion/MOToMAP/opaque-kernels-prologue.mlir",
    "gather_rmo_test": "GraphCompiler/test/mo-opt/RMODialect/MOAnalogue/gather_ops.mlir",
    "gather_mgp_test": "GraphCompiler/test/mo-opt/Conversion/MOGGToMGP/map-kernel-region.mlir",
    "graph_weight": "max/python/max/graph/weight.py",
    "nn_layer": "max/python/max/nn/layer/layer.py",
    "weights_load": "max/python/max/graph/weights/load.py",
    "weights_safetensors": "max/python/max/graph/weights/load_safetensors.py",
    "safetensors_native": "max/python/max/_core/max_license/modules/safetensors.cpp",
    "safetensors_storage": "GraphCompiler/lib/Support/SafeTensor/SafeTensor.cpp",
    "graph_transfer": "max/python/max/graph/ops/transfer_to.py",
    "mo_constant_fold": "GraphCompiler/lib/MODialect/Transforms/ConstantFold.cpp",
    "exec_invariant": "GraphCompiler/lib/MGPDialect/Transforms/ExecInvariantCodeMotionPass.cpp",
    "mgp_buffer_builder": "GraphCompiler/lib/MGPDialect/Dialect/BufferBuilder.cpp",
    "mgp_cpu_primitives": "GraphCompiler/lib/MGPDialect/Primitives/MGPCPUPrimitives.cpp",
    "mgp_device_ops": "GraphCompiler/lib/MGPDialect/Dialect/MGPDeviceOps.cpp",
    "device_bindings": "MLRT/lib/Driver/DeviceContext/MojoBindings.cpp",
    "types": "max/python/max/graph/type.py",
    "tensor_shape": "Support/include/Support/ML/TensorShape.h",
    "mlir": "max/python/max/_mlir_context.py",
    "mlir_native": "external/llvm-project/mlir/lib/IR/MLIRContext.cpp",
    "init": "Init/lib/Init.cpp",
    "engine": "max/python/max/engine/api.py",
    "build": "max/python/max/_entrypoints/BUILD.bazel",
    "llama_build": "max/python/max/pipelines/architectures/llama3/BUILD.bazel",
    "builtin": "max/kernels/src/graph_compiler/builtin_kernels/kernels.mojo",
    "builtin_attention": "max/kernels/src/graph_compiler/builtin_kernels/attention.mojo",
    "mha": "max/kernels/src/nn/attention/gpu/mha.mojo",
    "ragged_kernel": "max/kernels/src/nn/kv_cache_ragged.mojo",
    "kv_kernel": "max/kernels/src/nn/kv_cache.mojo",
    "rope_kernel": "max/kernels/src/nn/rope_split_store.mojo",
    "kv_types": "max/kernels/src/kv_cache/types.mojo",
    "frontend": "GraphCompiler/lib/FrameworkFrontend/FrameworkFrontend.cpp",
    "compiler": "GraphCompiler/lib/GraphCompiler.cpp",
    "mo_map": "GraphCompiler/lib/Conversion/MOToMAP/MOToMAP.cpp",
    "q_rmo_legalize": "GraphCompiler/lib/RMODialect/Transforms/LegalizeRMOOps.cpp",
    "q_mo_ops": "GraphCompiler/include/GraphCompiler/MODialect/MOOps.td",
    "q_concat_in_place": "GraphCompiler/lib/MGPDialect/Transforms/ConcatInPlacePass.cpp",
    "q_rmo_matmul_test": "GraphCompiler/test/mo-opt/RMODialect/Lowering/matmul.mlir",
    "q_map_lower_ops": "GraphCompiler/lib/MAPDialect/Dialect/MAPOpsLowerableToMOGG.cpp",
    "q_outline_routines": "GraphCompiler/lib/MOGGDialect/Transforms/OutlineRoutines.cpp",
    "map_mogg": "GraphCompiler/lib/Conversion/MAPToMOGG/MAPToMOGG.cpp",
    "map_state": "GraphCompiler/lib/Interfaces/MAPToMOGGState.cpp",
    "fusion": "GraphCompiler/lib/MAPDialect/Transforms/FuseKernels.cpp",
    "fusion_prologue": "GraphCompiler/lib/MAPDialect/Transforms/PrologueFuser.cpp",
    "fusion_epilogue": "GraphCompiler/lib/MAPDialect/Transforms/EpilogueFuser.cpp",
    "fusion_output": "GraphCompiler/lib/MAPDialect/Transforms/OutputFusion.cpp",
    "fusion_prologue_test": "GraphCompiler/test/mo-opt/MAPDialect/Transforms/PrologueFusion/prologue_fusion.mlir",
    "fusion_epilogue_test": "GraphCompiler/test/mo-opt/MAPDialect/Transforms/EpilogueFusion/epilogue_fusion.mlir",
    "fusion_sequence": "GraphCompiler/lib/MOGGDialect/Transforms/SequenceFusion.cpp",
    "fusion_region": "GraphCompiler/lib/MOGGDialect/Support/RegionFusion.cpp",
    "mutable_fusion": "GraphCompiler/lib/MAPDialect/Transforms/FuseMutableLoads.cpp",
    "conform": "GraphCompiler/lib/MOGGDialect/Transforms/ConformCallOperands.cpp",
    "mogg_mgp": "GraphCompiler/lib/Conversion/MOGGToMGP/MOGGToMGP.cpp",
    "lower_primitives": "GraphCompiler/lib/Conversion/MOGGToMGP/LowerPrimitives.cpp",
    "memory": "GraphCompiler/lib/MGPDialect/Transforms/DynamicMemoryPlanningPass.cpp",
    "emit": "GraphCompiler/lib/MOGGDialect/Transforms/EmitMojo.cpp",
    "emit_state": "GraphCompiler/lib/Interfaces/EmitMojoState.cpp",
    "jit": "GraphCompiler/lib/MOGGDialect/Transforms/JitCompileKernels.cpp",
    "object_compiler": "Mojo/lib/Compiler/ObjectCompiler/ObjectCompiler.cpp",
    "llvm_pipeline": "Mojo/lib/Compiler/ObjectCompiler/KGENToLLVMPipeline.cpp",
    "kgen_passes": "Mojo/include/Mojo/KGENPasses.td",
    "nvptx": "Mojo/lib/Compiler/ObjectCompiler/Target/max_license/NVPTX/NVPTXBackend.cpp",
    "host_loader": "GraphCompiler/lib/Support/CompiledKernelsContext.cpp",
    "primitive": "GraphCompiler/lib/MGPDialect/Primitives/MGPPrimitives.cpp",
    "mef": "GraphCompiler/lib/MEFModel/MEFModel.cpp",
    "invokable": "MLRT/lib/GraphRT/MEFExecutor/MEFInvokable.cpp",
    "async": "AsyncRT/include/AsyncRT/Runtime/AsyncValue.h",
    "queue": "AsyncRT/lib/Runtime/ThreadPoolWorkQueue.cpp",
    "cpu": "AsyncRT/lib/Runtime/CPUDevice.cpp",
    "cpu_header": "AsyncRT/include/AsyncRT/Runtime/CPUDevice.h",
    "virtual": "AsyncRT/include/AsyncRT/Runtime/Globals/VirtualDeviceGlobals.h",
    "device_context": "MLRT/lib/Driver/DeviceContext/DeviceContext.cpp",
    "cuda": "MLRT/lib/Driver/DeviceContext/CUDA/CUDADeviceContext.cpp",
    "session_native": "max/python/max/_core/max_license/lib/Engine/InferenceSession.cpp",
    "engine_context": "max/lib/max_license/API/c/EngineContext.cpp",
    "execution": "max/lib/max_license/API/c/ModelExecution.cpp",
    "device_native": "max/python/max/_core/max_license/lib/Driver/Device.cpp",
    "buffer_native": "max/python/max/_core/max_license/lib/Driver/Buffer.cpp",
}

from startup_catalog import extra_paths
PATHS.update(extra_paths(REPO))
from startup_llama_files import EXTRA_PATHS
for alias, path in EXTRA_PATHS.items():
    assert alias not in PATHS or PATHS[alias] == path, (alias, path)
    PATHS[alias] = path

from architecture_stage_files import EXTRA_PATHS as STAGE_SOURCE_PATHS
PATHS.update(STAGE_SOURCE_PATHS)


def embedded_sources():
    result = {}
    for filename, key in [
        ("max_example_04_fused_attention_online_softmax.html", "attention-data"),
        ("max_example_04_asyncrt_runtime_deep_dive.html", "virtual-device-data"),
    ]:
        html = (TASK / "link_htmls" / filename).read_text()
        match = re.search(r'<script\b[^>]*id=[\"\x27]' + key + r'[\"\x27][^>]*>(.*?)</script>', html, re.S)
        data = json.loads(match[1])
        assert data["revision"] == REVISION
        for path, value in data["files"].items():
            result[path] = value["text"] if isinstance(value, dict) else value
    return result


def load_sources():
    embedded = embedded_sources()
    result = {}
    for alias, path in PATHS.items():
        local, snapshot = REPO / path, TASK / "sources" / path
        if local.is_file():
            text, origin = local.read_text(), "repository"
        elif snapshot.is_file():
            text, origin = snapshot.read_text(), "pinned snapshot"
        elif path in embedded:
            text, origin = embedded[path], "Example 04 embedded snapshot"
        else:
            candidates = [p for p in embedded if p.endswith(path.rsplit("/", 1)[-1])]
            raise FileNotFoundError(f"{alias}: {path}; possible embedded paths: {candidates}")
        result[alias] = dict(path=path, text=text, origin=origin, revision=REVISION,
                             sha256=hashlib.sha256(text.encode()).hexdigest())
    return result


def resolve(sources, alias, needle, occurrence=1):
    """Resolve literal anchors at build time; fail closed when source drifts."""
    lines = sources[alias]["text"].splitlines()
    hits = [i + 1 for i, line in enumerate(lines) if needle in line]
    if len(hits) < occurrence:
        raise ValueError(f"Missing source anchor {alias}: {needle!r} ({occurrence})")
    return dict(file=alias, line=hits[occurrence - 1], label=needle.strip())
