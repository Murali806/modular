# Embedding 0.0 code-walk annotations

- Date: 2026-12-14.
- Documentation base: `b5acca51b1`.
- Pinned implementation: `610f7111836d9a950d45ba52ec9b3e0ed589fe3f`.
- Model context: `meta-llama/Llama-2-7b-hf`, one-device geometry, safetensors,
  ordinary unquantized E `[32000,4096]`; CUDA/BF16 remain source illustrations.
- Device: CPU host; offline Chromium 156.0.8078.4 for the reader checks.
- Evidence: `SOURCE` for descriptions; `CPU-RUN` for generation and browser
  checks. No model compilation or GPU inference was performed.

## Scope

The existing section 0.0 tree gains annotations at 135 locations, adding 195
lines. Its original 479 lines remain in order, making a 674-line tree. Numbered
links still resolve to the same 15 detailed sections. The shared article and
standalone HTML are generated from the same Markdown; embedding.html loads
the updated shared article.

The legend distinguishes function inputs (`IN`), returned results (`OUT`),
stored state or writes (`SET`), purpose (`DO`) and variables to inspect (`WATCH`).
Constructor state, compiler IR effects and runtime buffer changes are labeled
according to their respective phases.

## Source review

Reviewed the pinned complete sources used by the existing section links:

| Area | Functions and contracts checked |
|---|---|
| Pipeline startup | `TextGenerationPipeline.__init__`, `resolved_weight_paths`, `load_weights`, `load_model`, `load_graphs`, `graph_specs`, `_single_device_spec`. |
| Checkpoint storage | `SafetensorWeights.__init__`, `data`, `_load_tensor`, `SafeTensor::get`, `getTensorMemory`, adapter mapping and dtype conversion. |
| Module binding | `Embedding.__init__`, `Weight.__new__/__init__`, module registries, `_iter_named_weights`, `load_state_dict`, `_array_from_weight_loader`, `state_dict`, `raw_state_dict`. |
| Graph capture | `GraphSpec.trace/weights_registry`, `Llama3.trace/input_tree`, `Embedding.__call__`, `_add_weight_to_graph`, `Graph.add_weight`, `gather`, `_add_op_generated`. |
| Compilation | `compile_and_init_graphs`, `compile_reusing_mefs`, `compile/compile_async`, `_compile_module`, `runGCPipeline`, pass builders, MO/MAP/MOGG/MGP conversions, Mojo JIT and MEF serialization. |
| Initialization | `init_all`, native `loadAll/load`, `buildWeightsFromDict`, `initModel`, `Model::setup`, external-buffer lookup, allocation/copy primitives and CUDA copy submission. |
| Execution | `_stage_ragged_token_inputs`, `Llama3Inputs.buffers`, model execution, `executePreparedDeviceTensors`, `ExecutableModel::execute`, `MEFExecutor::execute`, `mgp_generic_execute`. |
| Gather body | Registered `Gather.execute` and three closures, closure-based `gather`, `_gather_impl`, `gather_elementwise_fn_wrapper`, elementwise dispatch, device enqueue and CUDA launch. |

Important distinctions include the two `model_config` roles, Python
`single_model` versus the initialized engine `self.model`, declarations versus
concrete arrays, and the different dictionaries used along that path.
The compiler's `build*Pipeline` functions populate the pass manager;
`pm.run(moduleOp)` applies those transformations. Runtime annotations identify
`initArgs`, `extraArgs`, `passedArgs`, readiness counters and `kernelPtr`.

Batch staging returns device IDs plus device and host row offsets. The example
with active lengths `[3,2]` produces `N=5` and offsets `[0,3,5]`. The runtime
argument order explicitly includes `signal_buffers`, empty on this one-device
route, before KV leaves. Gather annotations map the explanatory coordinates to
the actual locals `indices_index`, `data_index`, `data_indices` and `data`.

## Commands and results

Run from repository root:

```bash
python3 murali_docs/artifacts/ModularTechTalk/LLAMA_2_7B_GRAPH_WALKTHROUGH_PLAN/src/llama_2_7b/build.py
python3 murali_docs/artifacts/ModularTechTalk/LLAMA_2_7B_GRAPH_WALKTHROUGH_PLAN/src/llama_2_7b/verify.py
NODE_PATH=/local/mnt/workspace/MyTools/.codex/tmp/llama-kernel-playwright/node_modules node murali_docs/artifacts/ModularTechTalk/LLAMA_2_7B_GRAPH_WALKTHROUGH_PLAN/src/llama_2_7b/verify_kernel_browser.cjs --embedding-only
git diff --check
```

- PASS: generation and full static verification: 295 complete sources, 7,475
  local links, 2,524 source references and existing coverage/provenance checks.
- PASS: comparison with the base Markdown preserves every original tree line
  in order and all original section-link destinations.
- PASS: embedded and standalone articles match; all 15 section destinations
  open their enclosing cells; exact source/deep links work.
- PASS: widths 1440, 768, 390 and 320 px, printing and the JavaScript-disabled
  standalone fallback. Desktop screenshot inspected.
- PASS: no browser page errors or HTTP(S) requests. The removed multi-word
  highlighter was not reintroduced.
- Generated sizes: embedding.html 92,780 bytes; standalone combined tree
  83,889 bytes; shared article script 78,135 bytes. All 786 generated files
  remain below 100 KiB; largest artifact is 97,433 bytes.
- Browser screenshot/report remain in `/tmp/llama-embedding-combined*` and
  `/tmp/llama-embedding-combined-browser.json`; no binary artifacts added.
