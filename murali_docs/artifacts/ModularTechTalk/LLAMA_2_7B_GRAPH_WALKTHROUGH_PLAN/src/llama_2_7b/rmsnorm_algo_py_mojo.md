<details class="rms-map-cell" id="relationships">
<summary id="rms-map-title">00 · Python ↔ Mojo · one RMSNorm relationship diagram</summary>
<figure class="rms-map" aria-labelledby="rms-map-title">
<pre tabindex="0" aria-label="Connected RMSNorm diagram from Python objects through the graph to Mojo"><span class="rms-map-stage rms-map-python">PYTHON · construct objects, then trace them</span>
<strong class="rms-map-object">«object» block = layers[7] : [[block|TransformerBlock]]</strong>
├─ TransformerBlock derives from [[module|Module]]
├─ contains <strong class="rms-map-object">input_layernorm : RMSNorm</strong>  (before attention)
│  └─ weight : Weight [4096]  → gamma for this norm
└─ contains <strong class="rms-map-object">post_attention_layernorm : [[norm|RMSNorm]]</strong>  (before MLP)
   ├─ RMSNorm derives from [[module|Module]] and implements [[shardable|Shardable]]
   ├─ owns weight : [[weight|Weight]] [4096]  → a different gamma
   │  └─ Weight derives from [[tensor-value|TensorValue]]
   ├─ holds eps, weight_offset and multiply_before_cast
   └─ during tracing, calls [[norm-call|RMSNorm.__call__(h)]]  ← h = x + attn_out
      │  Adapts the weight to h's dtype/device in the graph as needed.
      └─ calls [[graph-op|ops.rms_norm(h, weight, ...)]]
         │
         ▼  [[emit|Graph.current._add_op_generated(...)]] records the op
         <span class="rms-map-stage rms-map-graph">GRAPH · symbolic operands and attributes</span>
         «operation» mo.ReduceRmsNormOp  →  mo.reduce.rms_norm
         │  operands: h [T,4096], γ [4096]
         │  attributes: ε, weight_offset, multiply_before_cast
         │  result: symbolic Y : TensorValue [T,4096]
         │
         ▼  compiler keeps or rewrites the op, then resolves its registration
         <span class="rms-map-stage rms-map-mojo">MOJO · two compiled routes</span>
         ├─ <span class="rms-map-route rms-map-standalone">STANDALONE</span> · mo.reduce.rms_norm is preserved
         │  └─ [[standalone|ReduceRMSNorm.execute]]  «static struct method»
         │     │  Passes tensor callbacks and a gamma view.
         │     └─ calls [[math|rowwise_normalization.rms_norm]]
         │        └─ passes body (a row closure) to [[dispatch|algorithm.rowwise.launch]]
         │           ├─ [[cpu|CPU row workers]] invoke body
         │           └─ [[gpu|GPU row launcher]] enqueues a kernel
         │              └─ [[block-kernel|_BlockKernel]] (example) holds body
         │                 └─ device __call__() invokes body
         │        When invoked, body constructs a [[row|Row]] value,
         │        reduces squares, scales the row and writes Y.
         │
         └─ <span class="rms-map-route rms-map-fused">RESIDUAL-ADD FUSION</span> · [[fusion|eligible add → norm rewrite]]
            └─ mo.composite.rms_norm_residual_add
               └─ [[fused|RMSNormResidualAdd.execute]]  «static struct method»
                  ├─ CPU calls [[fused-cpu|_rms_norm_fused_residual_cpu_entry]]
                  └─ GPU calls [[fused-kernel|rms_norm_fused_residual]]
                     └─ enqueues [[fused-block|_FusedResidualBlockKernel]]
                        ├─ adds x + attn_out, writes sum h
                        └─ calls [[block-helper|_rms_norm_gpu_block_subkernel]]
                           └─ normalizes h and writes Y</pre>
</figure>
</details>
