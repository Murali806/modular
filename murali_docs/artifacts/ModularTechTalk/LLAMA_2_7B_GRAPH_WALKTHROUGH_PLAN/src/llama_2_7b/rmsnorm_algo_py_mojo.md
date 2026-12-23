## Python ↔ Mojo · one RMSNorm relationship diagram

<figure class="rms-map" id="relationships" aria-labelledby="rms-map-caption">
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
<figcaption id="rms-map-caption"><strong>SOURCE</strong> ·
[[factory|create_norm()]] creates two separate norm objects for this block;
[[fields|the block stores them as attributes]]. Each object's <code>Weight</code>
declares its own gamma. For 512 prefill tokens, <code>T=512</code>: a single gamma
vector scales every row at that site.</figcaption>
</figure>

<ul class="rms-map-notes">
<li><strong>What crosses the boundary:</strong> Python records operands and settings.
The compiled Mojo path works with tensor views and callbacks, with no Python
<code>RMSNorm</code> object passed to the kernel. At runtime, later decoder
operations consume the written <code>Y</code>.</li>
<li><strong>What changes with fusion:</strong> the standalone norm writes
<code>Y</code>; the fused operation supplies both <code>h</code> and
<code>Y</code>. Its GPU block helper runs inside the fused kernel.</li>
</ul>

<details class="rms-map-evidence">
<summary>Source files in reading order</summary>
<div class="rms-file-table">[[files]]</div>
<p class="rms-map-note">The <code>state_space</code> source opens at the pinned
revision on GitHub. The other source links open in the course's source explorer.</p>
<p class="rms-map-note">The similarly named [[two-norm|ReduceRMSNormFusedResidualAdd]]
registers <code>mo.composite.rms_norm_fused_residual_add</code>, a distinct
two-norm pattern.</p>
</details>

<p class="rms-map-note">For shapes, launch details and the full runtime handoff,
return to <a href="rmsnorm.html#rmsnorm-call-stack">00 · RMSNorm call stack</a>.</p>
