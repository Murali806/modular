## 01 · Class and object relationships

<figure class="rms-map">
<div class="rms-map-pair">
<div class="rms-map-panel">
<h3>Class definitions</h3>
<pre>[[module|Module]]
├─ base class of → [[block|TransformerBlock]]
└─ base class of → [[norm|RMSNorm]]

[[shardable|Shardable]] (protocol)
└─ implemented by → [[norm|RMSNorm]]

[[tensor-value|TensorValue]]
└─ base class of → [[weight|Weight]]</pre>
</div>
<div class="rms-map-panel">
<h3>Objects in one decoder block</h3>
<pre>block = layers[7]   : TransformerBlock
├─ input_layernorm           : RMSNorm
│  └─ weight : Weight, shape [4096] → γ before attention
└─ post_attention_layernorm  : RMSNorm
   └─ weight : Weight, shape [4096] → γ before the MLP</pre>
</div>
</div>
<figcaption>SOURCE · [[factory|create_norm()]] constructs a fresh <code>RMSNorm</code> at each call. The block
[[fields|stores the two objects in separate attributes]]. Each norm declares its own
<code>Weight</code> of shape <code>[4096]</code>. A weight declaration names a tensor to bind;
it is separate from the checkpoint file and from the device buffer that supplies its values.</figcaption>
</figure>

## 02 · Follow one object into the graph

<figure class="rms-map rms-map-panel rms-map-graph">
<pre>block.post_attention_layernorm(h)   ← h = x + attn_out
│
└─ [[norm-call|RMSNorm.__call__(h)]]
   │  Reads this object's weight, eps and cast settings.
   │  Records weight dtype/device adaptation as needed.
   └─ [[graph-op|ops.rms_norm(h, weight, ...)]]
      └─ [[emit|Graph.current._add_op_generated(mo.ReduceRmsNormOp, ...)]]
         ├─ Graph stores: mo.reduce.rms_norm(h, weight) + scalar attributes
         └─ Python gets: a symbolic result TensorValue with h's shape</pre>
<figcaption>SOURCE · During tracing, Python records the operation. The compiler uses the
operation name and attributes to select and specialize compiled code.
No Python layer object is passed into the Mojo kernel. For 512 prefill tokens,
<code>h</code> and the symbolic result have shape <code>[512, 4096]</code>;
the same gamma vector <code>[4096]</code> scales every row at this site.</figcaption>
</figure>

## 03 · Where the graph operation maps to Mojo

<p class="rms-map-boundary"><strong>Compiler boundary</strong> · Keep
<code>mo.reduce.rms_norm</code> for the standalone case. When the
[[fusion|residual-add rewrite]] matches an eligible add followed by a norm,
it can create <code>mo.composite.rms_norm_residual_add</code> instead.</p>

<div class="rms-map-pair">
<figure class="rms-map rms-map-panel rms-map-standalone">
<h3>Standalone · one output</h3>
<pre>mo.reduce.rms_norm
  ↓ registered in reductions.mojo
[[standalone|ReduceRMSNorm.execute]]
  ↓ passes read/write callbacks + gamma view
[[math|rowwise_normalization.rms_norm]]
  ↓ supplies the row computation closure: body
[[dispatch|algorithm.rowwise.launch]]
  ├─ [[cpu|CPU row workers]] → body
  └─ [[gpu|GPU row launcher]] → enqueue
     └─ [[block-kernel|_BlockKernel]] (or another tier) holds body
        └─ device entry calls body
           └─ body constructs [[row|Row]] for traversal
              and computes the normalized row</pre>
<figcaption>SOURCE · The launcher gives <code>body</code> the row coordinates and
reduction context. <code>body</code> uses <code>Row.reduce</code> to combine squares
and <code>Row.elementwise</code> to write <code>Y</code>. The math closure comes
from <code>rowwise_normalization.mojo</code>; the GPU backend schedules it.</figcaption>
</figure>
<figure class="rms-map rms-map-panel rms-map-fused">
<h3>Residual-add fusion · two outputs</h3>
<pre>mo.composite.rms_norm_residual_add
  ↓ registered in reductions.mojo
[[fused|RMSNormResidualAdd.execute]]
  ├─ CPU: [[fused-cpu|_rms_norm_fused_residual_cpu_entry]]
  └─ GPU: [[fused-kernel|rms_norm_fused_residual]]
     └─ [[fused-block|_FusedResidualBlockKernel]]
        ├─ adds inputs, writes sum
        └─ calls [[block-helper|_rms_norm_gpu_block_subkernel]]
           └─ normalizes the sum, writes Y</pre>
<figcaption>SOURCE · For <code>h = x + attn_out</code>, the fused op publishes both
<code>h</code> for residual users and <code>Y = RMSNorm(h)</code> for normalized users.
The GPU path calls the block helper inside the fused kernel. That helper is
neither a separate launch nor a stage of standalone <code>rowwise.launch</code>.</figcaption>
</figure>
</div>

<p class="rms-map-note">The similarly named
[[two-norm|ReduceRMSNormFusedResidualAdd]] registers
<code>mo.composite.rms_norm_fused_residual_add</code>, a different two-norm pattern.
The fusion diagram follows the single-norm composite.</p>

## 04 · Files to open in order

<div class="rms-file-table">[[files]]</div>

<p class="rms-map-note">The <code>state_space</code> source opens at the pinned
revision on GitHub. The other source links open in the course's source explorer.</p>

<details class="rms-map-evidence">
<summary>Confirm the object wiring in source</summary>
<p>SOURCE · [[fields|TransformerBlock.__init__]] stores the two constructor arguments:</p>
<pre><code>[[field-excerpt]]</code></pre>
<ul>
<li>Each constructor argument comes from a separate <code>create_norm()</code> call.</li>
<li>Each norm uses its own <code>Weight</code> and emits the same kind of graph op.</li>
<li>Only an eligible compiler rewrite changes the registration to the fused composite.</li>
</ul>
</details>

<p class="rms-map-note">For shapes, launch details and the full runtime handoff,
return to <a href="rmsnorm.html#rmsnorm-call-stack">00 · RMSNorm call stack</a>.</p>
