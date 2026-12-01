"""Research/design decisions and a pinned-source Mojo reading primer."""
import html

from catalog import HERE, REVISION
from kernel_lessons import OPS, STAGES


def mojo_reader(sources):
    from kernel_pages import source, snippet
    text='''<p class="kernel-summary">Start with what one output means. Then read how the code obtains its inputs, assigns work and stores that output.</p>
<pre class="kernel-diagram">
Python caller     Graph operation      Mojo wrapper         Numerical body
model dimensions → symbolic contract → typed buffers/ABI → loads/math/stores
                                                            │
                                    parameters/layout/target ↓
                                     participants → synchronization → output
</pre><section id="reading-order"><h2>Seven questions to ask while reading a file</h2>
<ol><li>Which Llama stage calls it? What are the actual M/N/K or head/cache dimensions?</li>
<li>What are the input, output and mutable buffers? Who owns their bytes?</li>
<li>Which values are compile-time parameters, and which are runtime arguments?</li>
<li>How does an output coordinate become a load/store address?</li>
<li>Which participant computes each value? What does SIMD width count?</li>
<li>Where are local states joined, buffers staged and synchronization required?</li>
<li>Which output/cast/fusion contract must survive compilation?</li></ol></section>'''
    rows=[
        ('Square brackets after a function/struct','Compile-time parameters specialize dtype, layout, widths, target and callable contracts. Parenthesized arguments carry runtime buffers/shape values.','reg_rowwise_normalization','def rms_norm['),
        ('comptime / comptime if / comptime assert','Resolve target/layout/type decisions at compilation and reject incompatible contracts. They are distinct from runtime if guards such as row/shape checks.','reg_linalg','comptime has_compute_lambda ='),
        ('//, / and * separators','Separate inferred versus explicit parameters and positional versus keyword use in the pinned signature. Read the complete signature rather than interpreting every integer parameter as a runtime dimension.','llama_split','def split['),
        ('SIMD[dtype,width]','One value containing width scalar elements. GPU lanes/threads are separate execution participants; a lane can hold one SIMD group.','reg_elementwise','struct Add(ElementwiseBinaryOp):'),
        ('TileTensor / TensorLayout / Engine','Typed view combines storage, shape/strides and access policy. A view is not automatically an owning buffer, a device transfer or a materialized copy.','llama_tile_tensor','struct TileTensor['),
        ('Coord and flat_rank assertions','Coordinates identify logical positions; layout maps them into storage. Rank evidence makes multidimensional accesses valid for the given tensor.','rope_kernel','comptime assert qkv.flat_rank == 2'),
        ('load/store width and alignment','Access functions state scalar/SIMD width and alignment. Some wrappers express element alignment and convert to byte alignment before the underlying access.','llama_gather','def input_fn['),
        ('mut, imm/ref origins and borrowed views','Distinguish mutation permission, reference provenance and owning storage. Cache K/V views share an external buffer whose keepalive remains in runtime state.','kv_types','struct PagedKVCacheCollection['),
        ('Nested load/write/body functions and captures','Closures retain the needed views/scalars and express numerical access to the generic mapper. This does not create an OS worker or imply a separate kernel launch.','reg_rowwise_normalization','def body['),
        ('FusedInputTensor / FusedOutputTensor','Compiler-provided access/arithmetic closures let a numerical kernel compose eligible surrounding operations. Preserve their dtype, coordinate and mutation contracts.','reg_reductions','struct ReduceRMSNorm:'),
        ('@extensibility.register','Binds a graph operation name and device selection metadata to implementation code available in P1. It does not execute that operation while packaging.','registration_api','def register('),
        ('DeviceContext and enqueued work','Host wrappers prepare launch/copy work; GPU body synchronization belongs to its selected participants. Host AsyncRT readiness is a separate layer.','llama_device_context','struct DeviceContext'),
        ('ReduceSum, Row.reduce, Row.elementwise','A reduction state defines accumulation/join; the row mapper defines participants; the body supplies squares and gamma scaling.','llama_rowwise','struct Row['),
        ('MMA fragments and shared-stage iterators','Matrix instructions consume tiled fragments; circular staging overlaps applicable copies with compute. Actual tile sizes and waits come from the accepted implementation.','llama_gemm_multistage','def multistage_mma['),
        ('exp2/log2 softmax statistics','The stored FA4 partial-LSE format is base two. Match combine to producer, not to an unrelated natural-exp formula.','llama_attn_sm100_combine','def _fa4_splitk_combine_kernel['),
    ]
    text+='<section id="syntax"><h2>Read the syntax through actual model code</h2>'
    for i,(name,meaning,alias,needle) in enumerate(rows):
        e=dict(alias=alias,needle=needle);link,spec=source(sources,e)
        text+=f'<details class="kernel-step" id="syntax-{i+1}"><summary>{i+1:02d} · {html.escape(name)}</summary><p>{html.escape(meaning)}</p><div class="source-refs">{link}</div>{snippet(sources,e,spec)}</details>'
    text+='''</section><section id="example"><h2>Worked reading path: decoder RMSNorm</h2><pre>
1. Model row is X(T,4096); learned gamma is γ(4096).
2. Python RMSNorm records mo.reduce.rms_norm.
3. ReduceRMSNorm builds fused input/output closures; preserves static width.
4. rms_norm body supplies load → square → ReduceSum → rsqrt → gamma/write.
5. Row mapper chooses SIMD and CPU/GPU participants; joins local state.
6. Output uses every row channel’s complete sum, with exact cast ordering.
7. Compiler can compose eligible loads/stores; output equation stays the same.
</pre><p><a href="rmsnorm.html">Read the full norm walkthrough</a> · <a href="rowwise.html">Read participant mapping and caching</a></p></section>
<p class="notice">These excerpts remain at the recorded repository revision. Modern Mojo documentation helps explain language concepts; it is not used to rewrite historical source syntax. No new Mojo program or GPU execution is claimed.</p>'''
    return text


def plan_reader(sources):
    from kernel_pages import source
    from build import md
    text=md((HERE/'kernel_plan.md').read_text())
    text+='<section id="stage-plan"><h2>Stage-to-page coverage</h2><div class="kernel-table-scroll"><table><thead><tr><th>Stage page</th><th>Operation pages</th><th>Stage-specific question</th></tr></thead><tbody>'
    for s in STAGES:
        links=' · '.join(f'<a href="{op}.html">{html.escape(label)}</a>' for label,op in s['operations'])
        text+=f'<tr><th><a href="stage_{s["id"]}.html">{html.escape(s["title"])}</a></th><td>{links}</td><td>{html.escape(s["context"])}</td></tr>'
    text+='</tbody></table></div></section><section id="operation-plan"><h2>Implementation page plan and exact entry sources</h2><div class="kernel-table-scroll"><table><thead><tr><th>Page</th><th>Reading/visual purpose</th><th>Exact source entry</th><th>Source steps</th></tr></thead><tbody>'
    for key,l in OPS.items():
        link,_=source(sources,l['steps'][0])
        text+=f'<tr><th><a href="{key}.html">{key}.html</a></th><td>{html.escape(l["purpose"])}</td><td>{link}</td><td>{len(l["steps"])}</td></tr>'
    return text+'</tbody></table></div></section><p><a href="coverage.json">Download the source-anchor and stage-operation coverage matrix</a>. This matrix is generated from validated literal source anchors at revision <code>'+REVISION+'</code>.</p>'
