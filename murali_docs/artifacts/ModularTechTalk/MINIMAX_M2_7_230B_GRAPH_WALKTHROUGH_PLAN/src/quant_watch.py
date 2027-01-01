"""Build the self-contained, source-linked Stage 03 FP8 watch."""

import json

from deep_build import FILES, HERE, ROOT, source


SCENES = [
    ("Host enqueues the callable and its views", "quant_gpu", "            ctx.enqueue_function(", 6,
     "SOURCE · this is the ordinary row_bounded=False launch", "def quantize_dynamic_scaled_fp8["),
    ("GPU entry selects the eight-lane branch", "quant_gpu", "    def __call__(self):", 5,
     "SOURCE · _groups_per_warp[128,16]()=4; this branch returns before block.max", "struct _QuantizeFp8Kernel["),
    ("Decode row, feature group and thread slice", "quant_gpu", "        var group_idx = block_idx.y", 6,
     "SOURCE · block x covers rows; block y selects a 128-feature group", "    def _quantize_warp_groups(self):"),
    ("Each live thread loads its sixteen values", "quant_gpu", "                var input_vec = SIMD", 8,
     "SOURCE · inactive row-groups keep zeros and still join shuffles", "    def _quantize_warp_groups(self):"),
    ("Reduce sixteen private values to one maximum", "quant_gpu", "                var group_max = abs(input_vec).reduce_max()", 3,
     "SOURCE · reduce_max here is local to the thread; lane_group_max follows", "    def _quantize_warp_groups(self):"),
    ("Shuffle round 1 · XOR offset 4", "rms_warp_sum", "    comptime limit = log2_floor(num_lanes)", 5,
     "SOURCE · num_lanes=8 gives offsets 4, 2, 1 in this loop", "def lane_group_reduce["),
    ("Shuffle round 2 · XOR offset 2", "rms_warp_sum", "    comptime limit = log2_floor(num_lanes)", 5,
     "SOURCE · compare against the partner's previous-round value", "def lane_group_reduce["),
    ("Shuffle round 3 · XOR offset 1", "rms_warp_sum", "    comptime limit = log2_floor(num_lanes)", 7,
     "SOURCE · all eight lanes now know their row/group maximum", "def lane_group_reduce["),
    ("Derive the scale and guarded reciprocal", "l_heads_cast", "    comptime fp8_max = max_finite[out_dtype]()", 17,
     "SOURCE · the FP32 branch calls this helper; zero/overflow reciprocal becomes zero", "def compute_dynamic_fp8_scale["),
    ("Only the subgroup leader stores the scale", "quant_gpu", "                if live:", 4,
     "SOURCE · destination order is (group_idx,row), not (row,group_idx)", "                var scale_factor, scale_factor_recip = Self._group_scale("),
    ("Multiply, saturate and round to FP8", "l_heads_cast", "    var result = values * scale_recip", 16,
     "SOURCE · FP8 conversion happens on each thread's own sixteen values", "def fp8_quantize["),
    ("Every live thread stores its sixteen outputs", "quant_gpu", "                    output.store(", 6,
     "SOURCE · eight separate slices complete this 128-value group", "    def _quantize_warp_groups(self):"),
    ("Advance the row loop; release dependent work", "quant_gpu", "        with PDL():", 9,
     "SOURCE · the loop's next row tile is outside this small QKV input", "    def _quantize_warp_groups(self):"),
    ("The next GEMM consumes values and matched scales", "quant_ops", "            return _fused_qkv_ragged_matmul_scaled_float8(", 14,
     "SOURCE · the graph wires the two outputs into QKV; GEMM performs the later dot products", "                x, x_scales = quantize_dynamic_scaled_float8("),
]


def build(color, input_names, output_names):
    scenes = []
    for title, alias, needle, count, explanation, after in SCENES:
        lines = (ROOT / FILES[alias]).read_text().splitlines()
        # The QKV return must be searched within its own function.
        lower = next(i for i, line in enumerate(lines) if after in line)
        start = next(i for i in range(lower, len(lines)) if needle in lines[i])
        code = "\n".join(f"{i + 1:5}  {line}" for i, line in enumerate(lines[start:start + count], start))
        scenes.append(dict(title=title, explanation=explanation,
                           link=source(alias, f"@{start + 1}", "Open this source in a new tab"),
                           code=color(code, input_names, output_names)))
    css = (HERE / "quant_watch.css").read_text()
    js = (HERE / "quant_watch.js").read_text()
    data = json.dumps(scenes).replace("<", "\\u003c")
    return f'''<style>{css}</style>
<section class="fp8-watch" data-fp8-watch aria-label="Interactive FP8 thread walkthrough">
<h3>One block → four warps → sixteen row-groups → values and scales</h3>
<div class="fp8-controls">
<label>Rows <input data-fp8-rows aria-label="Input row count" type="number" min="1" max="64" value="64"></label>
<label>Block x <input data-fp8-bx aria-label="Block x" type="number" min="0" max="3" value="0"></label>
<label>Group / block y <input data-fp8-group aria-label="Feature group" type="number" min="0" max="23" value="2"></label>
<label>Thread <input data-fp8-thread aria-label="Thread number" type="number" min="0" max="127" value="44"></label>
<label>Values <select data-fp8-values aria-label="Input values"><option value="normal">Teaching pattern</option><option value="zero">All zero</option><option value="tiny">Tiny / reciprocal guard</option><option value="clip">Clipped at scale cap</option></select></label>
<button type="button" data-fp8-first>Restart</button><button type="button" data-fp8-prev>Previous</button><button type="button" data-fp8-play>Play</button><button type="button" data-fp8-next>Next</button>
</div>
<p class="fp8-stage" data-fp8-stage aria-live="polite"></p>
<label class="fp8-scrubber">Step <input data-fp8-step aria-label="Animation step" type="range" min="0" max="13" value="0"></label>
<p class="fp8-context" data-fp8-context></p>
<div class="fp8-pair">
<div class="fp8-panel"><h4>This block · each small box is one 8-lane group</h4>
<div class="fp8-block" data-fp8-block></div>
<p class="fp8-small">Each warp row has 32 lanes. Its four groups use the same feature group and different token rows. The outline follows your thread.</p>
<h4>Eight private maxima → one group maximum</h4>
<div class="fp8-maxima" data-fp8-maxima></div>
<p class="fp8-small" data-fp8-partners></p>
<p class="fp8-total" data-fp8-total></p>
</div>
<div class="fp8-panel"><h4>Your thread · sixteen SIMD elements</h4>
<p class="fp8-small" data-fp8-vector-title></p><div class="fp8-vector" data-fp8-vector></div>
<p class="fp8-small" data-fp8-rounding></p>
<div class="fp8-stores" data-fp8-stores></div>
</div>
</div>
<div class="fp8-pair fp8-bottom">
<div class="fp8-panel"><h4>Watch variables</h4><pre class="diagram fp8-vars" data-fp8-vars></pre></div>
<div class="fp8-panel"><h4>Exact source at this step</h4><p class="fp8-small" data-fp8-explanation></p><p data-fp8-source></p><pre class="diagram fp8-code"><code data-fp8-code></code></pre></div>
</div>
<p class="fp8-small">Try thread 40 for rounding; try 61 rows and thread 127 in block x=3 for an inactive row-group. Arithmetic is a browser simulation of this source path, not GPU execution. It uses FP32-rounded scale maths and nearest-even E4M3 conversion.</p>
<script type="application/json" data-fp8-scenes>{data}</script>
</section><script>{js}</script>'''
