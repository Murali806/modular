"""Build the self-contained RMSNorm watch panel inside Stage 02 only."""

import json

from deep_build import FILES, HERE, ROOT, source


SCENES = [
    ("Host packages the callable", "rowwise_gpu", "            ctx.enqueue_function(", 6,
     "SOURCE · _BlockKernel carries body and shape into the launch", "# Default block tier:"),
    ("GPU block selects its row", "rowwise_gpu", "        with PDL():", 6,
     "SOURCE · all threads in this block enter the same row body", "struct _BlockKernel["),
    ("Load chunk 0 into private storage", "rowwise", "            comptime for chunk in range(Self._NCH):", 6,
     "SOURCE · participant is thread_idx.x on this tier", "    def __init__["),
    ("Load chunk 1 only if it fits", "rowwise", "            comptime for chunk in range(Self._NCH):", 6,
     "SOURCE · the guard skips only out-of-range groups", "    def __init__["),
    ("Square and accumulate eight private slots", "rowwise", "        var state = M()", 16,
     "SOURCE · contribute is square; the accumulator is FP32", "    def reduce["),
    ("Fold the eight slots into one thread sum", "rms_monoids", "        var r = Self.Single()", 3,
     "SOURCE · this scalar is not yet the whole-row sum", "Sums the `W` lane partials"),
    ("Each warp publishes its partial sum", "rms_block_sum", "    # Step 1: Perform warp-level reduction", 29,
     "SOURCE · only lane 0 writes its warp’s shared slot", "def _block_reduce_with_padding["),
    ("Barrier 1; warp 0 combines eight slots", "rms_block_sum", "    barrier()", 24,
     "SOURCE · warp 0 lanes 8…31 contribute zero", "def _block_reduce_with_padding["),
    ("Barriers 2 and 3 broadcast and protect the total", "rms_block_sum", "        # Synchronize and broadcast the results", 11,
     "SOURCE · every thread reads the same total before scratch reuse", "    # Step 3:"),
    ("Normalize; cast to BF16; multiply gamma", "rms_body", "            var col = Int(idx.coord[reduce_dim])", 26,
     "SOURCE · multiply_before_cast=False selects the else branch", "def rms_norm["),
    ("Store this thread’s own channel groups", "rms_adapter", "        def output_fn[", 8,
     "SOURCE · the destination accessor stores the computed values", "struct ReduceRMSNorm:"),
    ("This row is complete; check the next row", "rowwise_gpu", "        with PDL():", 6,
     "SOURCE · the loop advances by grid_dim.x, then PDL scope ends", "struct _BlockKernel["),
]


def build(color, input_names, output_names):
    scenes = []
    for title, alias, needle, count, explanation, after in SCENES:
        lines = (ROOT / FILES[alias]).read_text().splitlines()
        lower = next(i for i, line in enumerate(lines) if after in line)
        start = next(i for i in range(lower, len(lines)) if needle in lines[i])
        code = "\n".join(f"{i + 1:5}  {line}" for i, line in enumerate(lines[start:start + count], start))
        scenes.append({
            "title": title,
            "explanation": explanation,
            "link": source(alias, f"@{start + 1}", "Open this source in a new tab"),
            "code": color(code, input_names, output_names),
        })
    data = json.dumps(scenes).replace("<", "\\u003c")
    css = (HERE / "norm_watch.css").read_text()
    js = (HERE / "norm_watch.js").read_text()
    return f'''<style>{css}</style>
<section class="rms-watch" data-rms-watch aria-label="Interactive RMSNorm thread walkthrough">
<h3>Watch one row · choose any of its 256 threads</h3>
<div class="rms-controls">
<label>Site <select data-rms-site aria-label="Norm site"><option value="pre">Pre-attention · 64 rows</option><option value="moe">Pre-MoE · 64 rows</option><option value="final">Final · 8 rows</option></select></label>
<label>Block / row <input data-rms-block aria-label="Block and row" type="number" min="0" max="63" value="5"></label>
<label>Thread <input data-rms-thread aria-label="Thread number" type="number" min="0" max="255" value="12"></label>
<button type="button" data-rms-first>Restart</button><button type="button" data-rms-prev>Previous</button><button type="button" data-rms-play>Play</button><button type="button" data-rms-next>Next</button>
</div>
<p class="rms-stage" data-rms-stage aria-live="polite"></p>
<label class="rms-scrubber">Step <input data-rms-step aria-label="Animation step" type="range" min="0" max="11" value="0"></label>
<p class="rms-context" data-rms-context></p>
<div class="rms-pair">
<div class="rms-panel"><h4>Channel ownership in this block</h4>
<p class="rms-small">Each box is one warp’s range. The outlined box contains the selected thread.</p>
<div class="rms-strip-label">Chunk 0 · channels 0…2047</div><div class="rms-strips" data-rms-strip="0"></div>
<div class="rms-strip-label">Chunk 1 · channels 2048…3071</div><div class="rms-strips" data-rms-strip="1"></div>
<p class="rms-small">The six input-value bands (512 channels each) and the kernel’s two traversal steps (2048 channels each) are different partitions.</p>
</div>
<div class="rms-panel"><h4>Eight SIMD values inside the selected thread</h4>
<p class="rms-small" data-rms-vector-title></p><div class="rms-vector" data-rms-vector></div>
<p class="rms-private" data-rms-private></p>
<h4>Block shared memory · eight FP32 slots</h4><div class="rms-vector" data-rms-shared></div>
<p class="rms-total" data-rms-total></p>
</div>
</div>
<div class="rms-pair rms-bottom">
<div class="rms-panel"><h4>Watch variables and values</h4><pre class="diagram rms-vars" data-rms-vars></pre></div>
<div class="rms-panel"><h4>Exact source at this step</h4><p class="rms-small" data-rms-explanation></p><p data-rms-source></p><pre class="diagram rms-code"><code data-rms-code></code></pre></div>
</div>
<p class="rms-small">Try thread 128: it has no second chunk, but it still joins the reduction and all three barriers. INPUT values are the six teaching bands; gamma=1. Browser arithmetic illustrates the source algorithm, not measured GPU execution.</p>
<script type="application/json" data-rms-scenes>{data}</script>
</section><script>{js}</script>'''
