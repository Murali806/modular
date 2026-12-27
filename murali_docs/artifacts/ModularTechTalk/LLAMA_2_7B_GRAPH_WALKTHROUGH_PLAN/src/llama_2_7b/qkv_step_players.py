"""Source excerpts and accessible shells for the nine 04a.00 animations."""

import html

from gather_mojo_kernel import highlighted_mojo
from gather_mojo_lessons import highlighted_gather_python


# Use source anchors rather than copied or simplified kernel code. Every line
# displayed in a player is checked against the implementation by the validator.
STEP_SNIPPETS = {
    "step-threads": ("q_config", "    def num_warps_m(self)", "        )"),
    "step-lane": ("q_tensor_core", "    def _c_fragment_coord[", "            )"),
    "step-shared": ("llama_gemm_multistage", "    var a_smem = external_memory[", "    comptime a_smem_layout = row_major[BM, BK]()"),
    "step-prefetch": ("llama_gemm_multistage", "    # Prefetch (num_pipeline_stages - 1) stages.", "        barrier()"),
    "step-refill": ("llama_gemm_multistage", "                    var prefetch_tile_id =", "                            b_iter._incr()", "    for k_tile_id in range(num_iters):"),
    "step-advance": ("llama_gemm_multistage", "                    async_copy_commit_group()", "                    b_smem_iter._incr()", "    for k_tile_id in range(num_iters):"),
    "step-load": ("llama_gemm_multistage", "    comptime for i in range(k_group_size):", "        _load_b_frags(b_warp_tile, i, i, Int(warp_x), mma_op, b_reg_native)"),
    "step-runtime-load": ("llama_gemm_multistage", "                comptime kidx = Int(k_mma_next % UInt32(num_k_mmas))", "                )", "    for k_tile_id in range(num_iters):", 3),
    "step-mma-loop": ("q_tensor_core", "        comptime for m_mma in range(num_m_mmas):", "                c_frag.store[alignment=c_align]((c_index, 0), accum)", "    def mma("),
    "step-store-layout": ("llama_gemm_multistage", "        comptime thread_rows = WARP_SIZE * simd_size // WN", "        comptime warp_layout = row_major[thread_rows, thread_cols]()"),
    "step-input-bounds": ("llama_gemm_multistage", "    var a_row0 = block_m * BM", "    )"),
    "step-output-bounds": ("llama_gemm_multistage", "    var warp_row = block_m * BM + Int(warp_y) * WM", "    )"),
    "step-warp-reduce": ("llama_gemm_multistage", "    # reduce within the threadblock", "            return"),
    "step-workspace": ("llama_matmul_gpu", "    if runtime_config.num_k_partitions > 1:", "            work_space_data, row_major(runtime_config.num_k_partitions, M, N)", "def _multistage_gemm_runtime_impl[", 1),
    "step-split-launch": ("llama_matmul_gpu", "        else:", "            )", "        comptime gemm_kernel_type = multistage_gemm_split_k_kernel["),
    "step-split-reduce": ("llama_matmul_gpu", "        _split_k_reduce_impl[", "        ](c, tensor_work_space, epilogue_fn, compute_fn, ctx)", "def _multistage_gemm_runtime_impl["),
    "step-split-dtype": ("q_config", "    comptime split_k_reduction_scheme = get_defined_int[", "    comptime split_k_reduction_type = Self.c_type if Self.OUTPUT_PRECISION == Self.split_k_reduction_scheme else Self.accum_type"),
    "step-enqueue": ("llama_matmul_gpu", "            ctx.enqueue_function[gemm_kernel_type](", "            )", "            comptime gemm_kernel_type = multistage_gemm_kernel["),
    "step-qkv": ("attention", "        # QKV matmul via StackedLinear", "        qkv = self.qkv_proj(x)"),
    "step-attention": ("attention", "        attn_out = flash_attention_ragged(", "        )"),
}

PLAYERS = {
    1: ("Grid and block dimensions", ("grid", "step-threads", "step-enqueue"),
        "512 × 12288 output → 4 × 96 block tiles → 4 warps/block → 128 threads/block."),
    2: ("Block, warp and accumulator owner", ("warp-map", "step-lane", "accumulators"),
        "Q[5,130] → logical block (0,1) → warp 0 → lane 21's accumulator fragment."),
    3: ("Load, wait and reuse shared slots", ("step-shared", "step-prefetch", "step-refill", "step-advance", "step-load"),
        "Global A/W chunks → four shared slot pairs → wait + barrier → warp fragments."),
    4: ("Follow all 128 K chunks", ("accumulators", "step-load", "step-runtime-load", "mma", "step-mma-loop", "k-count"),
        "Zero accumulators → load operands → two K=16 contributions/chunk → repeat 128 chunks."),
    5: ("Calculate the 7.5 example", ("mma", "step-mma-loop", "step-lane"),
        "0 → +0.5 → +2 → −3 → +8 → 7.5. The remaining 4092 products are zero."),
    6: ("Cast, regroup and store", ("stage-output", "step-store-layout", "store"),
        "FP32 in lane 21 → BF16 shared staging → barrier → eight-value store by lane 8 → C."),
    7: ("Full tiles, partial tiles and decode", ("grid", "step-input-bounds", "step-output-bounds", "store"),
        "M=512: full tiles. M=513: last tile has one valid row. Decode: each output still sums 4096 products."),
    8: ("Ordinary K, warp partitions and grid split-K", ("k-count", "mma", "store", "step-warp-reduce", "step-workspace", "step-split-launch", "step-split-dtype", "step-split-reduce"),
        "Ordinary: keep sums in one block. Warp split: join inside block. Grid split: workspace → reduction."),
    9: ("From GEMM to RoPE and the cache", ("step-qkv", "step-enqueue", "mma", "store", "rope", "step-attention"),
        "Python records the handoff → host enqueues GEMM → GPU writes C → dependency → RoPE / KV store → attention."),
}


def render_step(number, sources, source_span, source_url):
    title, snippets, fallback = PLAYERS[number]
    prefix = f"q-step-{number}"
    figures = []
    options = []
    for key in snippets:
        alias, first, last, code = source_span(sources, key)
        path = sources[alias]["path"]
        language = "python" if path.endswith(".py") else "mojo"
        highlight = highlighted_gather_python if language == "python" else highlighted_mojo
        lines = "\n".join(
            f'<span class="qsp-line" data-line="{first + i}">{highlight(line)}</span>'
            for i, line in enumerate(code.split("\n"))
        )
        figures.append(
            f'<figure class="qsp-source" data-source="{key}" data-path="{html.escape(path)}" '
            f'data-first="{first}" data-last="{last}">'
            '<figcaption>SOURCE · '
            f'<a href="{source_url(sources, alias, first)}">{html.escape(path)}:{first}–{last}</a>'
            '</figcaption>'
            f'<pre tabindex="0" class="{language}-source unified-source" aria-label="{language.title()} source excerpt">'
            f'<code class="language-{language}">{lines}</code></pre></figure>'
        )
        options.append(f'<option value="{key}">{html.escape(key.removeprefix("step-").replace("-", " "))}</option>')

    extra = ""
    if number == 4:
        extra = (f'<label>Chunk <input id="{prefix}-chunk" data-action="chunk" type="number" min="0" max="127" value="0"></label>'
                 '<button type="button" data-action="finish">Finish K</button>')
    elif number == 6:
        extra = ('<label>Values <select data-action="fixture">'
                 '<option value="sparse">7.5 example</option><option value="dense">Show rounding: 15300</option></select></label>')
    elif number == 7:
        extra = ('<label>Rows <select data-action="rows">'
                 '<option value="513">513 · partial tile</option><option value="512">512 · full tile</option>'
                 '<option value="1">1 · decode</option></select></label>')
    elif number == 8:
        extra = ('<label>Schedule <select data-action="mode">'
                 '<option value="grid">Grid split-K · 4 partitions</option>'
                 '<option value="ordinary">Ordinary · 1 block</option>'
                 '<option value="warp">Warp split-K · 2 groups</option></select></label>'
                 '<label data-workspace>Workspace <select data-action="precision">'
                 '<option value="bf16">BF16 · default define</option><option value="fp32">FP32 · override</option></select></label>')

    return (
        f'<section class="q-step-player" id="{prefix}" data-player="{number}" aria-label="Step {number}: {title}">'
        '<div class="qsp-controls" hidden>'
        f'<strong>{number} · {title}</strong>'
        '<div class="qsp-buttons"><button type="button" data-action="back" aria-label="Previous frame">←</button>'
        '<button type="button" data-action="play" aria-pressed="false">Play</button>'
        '<button type="button" data-action="next" aria-label="Next frame">Next →</button>'
        '<button type="button" data-action="reset">Reset</button>'
        '<label>Speed <select data-action="speed"><option value="0.5">½×</option><option value="1" selected>1×</option>'
        '<option value="2">2×</option></select></label>' + extra + '</div>'
        f'<label class="qsp-scrub">Frame <input type="range" data-action="seek" min="0" max="1" value="0" aria-label="Step {number} animation frame">'
        '<output data-view="frame"></output></label></div>'
        '<div class="qsp-banner"><strong data-view="title">'+html.escape(title)+'</strong>'
        '<p data-view="description">'+html.escape(fallback)+'</p></div>'
        '<div class="qsp-layout"><div class="qsp-visual">'
        '<div data-view="diagram" class="qsp-diagram"><p>'+html.escape(fallback)+'</p></div>'
        '<div data-view="watches" class="qsp-watches"></div>'
        '<p data-view="math" class="qsp-equation"></p>'
        '<p data-view="note" class="qsp-note"></p></div>'
        '<div class="qsp-code"><label class="qsp-source-picker" hidden>Source excerpt '
        '<select data-action="source">'+''.join(options)+'</select></label>'
        '<p data-view="code-note" class="qsp-code-note">Exact source excerpts; follow the highlighted lines while playing.</p>'
        + ''.join(figures) + '</div></div>'
        '<p class="qsp-caption">SOURCE · A100 teaching sequence; animation separates actions to make them readable. '
        'Numbers are calculated examples, not measured GPU timing.</p>'
        + (f'<a class="qsp-next-step" href="#q-step-{number + 1}">Next animation · {number + 1} →</a>' if number < 9 else '')
        + '</section>'
    )
