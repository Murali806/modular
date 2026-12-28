"""Build the Q projection reader and its linked A100 guides."""

import html
import re
import runpy
import textwrap

from catalog import HERE, OUT, REPO, REVISION, load_sources
from gather_mojo_kernel import highlighted_mojo
from gather_mojo_lessons import highlighted_gather_python
from q_projection import REFERENCES as SHARED_REFERENCES
from qkv_step_players import STEP_SNIPPETS, render_step
from qkv_source_walkthrough import prepare as prepare_full_source, render_shell, write_assets as write_full_source_assets


PAGE = "q_projection_algo_py_mojo.html"
HARDWARE_PAGE = "a100_execution_hardware.html"
CONFIG_PAGE = "a100_matmul_config_selection.html"
EXTRA_SOURCES = {
    "q_config": "max/kernels/src/linalg/utils_gpu.mojo",
    "q_tensor_core": "max/kernels/src/layout/tensor_core.mojo",
    "q_ampere_dispatch": "max/kernels/src/linalg/matmul/gpu/sm80/dispatch.mojo",
    "q_cuda_targets": "max/mojo/max/_plugin/cuda/targets.mojo",
}
REFERENCES = SHARED_REFERENCES | {
    "attention-class": ("attention", "class AttentionWithRope("),
    "stack-class": ("llama_stacked", "class StackedLinear("),
    "stack-children": ("llama_stacked", "            for name, out_dim in zip(names, out_dims, strict=True):"),
    "stack-names": ("llama_stacked", "    def _omit_module_attr_name(self)"),
    "linear-weight": ("linear", "            self.weight = Weight("),
    "linear-math": ("linear", "        return ops.matmul(x, weight.T, out_dtype=out_dtype)"),
    "config": ("q_config", "struct MatmulConfig["),
    "config-threads": ("q_config", "    def num_threads(self)"),
    "config-grid": ("q_config", "    def grid_dim(self"),
    "config-shared": ("q_config", "def _shared_memory_usage["),
    "config-select": ("q_config", "def select_config["),
    "config-score": ("q_config", "            var work_per_SM ="),
    "a100-lookup": ("llama_matmul_gpu", "                    comptime Ms: List[Int32] = ["),
    "a100-table": ("q_ampere_dispatch", "def get_dispatch_table["),
    "a100-target": ("q_cuda_targets", "comptime A100 ="),
    "block-map": ("llama_gemm_multistage", "    var block_idx_swizzle = block_swizzle("),
    "shared-buffers": ("llama_gemm_multistage", "    # Prepare circular shared memory buffer for A and B."),
    "input-tiles": ("llama_gemm_multistage", "    var a_row0 = block_m * BM"),
    "prefetch": ("llama_gemm_multistage", "    # Prefetch (num_pipeline_stages - 1) stages."),
    "mma-call": ("llama_gemm_multistage", "        mma_op.mma("),
    "mma-shape": ("q_tensor_core", "def get_mma_shape["),
    "fragment-size": ("q_tensor_core", "def get_fragment_size["),
    "accumulators": ("llama_gemm_multistage", "    comptime accum_type = get_accum_type[a_type]()"),
    "store-stage": ("llama_gemm_multistage", "    # Store FP32 mma results to half precision buffer in global memory."),
    "store-bounds": ("llama_gemm_multistage", "    var c_tile_in_range = ("),
    "store-coords": ("llama_gemm_multistage", "        var thread_row = warp_row + (Int(ln_id) // threads_n) * rows_per_vec"),
    "split-k": ("llama_matmul_gpu", "    if runtime_config.num_k_partitions > 1:"),
    "lambda-store": ("gather_tensor_access", "    def _lambda_store["),
    "warp-coordinates": ("llama_gemm_multistage", "    var warp_y, warp_x = divmod(warp_id, UInt32(num_warps_n))"),
    "runtime-forward": ("llama_matmul_gpu", "            def _multistage_gemm_runtime["),
    "tensor-core-mma": ("q_tensor_core", "    def mma("),
}

# Inclusive source anchors; the optional scope disambiguates repeated lines.
SNIPPETS = {
    **STEP_SNIPPETS,
    "construct": ("attention", "        q_weight_dim = self.kv_params.head_dim * num_attention_heads", "            clip_weight=clip_qkv,", None, 1),
    "children": ("llama_stacked", "            for name, out_dim in zip(names, out_dims, strict=True):", "                )"),
    "weight": ("linear", "            self.weight = Weight(", "            )"),
    "stack-property": ("llama_stacked", "    def stacked_weight(self)", "        return self._concat_child_weights()"),
    "stack-collect": ("llama_stacked", "        weights: list[TensorValue] = [", "        ]"),
    "stack-concat": ("llama_stacked", "        wstacked = ops.concat(weights)", "        wstacked = ops.concat(weights)"),
    "stack-call": ("llama_stacked", "    def __call__(self, x: TensorValue)", "        return result"),
    "linear": ("linear", "        return ops.matmul(x, weight.T, out_dtype=out_dtype)", "        return ops.matmul(x, weight.T, out_dtype=out_dtype)"),
    "graph": ("stage_graph_matmul", "    lhs = TensorValue(lhs)", "    return TensorValue(result)"),
    "adapter": ("reg_linalg", '@extensibility.register("mo.matmul", type="gpu")', '        comptime assert not packed_b, "packed B is only supported on CPU"'),
    "epilogue": ("reg_linalg", "        def epilogue_fn[", "            )", 'struct MatmulGPU:'),
    "compute": ("reg_linalg", "        def output_compute_fn[", "            )", 'struct MatmulGPU:'),
    "adapter-plain": ("reg_linalg", "        else:", "            )", "struct MatmulGPU:"),
    "enqueue": ("llama_matmul_gpu", "            comptime gemm_kernel_type = multistage_gemm_kernel[", "            )", "def _multistage_gemm_runtime_impl["),
    "grid": ("q_config", "    def grid_dim(self", "        return Index(self.num_threads(), 1, 1)"),
    "warp-map": ("llama_gemm_multistage", "    var block_m = Int(block_idx_swizzle[1])", "    var warp_y, warp_x = udivmod(warp_id, num_warps_n)"),
    "accumulators": ("llama_gemm_multistage", "    comptime accum_type = get_accum_type[a_type]()", "    ).fill(0)", "def _multistage_gemm_kernel_impl["),
    "mma": ("llama_gemm_multistage", "        mma_op.mma(", "        )"),
    "wait": ("llama_gemm_multistage", "        # Guard stage 0.", "        barrier()"),
    "k-count": ("llama_gemm_multistage", "        uceildiv(ufloordiv(K, num_warp_k_partitions), BK),", "        num_b_rows=b_valid_rows,"),
    "stage-output": ("llama_gemm_multistage", "        copy_local_to_shared[", "        barrier()", "    # Store FP32 mma results to half precision buffer in global memory."),
    "store": ("llama_gemm_multistage", "            if c_tile_in_range:", "                    dst_num_valid_rows=max(0, M - warp_row),", "    # Store FP32 mma results to half precision buffer in global memory.", 1),
    "split-k": ("llama_matmul_gpu", "    if runtime_config.num_k_partitions > 1:", "        )", "def _multistage_gemm_runtime_impl[", 7),
    "rope": ("attention", "        # Fused rope + split + KV store.", "        xq = xq.reshape((-1, self.n_heads, self.kv_params.head_dim))"),
}


def source_span(sources, key):
    alias, first, last, *options = SNIPPETS[key]
    scope = options[0] if options else None
    extend = options[1] if len(options) > 1 else 0
    lines = sources[alias]["text"].splitlines()
    start_at = next(i for i, line in enumerate(lines) if scope in line) if scope else 0
    matches = [i for i in range(start_at, len(lines)) if first in lines[i]]
    start = matches[0]
    end = next(i for i in range(start, len(lines)) if last == lines[i]) + extend
    return alias, start + 1, end + 1, textwrap.dedent("\n".join(lines[start:end + 1]))


def source_url(sources, alias, line, source_prefix="../"):
    if alias in EXTRA_SOURCES:
        return f'https://github.com/Murali806/modular/blob/{REVISION}/{sources[alias]["path"]}#L{line}'
    return f"{source_prefix}sources.html?file={alias}&amp;line={line}"


def render_text(raw, sources, md, *, source_prefix="../"):
    if "[[qkv-animation]]" in raw:
        raw = raw.replace(
            "[[qkv-animation]]",
            (HERE / "qkv_projection_animation.html").read_text(),
        )
    held = {}

    def hold(value):
        token = f"QIMPLREF{len(held)}END"
        held[token] = value
        return token

    def snippet(match):
        key = match[1]
        alias, first, last, code = source_span(sources, key)
        path = html.escape(sources[alias]["path"])
        language = "python" if path.endswith(".py") else "mojo"
        highlight = highlighted_gather_python if language == "python" else highlighted_mojo
        return hold(
            '<figure class="q-source"><figcaption>SOURCE · '
            f'<a href="{source_url(sources, alias, first, source_prefix)}">{path}:{first}–{last}</a>'
            '</figcaption>'
            f'<pre tabindex="0" class="{language}-source unified-source" data-snippet="{key}" '
            f'data-file="{alias}" data-first="{first}" data-last="{last}">'
            f'<code class="language-{language}">{highlight(code)}</code></pre></figure>'
        )

    def source_link(match, *, new_tab=False):
        alias, needle, *scopes = REFERENCES[match[1]]
        lines = sources[alias]["text"].splitlines()
        hits = [i for i, line in enumerate(lines) if needle in line]
        selector = scopes[0] if scopes else 1
        if isinstance(selector, str):
            first = next(i for i, line in enumerate(lines) if selector in line)
            line = next(i for i in hits if i >= first) + 1
        else:
            line = hits[selector - 1] + 1
        title = html.escape(f'{sources[alias]["path"]}:{line}', quote=True)
        url = (f"{PAGE}#q-source-5-file-{alias}-L{line}" if new_tab
               else source_url(sources, alias, line, source_prefix))
        attrs = ' target="_blank" rel="noopener"' if new_tab else ''
        return hold(f'<a href="{url}" title="{title}"{attrs}>'
                    + html.escape(match[2]) + '</a>')

    raw = re.sub(r"\[\[qkv-step:([1-9])\]\]",
                 lambda match: hold(render_step(int(match[1]), sources, source_span, source_url)), raw)
    raw = re.sub(r"\[\[qkv-source:([56])\]\]",
                 lambda match: hold(render_shell(int(match[1]))), raw)
    raw = re.sub(r"\[\[snippet:([a-z-]+)\]\]", snippet, raw)
    raw = re.sub(r"\[\[source-tab:([a-z0-9-]+)\|([^\n]+?)\]\]",
                 lambda match: source_link(match, new_tab=True), raw)
    raw = re.sub(r"\[\[([a-z0-9-]+)\|([^\n]+?)\]\]", source_link, raw)
    body = md(raw)
    for token, value in held.items():
        body = body.replace(f"<p>{token}</p>", value).replace(token, value)
    body = re.sub(r"(<table>.*?</table>)", r'<div class="table-scroll">\1</div>', body, flags=re.S)
    assert not re.search(r"\[\[(?:snippet:|source-tab:|[a-z-]+\|)|QIMPLREF", body)
    return body


def render(sources, md):
    raw = (HERE / "q_projection_algo_py_mojo.md").read_text()
    sections = re.findall(r"<!-- q-section:([a-z0-9-]+)\|([^\n]+) -->\n(.*?)(?=<!-- q-section:|\Z)", raw, re.S)
    assert len(sections) == 10
    result = render_text(raw.split("<!-- q-section:", 1)[0], sources, md)
    for slug, title, body in sections:
        result += f'<details class="q-section" id="{slug}"><summary>{html.escape(title)}</summary><div class="q-content">'
        topics = re.findall(r"<!-- q-topic:([a-z0-9-]+)\|([^\n]+) -->\n(.*?)(?=<!-- q-topic:|\Z)", body, re.S)
        result += render_text(body.split("<!-- q-topic:", 1)[0], sources, md)
        for i, (topic_id, label, content) in enumerate(topics):
            result += f'<details class="q-topic" id="{topic_id}"><summary>{html.escape(label)}</summary><div class="q-content">'
            result += render_text(content, sources, md)
            if i + 1 < len(topics):
                next_id, next_label, _ = topics[i + 1]
                result += f'<p class="q-next"><a href="#{next_id}">Next · {html.escape(next_label)} →</a></p>'
            result += '</div></details>'
        result += '</div></details>'
    return result


def build_hardware_page(folder, sources, md):
    hardware_folder = folder.parent.parent / "driver_hardware" / "nvidia"
    assets = "../../llama_2_7b/kernels/"
    guides = (
        (HARDWARE_PAGE, "NVIDIA A100 · execution hierarchy and physical hardware", 40,
         CONFIG_PAGE, "How MAX selects a matmul config", "A100 hardware sections", (
             ("a100-sm-thread-counts", "SM and thread counts"),
             ("q-execution-primer", "Grid → thread hierarchy"),
             ("q-hardware-map", "A100 hardware diagram"),
             ("q-physical-inventory", "Physical resource counts"),
             ("q-scheduler-explorer", "Scheduling animation"),
         )),
        (CONFIG_PAGE, "A100 · how MAX selects a matmul config", 24,
         HARDWARE_PAGE, "A100 hardware guide", "A100 configuration sections", (
             ("a100-config-route", "1 · Dispatch"),
             ("a100-config-candidates", "2 · Candidates"),
             ("a100-config-score", "3 · Selection"),
             ("a100-config-launch", "4 · Launch"),
             ("a100-config-residency", "5 · Residency"),
         )),
    )
    hardware_folder.mkdir(parents=True, exist_ok=True)
    for filename, title, budget_kib, other_page, other_label, nav_label, sections in guides:
        raw = (HERE.parent / "driver_hardware" / "nvidia" / filename.replace(".html", ".md")).read_text()
        section_nav = "".join(f'<a href="#{anchor}">{label}</a>' for anchor, label in sections)
        page = ('<!doctype html><html lang="en" data-theme="dark"><head><meta charset="utf-8">'
            '<meta name="viewport" content="width=device-width,initial-scale=1">'
            '<meta name="color-scheme" content="light dark">'
            f'<title>{title}</title>'
            f'<script src="{assets}gather_mojo_theme.js"></script>'
            f'<link rel="stylesheet" href="{assets}gather_mojo_basics.css">'
            f'<link rel="stylesheet" href="{assets}q_projection_algo_py_mojo.css"></head><body>'
            '<label id="theme-picker" class="theme-picker" hidden>Theme '
            '<select id="theme-select" aria-label="Choose page theme">'
            '<option value="dark">VS Code dark</option><option value="light">Light</option>'
            '<option value="codex">Codex CLI prompt shell</option></select></label>'
            f'<main id="main"><h1>{title}</h1>'
            '<nav aria-label="Hardware guide pages">'
            f'<a href="{assets}{PAGE}#q-math-overview">← Q projection · 04a.00</a> · '
            f'<a href="{other_page}">{other_label}</a> · '
            '<a href="memory_access_for_kernels.html">GPU memory access</a></nav>'
            f'<nav class="q-nav" aria-label="{nav_label}">{section_nav}</nav>'
            '<div class="q-content">'
            + render_text(raw, sources, md, source_prefix="../../llama_2_7b/")
            + f'</div></main><script src="{assets}q_projection_algo_py_mojo.js"></script></body></html>')
        assert len(page.encode()) <= budget_kib * 1024, f"{filename} is {len(page.encode())} bytes"
        (hardware_folder / filename).write_text(page)


def build_page(folder, sources, md, *, related_pages=True):
    sources = sources | {alias: {"path": path, "text": (REPO / path).read_text()}
                         for alias, path in EXTRA_SOURCES.items()}
    full_catalog, full_files = prepare_full_source(sources)
    page = ('<!doctype html><html lang="en" data-theme="dark"><head><meta charset="utf-8">'
            '<meta name="viewport" content="width=device-width,initial-scale=1">'
            '<meta name="color-scheme" content="light dark">'
            '<title>Q projection · Python, Mojo and one kernel step by step</title>'
            '<script src="gather_mojo_theme.js"></script>'
            '<link rel="stylesheet" href="gather_mojo_basics.css">'
            '<link rel="stylesheet" href="q_projection_algo_py_mojo.css">'
            '<link rel="stylesheet" href="qkv_projection_animation.css">'
            '<link rel="stylesheet" href="qkv_step_players.css">'
            '<link rel="stylesheet" href="qkv_source_walkthrough.css"></head><body>'
            '<label id="theme-picker" class="theme-picker" hidden>Theme '
            '<select id="theme-select" aria-label="Choose page theme">'
            '<option value="dark">VS Code dark</option><option value="light">Light</option>'
            '<option value="codex">Codex CLI prompt shell</option></select></label>'
            '<main id="main"><h1>Q projection · Python ↔ Mojo</h1>'
            '<nav aria-label="Q projection pages"><a href="q_projection.html">Q call stack</a> · '
            '<a href="rmsnorm_algo_py_mojo.html">RMSNorm reference</a></nav>'
            + render(sources, md)
            + '</main><script src="q_projection_algo_py_mojo.js"></script>'
            '<script src="qkv_projection_model.js"></script>'
            '<script src="qkv_projection_animation.js"></script>'
            '<script src="qkv_step_model.js"></script>'
            '<script src="qkv_step_players.js"></script>'
            '<script src="qkv_source_catalog.js"></script>'
            '<script src="qkv_source_walkthrough.js"></script></body></html>')
    # Complete files load on demand; sections 07/08 retain the requested Q&As offline.
    assert len(page.encode()) <= 256 * 1024, f"Page is {len(page.encode())} bytes"
    (folder / PAGE).write_text(page)
    for name in (
        "q_projection_algo_py_mojo.css", "q_projection_algo_py_mojo.js",
        "qkv_projection_animation.css", "qkv_projection_model.js",
        "qkv_projection_animation.js",
        "qkv_step_players.css", "qkv_step_model.js", "qkv_step_players.js",
    ):
        (folder / name).write_text((HERE / name).read_text())
    write_full_source_assets(folder, full_catalog, full_files)
    if not related_pages:
        return
    build_hardware_page(folder, sources, md)
    runpy.run_path(
        str(HERE.parent / "driver_hardware/nvidia/puzzle_16_manual_tiling.py"),
        run_name="puzzle_16_guide",
    )["build"](folder.parent.parent / "driver_hardware/nvidia")


if __name__ == "__main__":
    import argparse
    from build import md
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--page-only", action="store_true",
                        help="Build only the Q projection reader and its assets.")
    args = parser.parse_args()
    build_page(OUT / "kernels", load_sources(), md, related_pages=not args.page_only)
    print(f"Built {PAGE} and its assets."
          if args.page_only else
          f"Built {PAGE}, {HARDWARE_PAGE}, {CONFIG_PAGE} and their shared assets.")
