"""Add reading aids while retaining every existing call and explanation."""
import html
import re


LIFECYCLE_LINKS = [
    ('packages', '00 Build'),
    ('lifecycle-phase-startup', '01 Startup'),
    ('graph-prepare', '02 Trace'),
    ('compiler', '03 Compile'),
    ('model-init', '04 Init'),
    ('stage-00', '05 Request'),
    ('runtime', '06 Execute'),
    ('host-result', '07 Host result'),
    ('lifecycle-phase-next-step', '08 Next step'),
]


def navigation(stages):
    lifecycle = ''.join(f'<a href="#{anchor}">{label}</a>'
                        for anchor, label in LIFECYCLE_LINKS)
    stage_links = ''.join(
        f'<a href="#stage-{i:02}"><b>{i:02}</b> {html.escape(title)}</a>'
        for i, (title, _, _) in enumerate(stages))
    return (
        '<nav class="lifecycle-links" aria-label="Lifecycle">' + lifecycle + '</nav>'
        '<details class="stage-jumps"><summary>Model stages 00–22</summary>'
        '<nav class="stage-links" aria-label="Jump to a model stage">' + stage_links
        + '<a class="enhancement-link" href="#enhancement-decode-watch">'
        '<b>Watch</b> Prefill → decode at the bottom</a></nav></details>')


def enhance_reading(root, sources, md):
    from catalog import HERE
    from full_call_stack import render_notes
    from full_call_stack_tree import Node, require

    raw = (HERE / 'full_call_stack_navigation.md').read_text()
    sections = dict(re.findall(
        r'<!-- comment:([\w-]+) -->\n(.*?)(?=<!-- comment:|\Z)', raw, re.S))
    rendered = {key: render_notes(value, sources, md)
                for key, value in sections.items()}

    def by_id(ident):
        return next(node for node in root.walk() if node.ident == ident)

    def rename(node, label, key, alias=''):
        # Keep the exact former heading, including links/highlights. Appending
        # comments preserves all previously generated comment IDs as well.
        old_label = node.label
        node.comments.append((
            'Original guide heading · retained wording',
            '<p>The individual stage guide used this heading:</p>'
            '<pre>' + old_label + '</pre>'
            '<p>The connected tree uses the lifecycle number shown above.</p>',
            'original-heading-' + key))
        node.label = ((f'<span id="{alias}"></span>' if alias else '')
                      + '<span class="lifecycle-label">' + html.escape(label) + '</span>')

    rename(by_id('packages'), '00 · BUILD / INSTALL · prepare reusable Mojo implementation packages', 'build')
    rename(require(root, 'A · STARTUP'),
           '01 · STARTUP · PipelineRegistry.retrieve_factory(pipeline_config)',
           'startup', 'lifecycle-phase-startup')
    rename(by_id('setup'), '01.1 · STARTUP · TextGenerationPipeline.__init__(...)', 'model-startup')
    rename(by_id('graph-prepare'), '02 · TRACE · spec.trace()', 'trace')
    rename(by_id('compiler'), '03 · COMPILE · session.compile_reusing_mefs(traced_graph)', 'compile')
    rename(by_id('model-init'), '04 · INIT · session.init_all(compiled, weights_registry=weights)', 'init')
    rename(by_id('stage-00'),
           '05 · REQUEST · API coroutine: await TokenGeneratorPipeline.next_token_chunk(request)', 'request')
    for needle, label, key in [
        ('B1 · prompt is text', '05.1 · INPUT · prompt is text → await encode(text, add_special_tokens=True)', 'text-input'),
        ('B2 · prompt is a list', '05.2 · INPUT · prompt is a list of IDs → encode(existing_IDs)', 'ids-input'),
        ('B3 · messages list', '05.3 · INPUT · messages list → render chat, then encode the rendered string', 'chat-input'),
        ('C · BEFORE SUBMISSION', '05.4 · REQUEST · resume next_token_chunk with the new context', 'submission'),
        ('D · LATER, MODEL WORKER', '06 · EXECUTE · TextGenerationScheduler.run_iteration()', 'worker'),
        ('E · WORKER → API HANDOFF', '07.1 · HOST RESULT · scheduler publishes responses to its output queue', 'handoff'),
    ]:
        rename(require(root, needle), label, key)
    rename(by_id('runtime'), '06.1 · EXECUTE · LlamaModelBase.execute(model_inputs)', 'decoder-execute')
    rename(by_id('host-result'),
           '07 · HOST RESULT · copy generated IDs into a host-visible staging buffer', 'host-result')
    rename(require(root, 'F · NEXT MODEL STEP'),
           '08 · NEXT STEP · use the sampled ID as numerical input if generation continues',
           'next-step', 'lifecycle-phase-next-step')
    rename(by_id('reuse'), 'RESOURCE REFERENCE · reuse and lifetime across calls', 'reuse')
    root.comments.append(('Lifecycle numbers · follow one model and one request',
                          rendered['lifecycle-map'], 'lifecycle-map'))
    root.comments.append(('Example path · hardware, shapes and conditional branches',
                          rendered['example-scope'], 'example-path-scope'))

    def route(node, key, title, short):
        note = '<span class="example-path">EXAMPLE PATH</span> ' + html.escape(short)
        node.notes.append(note)
        node.order.insert(0, note)
        node.comments.append((title, rendered[key], 'example-path-' + key))

    route(by_id('stage-02'), 'norm', 'Path watch · standalone norm and target-specific row scheduling',
          'Follow standalone ReduceRMSNorm here. Keep the retained H100 row-count example separate from the A100 GEMM example.')
    route(require(root, 'GPU specialization → _matmul_gpu → _matmul_gpu_impl'),
          'qkv', 'Path watch · A100 generic GEMM used for the QKV mathematics',
          'The worked A100 example follows generic multistage GEMM with the stated tile; an actual tuning-table match can select a different configuration first.')
    route(by_id('stage-06'), 'rope', 'Path watch · RoPE and KV append share one traversal',
          'Follow the illustrated grid-stride callback route. W=8 is the teaching SIMD width; Q/K rotate and K/V write into this layer’s cache.')
    route(by_id('attention-execute'), 'attention', 'Path watch · selected A100 FA2 prefill attention',
          'Follow the supported NVIDIA FA2 prefill branch for this A100 example: scores → online softmax → weighted V stay within the attention operation.')
    route(by_id('stage-14'), 'ffn', 'Path watch · joined gate/up and down projections',
          'Use the same illustrative A100 tile family with each FFN matrix’s own M/N/K; its grids differ from QKV.')
    route(by_id('stage-21'), 'head', 'Path watch · the head’s kernel selection remains conditional',
          'The head has M=1, N=32000, K=4096. Follow the later GEMV explanation only if earlier dispatch branches have not returned.')

    alternatives = [
        ('CPU specialization →', 'CPU alternative · the worked GEMM example follows the A100 GPU branch.'),
        ('forced MODULE_USE_VENDOR_BLAS →', 'Vendor alternative · enabled when forced; the worked generic-GEMM example assumes this flag is False.'),
        ('Blackwell tcgen05 target →', 'Hardware alternative · SM100 / Blackwell; the worked example selects A100 / SM80.'),
        ('H100 record → try SM90', 'Hardware alternative · SM90 / H100; the worked example selects A100 / SM80.'),
    ]
    for needle, text in alternatives:
        node = require(root, needle)
        note = '<span class="alternative-path">ALTERNATIVE</span> ' + html.escape(text)
        node.notes.append(note)
        node.order.insert(0, note)
    fused_norm = by_id('lifecycle-execute-fused-norm')
    note = ('<span class="alternative-path">CONDITIONAL FUSION</span> '
            'Follow this branch when the compiler selects residual + RMSNorm fusion; '
            'the standalone norm branch explains the unfused calculation.')
    fused_norm.notes.append(note)
    fused_norm.order.insert(0, note)

    # Append one enhancement to the bottom of the same connected tree.
    enhancement = Node('Enhancement · one request through prefill and two decode steps',
                       ident='enhancement-decode-cycle')
    enhancement.comments.append((
        'Watch · input rows, RoPE positions, KV lengths and retained resources',
        rendered['decode-cycle'], 'enhancement-decode-watch'))
    root.children.append(enhancement)
