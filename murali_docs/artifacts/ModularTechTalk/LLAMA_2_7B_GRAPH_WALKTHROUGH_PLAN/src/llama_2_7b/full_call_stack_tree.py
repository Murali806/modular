"""Assemble one connected lifecycle tree from the existing detailed call trees.

The source pages stay independent. Here their call subtrees are grafted under
the single startup/trace/compile/request execution that actually owns them.
Native details are comments on calls, never separate stage/lifecycle cards.
"""
from dataclasses import dataclass, field
from html.parser import HTMLParser
import html
import re


@dataclass
class Node:
    label: str
    children: list = field(default_factory=list)
    notes: list = field(default_factory=list)
    comments: list = field(default_factory=list)
    ident: str = ''
    origin: str = ''
    order: list = field(default_factory=list)

    def find(self, needle):
        from full_call_stack import plaintext
        if needle in plaintext(self.label):
            return self
        for child in self.children:
            found = child.find(needle)
            if found:
                return found
        return None

    def walk(self):
        yield self
        for child in self.children:
            yield from child.walk()


class Lines(HTMLParser):
    """Split HTML at text newlines while keeping every individual line balanced."""
    def __init__(self, raw):
        super().__init__(convert_charrefs=False)
        self.lines, self.out, self.tags = [], [], []
        self.feed(raw)
        self.flush(final=True)

    def flush(self, final=False):
        self.lines.append(''.join(self.out) + ''.join(f'</{tag}>' for tag, _ in reversed(self.tags)))
        self.out = [] if final else [re.sub(r'\s+id="[^"]*"', '', start) for _, start in self.tags]

    def handle_starttag(self, tag, attrs):
        from full_call_stack import VOID
        start = self.get_starttag_text()
        self.out.append(start)
        if tag not in VOID:
            self.tags.append((tag, start))

    def handle_startendtag(self, tag, attrs):
        self.out.append(self.get_starttag_text())

    def handle_endtag(self, tag):
        self.out.append(f'</{tag}>')
        if self.tags and self.tags[-1][0] == tag:
            self.tags.pop()

    def handle_data(self, text):
        parts = text.split('\n')
        for i, part in enumerate(parts):
            if i:
                self.flush()
            self.out.append(part)

    def handle_entityref(self, name):
        self.out.append('&' + name + ';')

    def handle_charref(self, name):
        self.out.append('&#' + name + ';')


def remove_prefix(raw, count):
    """Drop visible tree connectors, retaining original spans and source links."""
    remaining = count
    out = []
    for part in re.split(r'(<[^>]+>|&[^;]+;)', raw):
        if part.startswith('<'):
            out.append(part)
        elif part.startswith('&') and part.endswith(';'):
            if remaining:
                remaining -= len(html.unescape(part))
            else:
                out.append(part)
        elif remaining:
            drop = min(len(part), remaining)
            out.append(part[drop:])
            remaining -= drop
        else:
            out.append(part)
    return ''.join(out)


def parse_tree(raw, origin=''):
    """Convert ASCII call indentation to actual parent/child call nodes."""
    from full_call_stack import plaintext
    root = Node('', origin=origin)
    stack = [(-1, root)]
    for line in Lines(raw).lines:
        text = plaintext(line)
        if not text.strip(' │'):
            continue
        match = re.match(r'^([│ ]*)([├└]─ )', text)
        if match:
            column = len(match[1])
            while stack[-1][0] >= column:
                stack.pop()
            node = Node(remove_prefix(line, match.end()), origin=origin)
            stack[-1][1].children.append(node)
            stack[-1][1].order.append(node)
            stack.append((column, node))
        else:
            prefix = re.match(r'^[│ ]*', text)[0]
            if not prefix and stack[-1][1] is root:
                if root.label:
                    root.notes.append(line)
                else:
                    root.label = line
                continue
            while len(stack) > 1 and stack[-1][0] >= len(prefix):
                stack.pop()
            note = remove_prefix(line, len(prefix))
            stack[-1][1].notes.append(note)
            stack[-1][1].order.append(note)
    return root


def outlines(originals):
    """Inspect tree shape during authoring without changing source guides."""
    from full_call_stack import plaintext
    for slug, original in originals.items():
        pres = re.findall(r'<pre\b[^>]*>(.*?)</pre>', original, re.S)
        if not pres:
            continue
        tree = parse_tree(max(pres, key=lambda p: len(plaintext(p))), slug)
        yield slug, tree


def require(tree, needle):
    node = tree.find(needle)
    assert node is not None, f'Missing call subtree: {needle}'
    return node


def mark(node, ident):
    node.ident = ident
    return node


def detach(root, node):
    for parent in root.walk():
        for i, child in enumerate(parent.children):
            if child is node:
                del parent.children[i]
                return node
    raise AssertionError('Cannot detach a missing node')


def replace(root, old, new):
    for parent in root.walk():
        for i, child in enumerate(parent.children):
            if child is old:
                parent.children[i] = new
                parent.order = [new if item is old else item for item in parent.order]
                return
    raise AssertionError('Cannot replace a missing node')


def main_pre(original, slug):
    from full_call_stack import plaintext
    pres = re.findall(r'<pre\b([^>]*)>(.*?)</pre>', original, re.S)
    if slug == 'heads_rope':
        return '\n'.join(body for attrs, body in pres if 'heads-full-stack' in attrs)
    return max((body for _, body in pres), key=lambda p: len(plaintext(p)))


def fragment_pre(node):
    """A short preserved source fragment inside an attached comment."""
    lines = [node.label]

    def visit(parent, stem):
        lines.extend(stem + note for note in parent.notes)
        for i, child in enumerate(parent.children):
            last = i == len(parent.children) - 1
            lines.append(stem + ('└─ ' if last else '├─ ') + child.label)
            visit(child, stem + ('   ' if last else '│  '))

    visit(node, '')
    return '<pre>' + '\n'.join(lines) + '</pre>'


def build_tree(sources, md, originals, rendered):
    """One master tree: package/startup → trace/compile/init → request → result."""
    import json
    from catalog import HERE, OUT
    from full_call_stack import Elements, import_section, plaintext, render_notes, decorate

    def linked(raw):
        value = render_notes('<pre>' + raw + '</pre>', sources, md)
        return re.search(r'<pre[^>]*>(.*?)</pre>', value, re.S)[1]

    def n(label, *children, ident='', notes=()):
        return Node(linked(label), list(children), [linked(text) for text in notes], ident=ident)

    def comment(node, title, body, ident=''):
        node.comments.append((title, body, ident))

    def context(node, key, title):
        comment(node, title, rendered[key])

    rebased = {slug: import_section(raw, f'kernels/{slug}.html', f'orig-{slug}-')
               for slug, raw in originals.items()}
    trees = {slug: parse_tree(main_pre(rebased[slug], slug), slug)
             for slug in ('embedding', 'tokenizer', 'rmsnorm', 'q_projection', 'heads_rope', 'qk')}
    emb, tok, rms, q, rope, attn = [trees[k] for k in
        ('embedding', 'tokenizer', 'rmsnorm', 'q_projection', 'heads_rope', 'qk')]

    # Preserve the established embedding lifecycle as the connected trunk.
    # Its single startup owns trace, compile and initialization already.
    root = Node('Llama 2 7B · one connected lifecycle / call-and-dependency tree', ident='giant-stack-root')
    packages = mark(require(emb, 'A · BUILD / INSTALL'), 'packages')
    packages.children.extend(require(q, 'A · BUILD / INSTALL').children[:2])
    packages.children.extend(require(rms, 'A · BUILD / INSTALL').children[:2])
    startup = mark(require(emb, 'B · PYTHON STARTUP'), 'setup')
    tokenizer_setup = require(tok, 'A · STARTUP')
    tokenizer_setup.children.append(startup)
    root.children = [packages, tokenizer_setup]

    # Object relationships live on the calls that create those objects.
    object_parts = re.split(r'(?=<h3>)', rendered['objects'])
    comment(startup, 'Three model objects · serving wrapper, Python layers, compiled engine',
            ''.join(object_parts[:2]), 'objects')
    single = require(startup, 'single_model = Llama3(model_config)')
    qsingle = require(q, 'single_model = Llama3(model_config)')
    embedding_init = require(single, 'Llama3.__init__(config)')
    transformer_init = require(embedding_init, 'Transformer.__init__(')
    layerlist_init = qsingle.children[-1]
    transformer_init.notes.extend(layerlist_init.notes)
    transformer_init.children += [
        n('[[transformer|self.layers = LayerList(layers)|self.layers = LayerList(layers) → keep all 32 TransformerBlock objects]]'),
        n('[[transformer|self.norm = norm|self.norm = norm → final separate RMSNorm object]]'),
        n('[[transformer|self.lm_head = output|self.lm_head = output → untied Linear with weight[32000,4096]]]'),
    ]
    single.children = qsingle.children[:-1] + embedding_init.children[:-1] + [
        n('[[llama|output = Linear|output = Linear(4096,32000,...) → vocabulary head declaration]]'),
        transformer_init,
    ]
    single.order = []
    comment(single, 'Object diagram · all 32 blocks and their attributes', object_parts[2])
    factory = require(single, 'create_norm = partial(')
    norm_creation = require(rms, 'each create_norm() calls RMSNorm.__init__')
    factory.children = [norm_creation]
    comment(factory, 'Separate gamma at each RMSNorm site', rendered['stage-02'])
    block_ctor = require(single, 'TransformerBlock.__init__(attention, mlp')
    comment(block_ctor, 'Watch self · which object owns each call', object_parts[3])
    config = require(startup, 'model_config = self._create_model_config')
    config.children.extend(require(q, '_create_model_config(state_dict)').children)
    adapter_loop = require(startup, 'for each checkpoint parameter, including E')
    adapter_loop.children.extend(require(q, 'adapter: convert_safetensor_state_dict').children)
    registry = require(startup, '_load_weights(single_model, self.state_dict)')
    registry.children.extend(require(q, '_load_weights(single_model, self.state_dict)').children)
    comment(registry, 'Declarations, mapped buffers, dictionaries and registry names', object_parts[4])
    context(require(startup, 'evaluate weights=load_weights'), 'setup', 'Memory ownership · mapped shard → Buffer → registry → GPU view')

    # Complete forward tracing: embedding first, then every block, then the tail.
    trace = mark(require(startup, 'B1 · TRACE: spec.trace()'), 'graph-prepare')
    graph = require(trace, 'Graph(name, forward, input_types=...)')
    comment(graph, 'Inside Graph · module, block, TensorValues, shapes and device chains', object_parts[5])
    transformer = require(trace, 'Transformer.__call__(tokens, ...)')
    process = require(transformer, '_process_hidden_states(h=%X, ...)')
    qloop = require(q, 'for idx, layer in enumerate(self.layers)')
    process.children = [qloop]
    block = require(qloop, 'TransformerBlock.__call__(layer_idx, x=h')
    comment(block, 'Ownership tree versus tensor dependency graph', object_parts[6])
    norm_trace = require(rms, 'At every norm call above: RMSNorm.__call__')
    norm_input = require(block, 'evaluate self.input_layernorm(x)')
    norm_input.children.extend(norm_trace.children)
    attention_trace = require(block, 'AttentionWithRope.__call__(...)')
    continuation = require(attention_trace, 'continue AttentionWithRope:')
    rope_call = require(rope, 'rope_split_store_ragged(kv_params')
    flash_call = require(attn, 'flash_attention_ragged(kv_params')
    continuation.children = [
        require(rope, 'cast freqs_cis to qkv.dtype'), rope_call, flash_call,
        n('[[attention|attn_out = ops.reshape(|reshape attention output [T,32,128] → [T,4096])]]',
          notes=('Merge adjacent head/channel dimensions; no sum across heads.',)),
        n('[[attention|return self.o_proj(attn_out)|return self.o_proj(attn_out) → Linear → linear → ops.matmul(attn_out, WO.T)]]',
          notes=('WO[4096,4096]; result[T,4096] returns to this TransformerBlock.',))]
    continuation.order = []
    # The brief original forward continuation becomes the fully spelled-out FFN.
    brief = require(block, 'TransformerBlock resumes:')
    branches_raw = (HERE / 'full_call_stack_branches.md').read_text()
    branch_text = dict(re.findall(r'<!-- branch:([\w-]+) -->\n(.*?)(?=<!-- branch:|\Z)', branches_raw, re.S))

    def branch(key):
        return parse_tree(linked(branch_text[key])).children[0]

    block_tail = branch('block-trace-tail')
    block_tail.notes = brief.notes + block_tail.notes
    replace(block, brief, block_tail)
    transformer.children.append(branch('logits-trace'))
    context(require(trace, 'Embedding.__call__'), 'stage-01', 'Watch E and X · table size, selected rows and symbolic gather')
    context(require(qloop, 'StackedLinear.__call__'), 'stage-03', 'Watch X, Wstack and the joined output')

    # Place each retained compiler worked example under the pass that owns it.
    compile_call = mark(require(startup, 'C · COMPILE: session.compile_reusing_mefs'), 'compiler')
    context(compile_call, 'compiler', 'Compiler diagram · shapes, accesses, typed calls, buffers and MEF')
    qcompile = require(q, 'D · COMPILE / INIT')
    for destination, fragment in [
        ('buildMoPipeline', 'D1 ·'),
        ('MOToMAP: lowerOp', 'D2 ·'),
        ('buildMoggPipeline', 'D3 ·'),
        ('buildMgpPipeline', 'D4 ·'),
        ('JitCompileKernels::compileMojoToBinary', 'D5 ·'),
    ]:
        target, extra = require(compile_call, destination), require(qcompile, fragment)
        # These are worked operations *inside this pass*, not another pass run.
        label = {'D1 ·': 'QKV matmul in this pass · RMO → MO',
                 'D2 ·': 'QKV operand/accessor and fusion contracts in MO → MAP',
                 'D3 ·': 'QKV typed calls in MOGG',
                 'D4 ·': 'QKV destination storage, chains and lifetimes in MGP',
                 'D5 ·': 'Matmul host/device code and MEF resources'}[fragment]
        target.children.append(Node(linked(label), extra.children, extra.notes, origin='q_projection'))
    pattern = require(rms, 'if opts.usePatterns: PatternFusion')
    require(compile_call, 'buildMoPipeline').children.append(pattern)
    attention_lowering = require(attn, 'C · COMPILE / INIT').children
    for destination, index in [('MOToMAP: lowerOp', 0), ('MOToMAP: lowerOp', 1),
                               ('buildMoggPipeline', 2), ('buildMgpPipeline', 3),
                               ('JitCompileKernels::compileMojoToBinary', 4)]:
        require(compile_call, destination).children.append(attention_lowering[index])
    init = mark(require(startup, 'D · INITIALIZE:'), 'model-init')
    init.children.append(n('QKV named resources at this same INIT',
        *require(qcompile, 'D6 · session.init_all').children))
    init.children.append(n('RMSNorm gamma resources at this same INIT',
        *require(rms, 'session.init_all(compiled, weights_registry=').children))
    kv_manager = n('[[pipeline|self._kv_manager = load_kv_manager(|self._kv_manager = load_kv_manager(params=kv_params,...,available_cache_memory=...)]]',
        notes=('The pipeline retains the cache manager. Request scheduling obtains page assignments and runtime KV views from it.',
               'The RoPE adapter later wraps supplied buffers; it does not create another full KV pool.'))
    sampler_setup = n('[[pipeline|samplers = load_sampler_graphs(|samplers = load_sampler_graphs(session,pipeline_config,sampler_device_ref,vocab_size)]]',
        n('[[pipeline|sampler = TopKSampler(|TopKSampler → GraphSpec(module=sampler,input_types,custom_extensions)]]',
          notes=('Ordinary sampler role; an additional bitmask role is built only when configured.',)),
        n('[[pipeline|return compile_and_init_graphs(session, specs)|compile_and_init_graphs(session,specs) → initialized sampling graphs]]',
          notes=('These graphs use the same trace/compile/INIT boundaries already expanded for the decoder. They have their own graph inputs and sampling kernel.',)),
        n('[[pipeline|self._sampler_without_bitmask: Model|self._sampler_without_bitmask retains the sampler engine Model]]'),
        n('[[pipeline|self.compiled_modules = {|self.compiled_modules combines decoder and sampler compiled callables]]'),
        notes=('For this A100 example, sample_on_host=False selects self._devices[0] as self._sampler_device.',))
    startup.children.extend([kv_manager, sampler_setup])
    comment(kv_manager, 'Pipeline objects · decoder, cache manager and sampler models', decorate('''<pre>
TextGenerationPipeline
├─ self._pipeline_model: Llama3Model wrapper
│  ├─ state_dict / model configuration
│  └─ self.model: initialized decoder engine Model
├─ self._kv_manager: cache pool / allocation bookkeeping / per-request metadata
│  └─ runtime_inputs(replica_batches) → buffer views, lengths, lookup table
├─ self._sampler_device: selected device (GPU(0) in this example)
├─ self._sampler_without_bitmask: initialized sampler engine Model
└─ self.compiled_modules: decoder + sampler compiled callables

The Python Llama3 layer hierarchy built above belongs to graph construction.
The decoder and sampler engine Models execute their respective compiled graphs.
The cache manager supplies mutable state shared with each decoder invocation.
</pre>'''))

    # Native tokenizer request → worker → one compiled decoder invocation.
    request = mark(require(tok, 'B · REQUEST'), 'stage-00')
    request.ident = 'stage-00'
    request.children += [require(tok, 'C · BEFORE SUBMISSION'), require(tok, 'D · LATER, MODEL WORKER')]
    root.children.append(request)
    context(request, 'stage-00', 'Watch request IDs, offsets, staging ownership and copies')
    runtime = mark(require(emb, 'LlamaModelBase.execute(model_inputs)'), 'runtime')
    forward = require(request, '_launch_forward_pass')
    forward.children = [runtime]
    forward.order = []
    context(require(runtime, 'mgp_generic_execute'), 'runtime', 'AsyncRT · readiness counters, host launch, GPU completion and host visibility')
    host_stub = require(runtime, 'compiled host stub')
    detach(runtime, host_stub)
    executor = require(runtime, 'EXECUTE invokable → MEFExecutor::execute')
    executor.children.append(host_stub)
    host_stub.label = linked('Compiled decoder program · tensor/dependency order across its ready routines')
    host_stub.notes.append(linked('MEFExecutor schedules many primitives. Each ready generated routine reaches its adapter through mgp_generic_execute; one invocation of that helper does not run this entire tree.'))
    host_stub.notes.append(linked('Python __call__ methods above built this program. Per-token execution now follows compiled routines and buffers.'))
    gather = mark(require(host_stub, 'Gather.execute(...)'), 'stage-01')
    context(gather, 'stage-01', 'Embedding · concrete row example and output size')
    require(gather, 'ctx.enqueue_function(kernel').notes.append(linked(
        '[[llama_elementwise_gpu|struct _GridStrideKernel[|On the grid-stride route, kernel is _GridStrideKernel carrying gather_elementwise_fn_wrapper.]] '
        'Other eligible traversal schedules have their own entry and geometry.'))
    decoder = n('Compiled decoder layers 0…31 · expand layer 7 with its own weights and KV slice', ident='decoder-layers',
        notes=('Each layer consumes the preceding layer\'s [T,4096] output. The same operation pattern uses different parameters and layer_idx.',))
    host_stub.children.append(decoder)
    decoder_layer = n('Layer 7 · pre-attention norm → attention → residual → FFN norm → FFN → residual', ident='decoder-layer-7')
    decoder.children = [decoder_layer]

    # Full RMSNorm host adapter and numerical body from the existing section 00.
    rms_entry = mark(require(rms, 'Standalone norm ancestry: ReduceRMSNorm.execute'), 'stage-02')
    rms_body = require(rms, 'F · NUMERICAL BODY:')
    rms_body.label = linked('[[reg_rowwise_normalization|def rms_norm[|rms_norm · numerical body, host scheduling and GPU row work]]')
    rms_entry.children.append(rms_body)
    context(rms_entry, 'stage-02', 'Watch the first gamma and normalized input to attention')
    decoder_layer.children.append(rms_entry)

    q_entry = mark(require(q, 'MatmulGPU.execute(c, a, b, ctx)'), 'stage-03')
    q_math = require(q, 'F · MATMUL BODY:')
    q_math.label = linked('[[llama_matmul|def _matmul_impl[|linalg.matmul → _matmul_impl(c,a,b,callbacks,ctx)]]')
    q_entry.children.append(q_math)
    decoder_layer.children.append(q_entry)
    context(q_entry, 'stage-03', 'Watch QKV dimensions and stored versus logical Wstack')
    q_entry.children.extend([
        n('Q region: C[:,0:4096] · this joined output supplies the RoPE callback', notes=('C[301,d] = Σ X[301,k] × WQ[d,k], k=0…4095.',)),
        n('K region: C[:,4096:8192] · produced by the same matmul', ident='stage-04',
          notes=('C[301,4096+d] = Σ X[301,k] × WK[d,k]. There is no second K-only launch.',)),
        n('V region: C[:,8192:12288] · produced by the same matmul', ident='stage-05',
          notes=('C[301,8192+d] = Σ X[301,k] × WV[d,k]. The next callback stores V without rotation.',))])

    # The existing QKV Sec 06-C / Sec 07–08 path supplies the minute GPU detail.
    catalog_path = OUT / 'kernels/qkv_source_catalog.js'
    qcatalog = json.loads(catalog_path.read_text().split('=', 1)[1].strip().removesuffix(';'))
    qfiles = {f['id']: f for f in qcatalog['files']}
    gpu_nodes = {}
    for record in qcatalog['algorithmNodes']:
        if record['id'] == 'algorithm-gpu' or record.get('parent') in gpu_nodes:
            if 'file' in record:
                file = qfiles[record['file']]
                matching = next((a for a, value in sources.items() if value['path'] == file['path']), None)
                url = (f'sources.html?file={matching}&amp;line={record["line"]}' if matching else
                       f'kernels/q_projection_algo_py_mojo.html#q-source-5-file-{record["file"]}-L{record["line"]}')
                label = (f'<a href="{url}" target="_blank" rel="noopener" title="{html.escape(file["path"])}:{record["line"]}">'
                         + html.escape(record['label']) + ' ↗</a>')
            else:
                label = html.escape(record['label'])
            node = Node(linked(label), notes=[linked(html.escape(line)) for line in record.get('lines', [])],
                        ident='qgpu-' + record['id'], origin='qkv-source-path')
            for key in record.get('notes', [record.get('note')]):
                if not key:
                    continue
                note = qcatalog['notes'][key]
                table = '<table><tbody>' + ''.join('<tr><th>' + html.escape(k) + '</th><td>' + html.escape(v) + '</td></tr>'
                                                for k, v in note['watches']) + '</tbody></table>'
                body = table + '<pre class="diagram">' + html.escape(note['diagram']) + '</pre><p>' + html.escape(note['explanation']) + '</p>'
                comment(node, note['title'], decorate(body))
            gpu_nodes[record['id']] = node
            if record.get('parent') in gpu_nodes:
                gpu_nodes[record['parent']].children.append(node)
    old_gpu = require(q_math, 'GPU: multistage_gemm_kernel →')
    gpu_entry = gpu_nodes['device-kernel']
    gpu_entry.notes.append(linked('Illustrative A100 route: BM=BN128, BK32, WM=WN64, four stages, split-K=1. This is source-based geometry, not a measured launch.'))
    comment(gpu_entry, 'Block/warp summary and output contract from the QKV call tree', fragment_pre(old_gpu))
    replace(q_math, old_gpu, gpu_entry)

    # RoPE and the cache write stay together in one runtime subtree.
    rope_entry = mark(require(rope, 'runtime reaches Struct_rope_split_store_ragged_paged.execute'), 'stage-06')
    rope_body = require(rope, 'F · BODY / LAUNCH:')
    rope_body.label = linked('[[llama_elementwise_gpu|struct _GridStrideKernel[|elementwise host dispatch → enqueued _GridStrideKernel → rope_split_store_fn on the GPU]]')
    require(rope_entry, 'elementwise[simd_width=').children.append(rope_body)
    callback = require(rope_body, 'GPU callback: rope_split_store_fn')
    detach(rope_body, callback)
    require(rope_body, 'ctx.enqueue_function(k,').children.append(n(
        '[[llama_elementwise_gpu|struct _GridStrideKernel[|GPU entry: _GridStrideKernel.__call__ → self.func[W,alignment](Coord(row,col))]]',
        callback, notes=('The kernel derives coordinates from the thread/group index; func is the captured rope_split_store_fn.',)))
    decoder_layer.children.append(rope_entry)
    cache_store = mark(require(rope_body, 'PagedKVCache.store maps token position'), 'stage-07')
    for needle, key in [('col < 4096: Q region', 'rope-q'),
                        ('4096 ≤ col < 8192: K region', 'rope-k'),
                        ('8192 ≤ col < 12288: V region', 'rope-v'),
                        ('PagedKVCache.store maps token position', 'cache-store')]:
        call = require(rope_body, needle)
        if key == 'cache-store':
            call.children = branch(key).children + call.children
            call.order = []
        else:
            call.children.extend(branch(key).children)
    context(rope_entry, 'stage-06', 'RoPE pairs, position and head-coordinate examples')
    context(cache_store, 'stage-07', 'Cache address · K/V selector, layer, logical page and physical page')

    attention_entry = require(attn, 'D · EXECUTE:').children[0]
    attention_entry.ident = 'attention-execute'
    decoder_layer.children.append(attention_entry)
    score = mark(require(attention_entry, '08 · SCORE TILE'), 'stage-08')
    softmax = mark(require(attention_entry, '09 · ONLINE SOFTMAX'), 'stage-09')
    pv = mark(require(attention_entry, '10 · WEIGHTED VALUES'), 'stage-10')
    context(score, 'stage-08', 'Attention geometry · QK tile and causal coordinates')
    context(softmax, 'stage-09', 'Worked online softmax · query 301 and all visible key tiles')
    context(pv, 'stage-10', 'Weighted V · correction, final division and output store')

    # Remaining operations are actual host/device continuations, without their
    # own duplicated setup/trace/compile lifecycles.
    rest = branch('decoder-execute-tail')
    decoder_layer.children.extend(rest.children)
    host_stub.children.append(branch('tail-execute'))
    sample_parent = require(request, 'apply_logits_processors')
    sample_parent.children = [branch('sampler-execute')]
    sample_parent.order = []
    host_copy = require(request, 'Copy generated IDs from sampler storage')
    host_copy.ident = 'host-result'
    host_copy.children = branch('host-copy').children
    host_copy.order = []
    context(host_copy, 'host-result', 'Device output → tracked host staging → readable IDs')
    request.children.append(require(tok, 'E · WORKER → API HANDOFF'))
    request.children.append(require(tok, 'F · NEXT MODEL STEP'))

    # Keep each stage's comments on the call in the tree, never in stage cards.
    for stage, needle, title in [
        (11, 'Output projection · MatmulGPU', 'Output projection · same GEMM family, different N'),
        (12, 'Attention residual ·', 'Residual lifetimes and possible epilogue/norm fusion'),
        (13, 'Post-attention norm ·', 'Different norm object and gamma; preserve h'),
        (14, 'Joined gate/up ·', 'FFN math · joined weights, chunks, warp regions and two outputs'),
        (15, 'Up output ·', 'Gate and up tile boundaries; compare grid dimensions'),
        (16, 'SiLU(gate) × up ·', 'Per-element formula and casts'),
        (17, 'Down projection ·', 'Down projection · 11008-feature reduction'),
        (18, 'FFN residual ·', 'Next layer input and live residual'),
        (19, 'Last active row ·', 'Packed offsets and the last row of each request'),
        (20, 'Final norm ·', 'One-row final RMSNorm'),
        (21, 'Vocabulary head ·', 'Untied 250 MiB head and FP32 logits'),
        (22, 'Sampling ·', 'Sampling graph, scratch, launch and output IDs'),
    ]:
        call = mark(require(root, needle), f'stage-{stage:02}')
        context(call, f'stage-{stage:02}', title)

    # Existing RoPE Q&A cells are attached at precisely the calls they discuss.
    rope_html = Elements(rebased['heads_rope']).ids
    rope_comments = [
        ('heads-rope-math-answer', rope_call),
        ('heads-device-chain-answer', require(rope_call, 'ops.inplace_custom')),
        ('heads-cache-view-answer', require(rope_entry, 'generic_get_paged_cache')),
        ('heads-kv-selector-answer', require(rope_entry, 'get_key_cache(layer_idx)')),
        ('heads-elementwise-answer', require(rope_entry, 'elementwise[simd_width=')),
        ('heads-enqueue-answer', require(rope_body, 'ctx.enqueue_function(k,')),
        ('heads-grid-block-answer', rope_body),
        ('heads-callback-depth', require(rope_body, 'GPU callback: rope_split_store_fn')),
        ('heads-request-indices-answer', require(rope_body, 'bi = get_batch_from_row_offsets')),
    ]
    for key, call in rope_comments:
        fragment = rope_html['orig-heads_rope-' + key]
        title = plaintext(re.search(r'<summary>(.*?)</summary>', fragment, re.S)[1])
        body = re.sub(r'^<details[^>]*>\s*<summary>.*?</summary>', '', fragment, count=1, flags=re.S)
        body = re.sub(r'</details>\s*$', '', body)
        comment(call, title, body, 'orig-heads_rope-' + key)

    # The tokenizer's original buffer/ownership examples accompany token staging.
    tok_elements = Elements(rebased['tokenizer']).ids
    token_comments = []
    for ident, fragment in tok_elements.items():
        if re.match(r'<details\b', fragment) and 'tokenizer-full-call-stack' not in ident:
            token_comments.append((ident, fragment))
    # Keep only outer supplemental cells; nested details remain inside their owner.
    for ident, fragment in token_comments:
        if any(ident != other and fragment in larger for other, larger in token_comments):
            continue
        summary = re.search(r'<summary>(.*?)</summary>', fragment, re.S)
        if summary:
            body = fragment[summary.end():]
            body = re.sub(r'</details>\s*$', '', body)
            comment(require(request, '_stage_ragged_token_inputs'), plaintext(summary[1]), body, ident)

    # Tokenizer's original deep dives are h3/h4 sections, not details. Retain
    # those full buffer diagrams as comments on their exact preparation calls.
    token_html = rebased['tokenizer']
    headings = list(re.finditer(r'<h([34])([^>]*)>(.*?)</h[34]>', token_html, re.S))
    targets = {
        'Worked example': '_stage_ragged_token_inputs',
        '1 · What is a view?': 'staging.get(tokens',
        '2 · Pack two requests:': 'np.cumsum(',
        '3 · What exactly gets passed': 'batch_inplace_copy(destination_views',
        '4 · Where does KV come from': '_pipeline_model.prepare_initial_token_inputs',
        '5 · What does _make_inputs retain?': '_pipeline_model.prepare_initial_token_inputs',
        '6 · Next step:': 'F · NEXT MODEL STEP',
        'Where are the Mojo kernels?': '_launch_forward_pass',
    }
    for index, heading in enumerate(headings):
        title = plaintext(heading[3])
        target = next((needle for prefix, needle in targets.items() if title.startswith(prefix)), None)
        if target:
            end = headings[index + 1].start() if index + 1 < len(headings) else len(token_html)
            fragment = re.sub(r'</article>\s*$', '', token_html[heading.end():end])
            match = re.search(r'id="([^"]+)"', heading[2])
            comment(require(request, target), title, fragment, match[1] if match else '')

    reuse = require(emb, 'F · REUSE / LIFETIME')
    reuse.ident = 'reuse'
    reuse.children.extend(require(rms, 'G · OUTPUT / REUSE').children)
    reuse.children.extend(require(q, 'H · REUSE / LIFETIME').children)
    root.children.append(reuse)
    comment(root, 'How to read the tree · lifecycle, asynchronous edges and highlight colours', rendered['intro'])
    comment(root, 'Source PDFs · GEX transformations and AsyncRT diagrams', rendered['references'], 'references')
    from full_call_stack_lifecycle import expand_lifecycle
    expand_lifecycle(root, sources, md)
    from full_call_stack_navigation import enhance_reading
    enhance_reading(root, sources, md)
    return root


def render_tree(root):
    """Render connected connector rails around variable-height inline comments."""
    from full_call_stack import plaintext
    counter, inventory = 0, []

    def rails(ancestors, joint=None):
        depth = len(ancestors) + (joint is not None)
        if not depth:
            return ''
        width = depth * 3
        paths = ''.join(f'<path style="--level:{i + 1}" d="M{i * 3 + .5} 0V1"/>'
                        for i, active in enumerate(ancestors) if active)
        svg = f'<svg viewBox="0 0 {width} 1" preserveAspectRatio="none">{paths}</svg>'
        elbow = '' if joint is None else (
            f'<i class="joint {"last" if joint else "more"}" style="--level:{depth}"></i>')
        return f'<span class="rails" aria-hidden="true" style="--indent:{width}ch">{svg}{elbow}</span>'

    def row(text, ancestors, kind, ident='', parent='', joint=None):
        return (f'<div class="stack-row {kind}"' + (f' id="{ident}"' if ident else '')
                + f' data-parent="{parent}" data-depth="{len(ancestors) + (joint is not None)}">'
                + rails(ancestors, joint) + '<div class="stack-text">' + text + '</div></div>')

    def visit(node, ancestors=(), last=True, parent='', is_root=False):
        nonlocal counter
        counter += 1
        ident = node.ident or f'call-{counter:04}'
        inventory.append({'id': ident, 'parent': parent, 'origin': node.origin,
                          'label': plaintext(node.label), 'comments': len(node.comments)})
        out = [row(node.label, ancestors, 'call' + (' root-call' if is_root else ''), ident, parent,
                   None if is_root else last)]
        continuation = ancestors + (() if is_root else (not last,))
        for index, (title, body, comment_id) in enumerate(node.comments):
            comment_id = comment_id or f'{ident}-comment-{index + 1}'
            panel = (f'<details class="stack-comment" id="{comment_id}" data-call="{ident}">'
                     f'<summary>Comment · {html.escape(title)}</summary>'
                     f'<div class="comment-body">{body}</div></details>')
            out.append(row(panel, continuation, 'comment-row', parent=ident))

        # Preserve the original note/call order wherever branches were grafted.
        entries, seen_children, seen_notes = [], set(), set()
        for item in node.order:
            if isinstance(item, Node):
                if any(item is child for child in node.children):
                    entries.append(item)
                    seen_children.add(id(item))
            elif item in node.notes:
                entries.append(item)
                seen_notes.add(item)
        entries += [note for note in node.notes if note not in seen_notes]
        entries += [child for child in node.children if id(child) not in seen_children]
        children_left = sum(isinstance(item, Node) for item in entries)
        for item in entries:
            if isinstance(item, Node):
                children_left -= 1
                out.append(visit(item, continuation, children_left == 0, ident))
            else:
                out.append(row(item, continuation, 'annotation', parent=ident))
        return ''.join(out)

    body = '<div class="stack-scroll" tabindex="0" aria-label="Connected call stack; scroll horizontally when needed"><div class="giant-tree">' + visit(root, is_root=True) + '</div></div>'
    return body, inventory
