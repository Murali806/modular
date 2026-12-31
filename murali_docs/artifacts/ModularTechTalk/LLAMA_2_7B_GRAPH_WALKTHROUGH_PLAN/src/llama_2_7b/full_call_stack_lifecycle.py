"""Expand later Llama operations at each boundary of the shared call tree."""
import re


def expand_lifecycle(root, sources, md):
    from catalog import HERE
    from full_call_stack import render_notes
    from full_call_stack_tree import parse_tree, require

    raw = (HERE / 'full_call_stack_lifecycle.md').read_text()
    sections = {
        (kind, key): body
        for kind, key, body in re.findall(
            r'<!-- (branch|comment):([\w-]+) -->\n(.*?)(?=<!-- (?:branch|comment):|\Z)',
            raw, re.S)
    }

    def branch(key):
        rendered = render_notes('<pre>' + sections['branch', key] + '</pre>', sources, md)
        body = re.search(r'<pre[^>]*>(.*?)</pre>', rendered, re.S)[1]
        node = parse_tree(body, 'complete-lifecycle').children[0]
        node.ident = 'lifecycle-' + key
        return node

    def append(parent, key):
        node = branch(key)
        parent.children.append(node)
        return node

    def expand(node, key):
        """Keep an existing stage/anchor while replacing its abbreviated body."""
        extra = branch(key)
        node.label = extra.label
        node.children = extra.children
        node.notes = extra.notes
        node.order = extra.order
        if not node.ident:
            node.ident = extra.ident
        return node

    def note(node, key, title):
        node.comments.append((title, render_notes(sections['comment', key], sources, md),
                              'lifecycle-comment-' + key))

    def find_id(ident):
        return next(n for n in root.walk() if n.ident == ident)

    setup, trace, compiler, init = [find_id(key) for key in
                                     ('setup', 'graph-prepare', 'compiler', 'model-init')]
    loader = require(setup, 'for each checkpoint parameter, including E')
    loader.label = loader.label.replace('for each checkpoint parameter, including E',
                                        'for each checkpoint parameter · embedding, norms, attention, FFN and head')
    all_weights = append(loader, 'mapped-weights')
    note(all_weights, 'weight-coverage', 'Every learned weight · names, shapes, owners and mapped Buffers')

    single = require(setup, 'single_model = Llama3(model_config)')
    expand(require(single, 'rope = create_rope_embedding'), 'rope-construction')
    expand(require(single, 'self.o_proj = linear_cls'), 'startup-o-proj')
    append(require(single, 'select mlp_cls from config.stacked_mlp'), 'mlp-config')
    mlp_args = require(single, 'evaluate mlp=mlp_cls')
    mlp_args.label = 'Evaluate this block\'s MLP and its two independent norm objects'
    mlp_args.children = [branch('mlp-construction'), branch('block-norm-construction')]
    mlp_args.order = []
    block_ctor = expand(require(single, 'TransformerBlock.__init__(attention, mlp'), 'block-attributes')
    note(block_ctor, 'norm-sites', 'Where the two block norms and the final norm belong')
    expand(require(single, 'output = Linear(4096,32000'), 'head-construction')
    transformer_init = require(single, 'Transformer.__init__(')
    final_norm = branch('final-norm-construction')
    single.children.insert(single.children.index(transformer_init), final_norm)
    single.order = []
    append(require(setup, '_load_weights(single_model, self.state_dict)'), 'registry-complete')
    append(require(setup, 'GraphSpec(single_model, input_types'), 'graph-spec-complete')

    process = require(trace, '_process_hidden_states(h=%X, ...)')
    process.children.insert(0, branch('trace-frequencies'))
    process.order = []
    expand(require(trace, 'return self.o_proj(attn_out)'), 'trace-output-projection')
    expand(require(trace, 'self.post_attention_layernorm(h) →'), 'trace-post-norm')
    ffn = expand(require(trace, 'self.mlp(A) →'), 'trace-ffn')
    note(ffn, 'ffn-expression', 'FFN graph · joined outputs, matching gate/up coordinates and down projection')
    expand(require(trace, '_postprocess_logits / logits_postprocess'), 'trace-tail')

    for parent_needle, key in [
        ('buildMoPipeline', 'compile-mo'),
        ('MOToMAP: lowerOp', 'compile-map'),
        ('buildMapPipeline', 'compile-map-fusion'),
        ('MAPToMOGG →', 'compile-mogg'),
        ('buildMoggPipeline', 'compile-mogg-legalize'),
        ('MOGGToMGP', 'compile-mgp'),
        ('buildMgpPipeline', 'compile-mgp-plan'),
        ('EmitMojo →', 'compile-emission'),
        ('JitCompileKernels::compileMojoToBinary', 'compile-code'),
        ('convertMGPToMEF → translateMLIRToMEF', 'compile-mef'),
    ]:
        append(require(compiler, parent_needle), key)
    note(compiler, 'compiler-matrix', 'RoPE, FFN, both block norms and LM head through every compiler representation')
    init_all = append(init, 'init-all-weights')
    note(init_all, 'ffn-buffer-lifetime', 'FFN parameter resources, activation lifetimes and per-block shared scratch')
    expand(require(setup, 'compile_and_init_graphs(session,specs) → initialized sampling graphs'),
           'sampler-lifecycle')

    for ident, key in [
        ('stage-13', 'execute-post-norm'),
        ('stage-14', 'execute-ffn-gemm'),
        ('stage-16', 'execute-ffn-elementwise'),
        ('stage-17', 'execute-ffn-down'),
        ('stage-18', 'execute-ffn-residual'),
        ('stage-19', 'execute-last-row'),
        ('stage-20', 'execute-final-norm'),
        ('stage-21', 'execute-head'),
    ]:
        expand(find_id(ident), key)
    append(find_id('stage-13'), 'execute-fused-norm')
    head = find_id('stage-21')
    cast = branch('execute-logits-cast')
    tail_parent = next(n for n in root.walk() if any(child is head for child in n.children))
    head_index = next(i for i, child in enumerate(tail_parent.children) if child is head)
    tail_parent.children.insert(head_index + 1, cast)
    for i, item in enumerate(tail_parent.order):
        if item is head:
            tail_parent.order.insert(i + 1, cast)
            break
    note(find_id('runtime'), 'execution-lifetimes', 'Host enqueues, device stores, next consumers and final host readback')
