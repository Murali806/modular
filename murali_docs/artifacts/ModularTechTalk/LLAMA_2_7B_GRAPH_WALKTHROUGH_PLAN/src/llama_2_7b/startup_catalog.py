"""Derive production package and registered implementation inventories from source.

Only top-level decorators count. Documentation examples, shape functions and
runtime primitives must not silently become numerical kernel entries.
"""
import ast
from collections import Counter
import html
import json
from pathlib import Path
import re


ROLES = {
    'std': 'Mojo core types, memory, SIMD, math and compiler-runtime support.',
    'algorithm': 'Parallel elementwise, reduction, sorting and scan algorithms.',
    'kv_cache': 'Paged-cache layouts, views, layer/head indexing and cache metadata.',
    'layout': 'Tensor layouts, tiled views, indexing and memory-space abstractions.',
    'linalg': 'Matrix/vector multiplication, tiling and fusion infrastructure.',
    'nn': 'Attention, RoPE, normalization, activations, convolution and KV computation.',
    'profiling_range': 'Named profiling ranges around host and accelerator work.',
    'shmem': 'Shared-memory and NVSHMEM communication support.',
    'quantization': 'Packing, dequantization, scales and quantized tensor utilities.',
    'extensibility': 'Registration decorators and the graph-to-kernel ABI.',
    'builtin_primitives': 'Compiler runtime primitives: allocation, copies, views and readiness.',
    'builtin_kernels': 'Graph operation wrappers registered against numerical implementations.',
    'weights_registry': 'Named weight registration and initialization plumbing.',
    'internal_utils': 'Internal helper types and reusable implementation utilities.',
    'comm': 'Collectives, peer communication and distributed synchronization.',
    'state_space': 'Recurrent/state-space convolution, scan and normalization implementations.',
    'pipeline': 'Compile-time GPU software-pipeline scheduling, overlap and safety verification.',
    'structured_kernels': 'Structured and tiled kernel programming interfaces.',
    '_cublas': 'Mojo bindings for NVIDIA cuBLAS matrix algebra.',
    '_cufft': 'Mojo bindings for NVIDIA cuFFT transforms.',
    '_cudnn': 'Mojo bindings for NVIDIA cuDNN neural-network routines.',
    '_rocblas': 'Mojo bindings for AMD rocBLAS matrix algebra.',
    '_miopen': 'Mojo bindings for AMD MIOpen neural-network routines.',
    'max_mojo': 'MAX Mojo GPU/host/device/runtime APIs and AsyncRT bindings.',
    '_hal': 'Hardware abstraction layer and device-driver interfaces.',
    'machine': 'Machine/device descriptions and low-level platform support.',
}

DECORATOR = re.compile(r'^@(?:extensibility\.)?(register(?:_internal|_shape_function)?)\(', re.M)


def literal(text, name):
    match = re.search(r'^' + re.escape(name) + r' = (\{.*?\}|\[.*?\])', text, re.M | re.S)
    if not match:
        raise ValueError(f'Missing Starlark inventory: {name}')
    return ast.literal_eval(match[1])


def packages(repo):
    """The default open-source direct labels; transitive deps stay separate."""
    text = (repo/'bazel/mojo_aliases.bzl').read_text()
    base, maximum = literal(text, '_PACKAGES'), literal(text, '_MAX_PACKAGES')
    excluded = literal(text, '_TESTONLY_MAX_PACKAGES')
    rows = [(name, '@mojo//:'+name, root) for name, root in base.items()
            if name not in ('python', 'test_utils')]
    rows += [(name, '//max:'+name, 'max/'+root) for name, root in maximum.items()
             if name not in excluded]
    rows += [(label.rsplit('/', 1)[-1], label, label.removeprefix('//'))
             for label in literal(text, 'INTERNAL_PACKAGES')]
    assert {name for name, _, _ in rows} == set(ROLES), 'Review changed package roles'
    assert re.search(r'mojo_aliases\(\s*name = "mojo",?\s*\)', (repo/'MODULE.bazel').read_text())
    return rows


def registration_modules(repo):
    result = []
    for name, _, root in packages(repo):
        for path in sorted((repo/root).rglob('*.mojo')):
            if DECORATOR.search(path.read_text()):
                result.append((name, path.relative_to(repo).as_posix()))
    assert len({path for _, path in result}) == len(result)
    return result


def extra_paths(repo):
    result = {
        'package_aliases': 'bazel/mojo_aliases.bzl',
        'module_build': 'MODULE.bazel',
        'py_binary_rule': 'bazel/internal/modular_py_binary.bzl',
        'mojo_library_rule': 'bazel/internal/mojo_library.bzl',
        'mojo_env_rule': 'bazel/internal/mojo_test_environment.bzl',
        'mojo_deps_aspect': 'bazel/internal/mojo_collect_deps_aspect.bzl',
        'mojo_rule_patch': 'bazel/public-patches/rules_mojo_toolchain.patch',
        'all_arches': 'max/python/max/pipelines/architectures/all_arches.bzl',
        'architecture_catalog': 'max/python/max/pipelines/architectures/__init__.py',
        'registry': 'max/python/max/pipelines/lib/registry.py',
        'entrypoint': 'max/python/max/_entrypoints/pipelines.py',
        'serve_entry': 'max/python/max/_entrypoints/cli/serve/serve_api_and_model_worker.py',
        'model_worker': 'max/python/max/serve/pipelines/model_worker.py',
        'hf_config_loader': 'max/python/max/pipelines/lib/_hf_config.py',
        'pipeline_model_base': 'max/python/max/pipelines/lib/interfaces/pipeline_model.py',
        'kv_registry': 'max/python/max/pipelines/kv_cache/registry.py',
        'jenga_manager': 'max/python/max/pipelines/kv_cache/paged_kv_cache/jenga_cache_manager.py',
        'legacy_manager': 'max/python/max/pipelines/kv_cache/paged_kv_cache/cache_manager.py',
        'registration_api': 'max/kernels/src/graph_compiler/extensibility/decorators.mojo',
        'graph_analysis': 'max/python/max/_core/max_license/lib/Graph/Bindings.cpp',
        'mojo_registry': 'GraphCompiler/lib/MOGGDialect/Analysis/MojoRegistry.cpp',
        'engine_build': 'max/python/max/engine/BUILD.bazel',
        'driver_build': 'max/python/max/driver/BUILD.bazel',
        'core_build': 'max/python/max/BUILD.bazel',
        'core_module': 'max/python/max/_core/max_license/_core.cpp',
        'core_modules_build': 'max/python/max/_core/max_license/modules/BUILD.bazel',
    }
    for name, _, root in packages(repo):
        for suffix, filename in [('build', 'BUILD.bazel'), ('exports', '__init__.mojo')]:
            path = root+'/'+filename
            assert (repo/path).is_file(), path
            result[f'pkg_{name}_{suffix}'] = path
    for _, path in registration_modules(repo):
        result['reg_'+Path(path).stem] = path
    return result


def registrations(sources):
    """Parse complete decorator calls, including device fields and multiline calls."""
    rows = []
    for alias, source in sources.items():
        if not alias.startswith('reg_'):
            continue
        text = source['text']
        for match in DECORATOR.finditer(text):
            start, pos, depth, quote, escape = match.start()+1, match.end(), 1, None, False
            while depth:
                char = text[pos]
                if quote:
                    if escape: escape = False
                    elif char == '\\': escape = True
                    elif char == quote: quote = None
                elif char in ('"', "'"): quote = char
                elif char == '(': depth += 1
                elif char == ')': depth -= 1
                pos += 1
            call = ast.parse(text[start:pos], mode='eval').body
            assert isinstance(call, ast.Call) and len(call.args) == 1
            op = ast.literal_eval(call.args[0])
            device = {kw.arg: ast.literal_eval(kw.value) for kw in call.keywords}
            tail = text[pos:]
            declaration = re.search(r'^(?:struct|fn|def)\s+(\w+)', tail, re.M)
            assert declaration, (alias, op)
            # The first triple quote in the declaration body is its documentation.
            body_start = pos+declaration.start()
            next_declaration = re.search(r'\n(?:struct|fn|def|@)', text[body_start+1:])
            end = body_start+1+next_declaration.start() if next_declaration else len(text)
            body = text[body_start:end]
            doc = re.search(r'\n    """(.*?)"""', body, re.S)
            summary = ''
            if doc:
                paragraph = doc[1].strip().split('\n\n')[0]
                summary = re.sub(r'\s+', ' ', paragraph).strip()
                summary = re.split(r'(?<=\.)\s+(?=[A-Z])', summary)[0]
            rows.append(dict(file=alias, line=text[:match.start()].count('\n')+1,
                             kind=match[1], op=op, symbol=declaration[1],
                             device=device, description=summary, body=body))
    return rows


def source_anchor(alias, line, label):
    return (f'<a class="source-link" href="sources.html?file={alias}&amp;line={line}" '
            f'data-source="{alias}" data-line="{line}">{html.escape(label)}</a>')


def describe(row):
    overrides = {
        'MatmulTileSM100': 'Transitional SM100 CUDA tile matmul for correctness checks; float32, unpacked nontransposed B, tile-fusion route.',
        'RMSNormTileSM100': 'Transitional SM100 CUDA tile RMSNorm for correctness checks; rank-2 float32, tile-fusion route.',
    }
    if row['symbol'] in overrides:
        return overrides[row['symbol']]
    if row['description'] and not row['description'].startswith(('Registers ', 'Executes ', 'Implementation of ')):
        return row['description']
    purpose = kernel_purpose(row['op']) if row['kind']=='register' else None
    if purpose:
        return purpose
    # A source-derived fallback names the implementation's actual delegation.
    calls = re.findall(r'\b(?:nn|linalg|algorithm|quantization)\.(\w+)\[?', row['body'])
    if calls:
        operation = row['op'].removeprefix('mo.').replace('_', ' ').replace('.', ' / ')
        return f'Implements {operation}; delegates computation to {", ".join(dict.fromkeys(calls))}.'
    operation = row['symbol'].removeprefix('Struct_')
    operation = re.sub(r'(?<=[a-z0-9])(?=[A-Z])', ' ', operation).replace('_', ' ')
    return f'{operation.strip()}: implementation registered for {row["op"]}; inspect its complete definition.'


def kernel_purpose(op):
    """Editorial one-line math/resource summaries; variants retain exact op names."""
    key = op.removeprefix('mo.').removeprefix('composite.')
    scalar = {
        'add':'Add corresponding elements (with graph broadcasting).',
        'sub':'Subtract corresponding elements (with graph broadcasting).',
        'mul':'Multiply corresponding elements (with graph broadcasting).',
        'div':'Divide corresponding elements (with graph broadcasting).',
        'mod':'Compute elementwise remainder.', 'equal':'Compare elements for equality.',
        'greater':'Compare elements with >.', 'greater_equal':'Compare elements with ≥.',
        'not_equal':'Compare elements for inequality.', 'and':'Apply elementwise logical/bitwise AND.',
        'or':'Apply elementwise logical/bitwise OR.', 'xor':'Apply elementwise XOR.',
        'pow':'Raise each base to its corresponding exponent.',
        'max':'Select the larger corresponding element.', 'min':'Select the smaller corresponding element.',
        'cast':'Convert tensor elements to the requested dtype.', 'negative':'Negate tensor elements.',
        'relu':'Apply max(x, 0) elementwise.', 'gelu':'Apply the Gaussian-error linear-unit activation.',
        'gelu_tanh':'Apply the tanh approximation to GELU.', 'gelu_quick':'Apply the quick sigmoid-based GELU approximation.',
        'sigmoid':'Apply 1/(1+exp(−x)) elementwise.', 'silu':'Apply x·sigmoid(x) elementwise.',
        'ceil':'Round elements upward to integers.', 'floor':'Round elements downward to integers.',
        'tanh':'Apply hyperbolic tangent elementwise.', 'acos':'Apply inverse cosine elementwise.',
        'atanh':'Apply inverse hyperbolic tangent elementwise.', 'cos':'Apply cosine elementwise.',
        'sin':'Apply sine elementwise.', 'erf':'Apply the error function elementwise.',
        'exp':'Apply the exponential function elementwise.', 'round':'Round tensor elements.',
        'sqrt':'Compute square roots elementwise.', 'rsqrt':'Compute reciprocal square roots elementwise.',
        'select':'Select elements from two inputs using a condition tensor.', 'trunc':'Truncate fractional parts toward zero.',
        'log':'Compute natural logarithms elementwise.', 'log1p':'Compute log(1+x) elementwise.',
        'is_nan':'Test elements for NaN.', 'is_inf':'Test elements for infinity.',
        'not':'Negate elementwise logical/bitwise values.', 'abs':'Compute absolute values elementwise.',
        'shard_and_stack':'Shard and stack weight tensors into the requested device-oriented representation.',
        'index_tensor':'Construct index values used for tensor indexing.',
        'advanced_indexing_getitem':'Gather values using advanced tensor indices.',
        'advanced_indexing_setitem':'Write values using advanced tensor indices.',
        'advanced_indexing_setitem_inplace':'Write advanced-index updates into the original mutable tensor.',
        'copy':'Copy tensor elements into the supplied output buffer.',
        'non_maximum_suppression':'Select bounding boxes while suppressing overlapping lower-score boxes.',
        'roi_align':'Sample aligned features from the supplied spatial regions of interest.',
        'repeat_interleave':'Repeat each input element by its configured repetition count.',
        'fold':'Combine unfolded sliding-block values back into their output tensor.',
        'irfft':'Compute an inverse real Fourier transform.',
        'hyper_connection.gates':'Compute gating coefficients for hyper-connection mixing.',
        'mhc.post':'Apply post-attention/MLP manifold-hyper-connection residual mixing.',
        'eagle_prefill_shift_tokens':'Shift prefill token inputs for the EAGLE draft-model path.',
        'learnable_2d_interp_pos_emb':'Interpolate learned 2D positional embeddings to requested spatial coordinates.',
        'spatial_merge':'Merge neighboring spatial token/features into the configured output groups.',
        'tpool_patch_merger':'Merge/aggregate patch features for the temporal-pooling path.',
        'sleep':'Delay execution for the supplied diagnostic duration.',
        'print_kv_cache.paged':'Print paged-cache values for inspection/debugging.',
        'merge_ragged_tensors':'Merge variable-length tensor segments using row-offset metadata.',
        'compute_log_probabilities_ragged':'Compute token log probabilities for ragged request rows.',
        'mtp.eh_norm':'Normalize embedding/hidden-state inputs for the multi-token-prediction path.',
        'interleave.block.scales':'Reorder quantization block scales into the layout required by the consumer.',
        'arg_nonzero':'Return indices of nonzero tensor elements.',
        'mx.argsort':'Return indices that sort tensor elements.',
    }
    if key in scalar: return scalar[key]
    if key.startswith('ggml_') and key.endswith('_dequantize'):
        return 'Dequantize GGML '+key.removeprefix('ggml_').removesuffix('_dequantize')+' packed weights into floating values.'
    if key.startswith('vroom_'):
        return ('Multiply activations by ' if key.endswith('_matmul') else 'Repack ')+'CPU '+key.removeprefix('vroom_').rsplit('_',1)[0]+' quantized weights for the Vroom path.'
    if key.startswith('qmatmul_'):
        return 'Multiply activations by 4-bit group-quantized GPU weights; '+key.removeprefix('qmatmul_').replace('_',' / ')+'.'
    if key.startswith(('GGUF_gpu_repack','GPTQ_gpu_repack')):
        return 'Repack '+key.split('_',1)[0]+' quantized weights into the GPU kernel layout; '+key.split('repack_',1)[1].replace('_',' / ')+'.'
    families = [
        ('fused_qkv_index_matmul','Project Q/K/V and index features while routing outputs to their cache paths'),
        ('fused_qkv_matmul','Multiply token activations by Q/K/V weights and store cache-aware projected outputs'),
        ('unfused_qkv_matmul','Compute separate Q/K/V projections using quantized GGUF weights'),
        ('fused_qk_rms_norm_rope','Normalize and rotary-transform Q/K, then write the configured cache outputs'),
        ('fused_qk_rms_norm','Apply per-head Q/K RMS normalization with cache-aware output handling'),
        ('fused_qk_rope','Apply rotary position transforms to Q/K with cache-aware output handling'),
        ('chunked_qkv_rope_store','Split projected Q/K/V, apply RoPE and append K/V for chunked inputs'),
        ('rope_split_store','Split Q/K/V, rotary-transform Q/K and append K/V to paged cache'),
        ('rope.ragged','Apply rotary positional transforms to ragged Q/K rows'),
        ('mha.decode.get_num_partitions','Compute cached-attention decode partition metadata'),
        ('mha','Compute scaled multi-head attention, including configured mask/cache handling'),
        ('masked_flash_attention','Compute tiled attention with an explicit mask'),
        ('no_mask_flash_attention','Compute attention without an explicit mask'),
        ('with_mask_flash_attention','Compute masked CPU attention with the named KV-split variant'),
        ('mla.kpool.expand_topk','Expand selected compressed key-pool entries for sparse attention'),
        ('mla.kpool.compress','Compress key-pool entries for latent attention'),
        ('mla.kpool.seed_tail','Seed the key-pool tail from current cache state'),
        ('mla.kpool.ring_close','Close/update the key-pool ring as tokens advance'),
        ('mla.indexer','Score/index compressed cached keys for sparse latent attention'),
        ('mla.decompress','Decompress latent cached keys for attention computation'),
        ('mla.compute_dispatch_args','Compute dispatch metadata for latent-attention execution'),
        ('mla','Execute the named prefill/decode/planning path for multi-head latent attention'),
        ('cross_attention','Attend current queries to the supplied cross-attention cache'),
        ('latent_sparse_attention','Compute latent attention over selected cached positions'),
        ('indexer_score','Compute scores used to select cached attention positions'),
        ('compress_windows','Compress windowed cache features for attention'),
        ('reduce.rms_norm','Normalize each row by RMS with epsilon and learned scaling'),
        ('reduce.layer_norm','Normalize rows using mean, variance and learned scale/bias'),
        ('reduce.group_norm','Normalize elements within configured channel groups'),
        ('reduce.softmax','Exponentiate and normalize rows into probabilities'),
        ('reduce.logsoftmax','Compute log probabilities with stable row normalization'),
        ('reduce.arg_max','Return indices of maximum elements over reduction axes'),
        ('reduce.arg_min','Return indices of minimum elements over reduction axes'),
        ('reduce.row_mean_of_squares','Reduce squared row elements to their mean for normalization'),
        ('reduce.reduce_min_and_max','Compute both minimum and maximum reduction outputs'),
        ('reduce.logsumexp','Compute a stable log of the sum of exponentials'),
        ('reduce.mean_var','Compute mean and variance reduction outputs'),
        ('reduce.add','Sum elements over the specified axes'),
        ('reduce.mul','Multiply elements over the specified axes'),
        ('reduce.max','Select maximum values over the specified axes'),
        ('reduce.min','Select minimum values over the specified axes'),
        ('matmul_fused_partial_rms_norm','Multiply matrices while producing a partial RMS-normalization reduction'),
        ('matmul_add','Multiply matrices and add the epilogue tensor'),
        ('matmul_swiglu','Multiply projections and fuse SiLU gating/product'),
        ('matmul','Multiply activation and weight matrices using the named precision/layout variant'),
        ('grouped_matmul','Multiply independent matrix groups with the named scaling/fusion variant'),
        ('grouped.matmul','Multiply independent ragged/grouped matrix operands'),
        ('batch_matmul','Multiply corresponding matrix pairs across a batch'),
        ('batched.matmul','Multiply batched matrices with dynamic scaling'),
        ('lora_sgmv.qkv_shrink','Project ragged Q/K/V activations into low-rank LoRA features'),
        ('lora_sgmv.qkv_expand','Expand low-rank LoRA updates into ragged Q/K/V outputs'),
        ('lora_sgmv','Apply segmented low-rank adapter matrix/vector products'),
        ('kv_cache.store','Append the supplied K/V or scale rows into paged cache'),
        ('kv_cache.gather_rows','Gather selected rows from paged cache'),
        ('kv_cache.row_offsets','Build row-offset metadata for paged cache access'),
        ('kv_cache.ragged.paged','Update the named ragged cache metadata using its registered add operation'),
        ('rms_norm_kv_cache','RMS-normalize cache-aware key/value outputs'),
        ('rms_norm_value_cache','RMS-normalize value-cache output rows'),
        ('kv_matmul','Project cached K/V features using supplied weights'),
        ('k_matmul','Project cached key features using supplied weights'),
        ('sampler.fused_token_sampling','Fuse configured probability processing and next-token sampling'),
        ('sampler.topk_topp','Restrict probabilities by top-k/top-p and the supplied mask'),
        ('sampler.gumbel','Select tokens with Gumbel-perturbed probabilities'),
        ('sampler.argmax','Select maximum-score token IDs with the configured bias'),
        ('sampler.keyed_uniform','Generate keyed uniform random values for sampling'),
        ('sampler.apply','Apply configured token penalties and/or packed vocabulary mask'),
        ('sampler.update_frequency','Update per-token frequency data for sampling penalties'),
        ('min_p_sampling','Mask tokens below the configured relative probability threshold'),
        ('quantize','Convert tensors to the named reduced-precision representation and scaling scheme'),
        ('grouped.quantize','Quantize grouped tensor rows with the configured scales and row selection'),
        ('swiglu.quantize','Apply SwiGLU and quantize its output with block scales'),
        ('rope.quantize','Apply rotary transforms and quantize output with block scales'),
        ('dequant','Restore floating values from the named packed quantized representation'),
        ('rms_norm_quantize','Normalize rows and quantize the result using dynamic scales'),
        ('rms_norm_fused_quantize','Fuse RMS normalization with dynamically scaled quantization'),
        ('rms_norm_fused_residual','Fuse RMS normalization with residual addition'),
        ('rms_norm_residual','Normalize hidden rows while handling the residual branch'),
        ('rms_norm_rope','Fuse RMS normalization and rotary position transformation'),
        ('layer_norm_rope','Fuse layer normalization and rotary position transformation'),
        ('norm.apply_qk','Apply supplied RMS statistics/scales to Q/K heads'),
        ('distributed','Execute the named cross-device collective/expert-parallel operation'),
        ('bundled.allreduce','Reduce multiple bundled tensors across devices'),
        ('ep.dispatch','Dispatch expert-token payloads, or wait for the dispatch to complete'),
        ('ep.combine','Combine expert outputs, or wait for the combine to complete'),
        ('ep.init','Initialize expert-parallel communication resources'),
        ('ep.fused_silu','Apply fused expert-output SiLU gating with the named quantized format'),
        ('moe.create.indices','Build expert/token routing indices and optional scales/slots'),
        ('moe.finalize','Combine routed expert outputs into final token rows'),
        ('moe','Compute/remap the named mixture-of-experts routing decision'),
        ('scatter','Write indexed updates with the named assignment/reduction mode'),
        ('gather_sum','Gather indexed elements and sum them'),
        ('gather','Read tensor elements at supplied indices'),
        ('broadcast','Expand tensor values or infer a compatible broadcast shape'),
        ('static.broadcast','Expand tensor values with a statically known target shape'),
        ('reshape','Change tensor dimensions while preserving element order'),
        ('static.reshape','Reshape using a statically known shape'),
        ('transpose','Permute tensor dimensions and rearrange elements as required'),
        ('slice','Select the configured tensor interval/strides'),
        ('mutable.store','Write into a mutable tensor or its specified slice'),
        ('tile','Repeat tensor values along configured dimensions'),
        ('concat','Join input tensors along the configured dimension'),
        ('split','Extract the requested partition along a dimension'),
        ('squeeze_shape','Remove size-one dimensions from shape metadata'),
        ('unsqueeze_shape','Insert size-one dimensions into shape metadata'),
        ('apply_packed_bitmask','Apply packed allowed-token bits to tensor/logit values'),
        ('range','Generate an arithmetic range of tensor values'),
        ('random.normal','Generate normally distributed tensor values'),
        ('random.uniform','Generate uniformly distributed tensor values'),
        ('top_k','Select the largest k values and associated indices'),
        ('bottom_k','Select the smallest k values and associated indices'),
        ('cumsum','Compute a cumulative sum along an axis'),
        ('resize','Resample spatial tensor coordinates with the named interpolation rule'),
        ('avg_pool','Average values within spatial pooling windows'),
        ('max_pool','Select maxima within spatial pooling windows'),
        ('pad','Extend tensor boundaries using the named padding rule'),
        ('conv_transpose','Apply transposed convolution with the target-specific implementation'),
        ('conv','Convolve input features with the supplied filter'),
        ('layout_transform','Repack tensor/filter data into the layout named by the operation'),
        ('pack_','Compute shape/packing metadata for the named kernel operand'),
        ('causal_conv1d','Apply/update causal 1D convolution state for recurrent models'),
        ('selective_scan','Run/update a selective state-space recurrence'),
        ('varlen_selective','Run/update selective recurrence over variable-length sequences'),
        ('short_conv','Run short convolution with retained ring state'),
        ('gated_delta','Compute/update the named gated-delta recurrent state path'),
        ('mamba2','Compute or replay/fold the named Mamba state-space path'),
    ]
    for prefix, description in families:
        if key.startswith(prefix):
            variant = key[len(prefix):].lstrip('._').replace('_',' ').replace('.', ' / ')
            return description+'.'+(' Variant: '+variant+'.' if variant else '')
    return None


def build_pages(nav, sources, repo, out, header, footer, md):
    """Use separate module pages so every registered entry fits in small HTML."""
    rows = registrations(sources)
    counts = Counter(row['kind'] for row in rows)
    packages_rows = packages(repo)
    text = header('P1 · production Mojo packages and kernel inventory',
                  'Package origins → build dependencies → compiler registration → model specialization.', '', nav)
    text = text.replace('</head>', '<link rel="stylesheet" href="startup.css"></head>')
    text += '<nav class="in-page"><a href="build_startup.html#q7">Return to startup packages</a><a href="#packages">26 direct packages</a><a href="#registrations">Kernel / primitive inventory</a><a href="#connection">Llama connection</a></nav>'
    text += '<div class="route-note"><b>Llama 2 7B specifically:</b> <a href="startup_llama_kernels.html">package preparation, exact stage chains and complete kernel files</a> · <a href="startup_llama_device_kernels.html">prefill/decode device and encoding selection</a>.</div>'
    text += '<section id="packages"><h2>Default direct package labels</h2><p>SOURCE · Derived from <code>bazel/mojo_aliases.bzl</code> with the default <code>MODULE.bazel</code> invocation. Each source link opens the complete unchanged file offline. Build files show exact sources, imports, Mojo and C++ dependencies; exports show the package API.</p>'
    text += '<table><thead><tr><th>Label → real source root</th><th>One-line role</th><th>Complete source</th></tr></thead><tbody>'
    for name, label, root in packages_rows:
        text += f'<tr data-package="{name}"><td><code>{html.escape(label)}</code><br><code>{html.escape(root)}</code></td><td>{html.escape(ROLES[name])}</td><td>'+source_anchor(f'pkg_{name}_build',1,'BUILD.bazel')+' '+source_anchor(f'pkg_{name}_exports',1,'__init__.mojo')+'</td></tr>'
    text += '</tbody></table></section>'
    text += '<section id="registrations"><h2>Every top-level registered implementation</h2>'
    text += f'<p><b>{counts["register"]} numerical/graph kernel registrations</b>; <b>{counts["register_internal"]} compiler primitives</b>; <b>{counts["register_shape_function"]} shape-function registrations</b>. Counts are registrations, including device variants; they are not unique GPU launch counts.</p>'
    text += '<p>Inventory scope: all top-level registration decorators in the default production source roots, including transitional tile implementations. Documentation examples are excluded. Lower-level helpers and vendor entry points are reached through the package exports and complete BUILD dependency lists. Availability in this inventory does not make an operation active in Llama 2.</p><table><thead><tr><th>Implementation module</th><th>Kernels</th><th>Primitives</th><th>Shape functions</th></tr></thead><tbody>'
    modules = sorted({row['file'] for row in rows})
    manifest = dict(revision=next(iter(sources.values()))['revision'], packages=[], registrations=[])
    for name, label, root in packages_rows:
        manifest['packages'].append(dict(name=name,label=label,root=root,role=ROLES[name]))
    for alias in modules:
        subset = [row for row in rows if row['file']==alias]
        number = Counter(row['kind'] for row in subset)
        filename = 'startup_kernels_'+alias.removeprefix('reg_')+'.html'
        text += f'<tr><td><a href="{filename}">{html.escape(sources[alias]["path"])}</a></td><td>{number["register"]}</td><td>{number["register_internal"]}</td><td>{number["register_shape_function"]}</td></tr>'
        page = header('Registered implementations · '+Path(sources[alias]['path']).stem,
                      'Exact operation names, device qualifiers, one-line descriptions and complete source.', '', nav)
        page = page.replace('</head>', '<link rel="stylesheet" href="startup.css"></head>')
        page += '<nav class="in-page"><a href="startup_packages.html#registrations">← Package inventory</a><a href="build_startup.html#q7">Startup P1 explanation</a></nav>'
        page += '<p>SOURCE · '+source_anchor(alias,1,sources[alias]['path'])+'</p>'
        page += '<p>One-line purposes summarize source documentation and the registered operation/delegation. These editorial summaries accompany complete unchanged source. A shape function computes output metadata; a primitive manages runtime state; a graph kernel supplies an operation implementation.</p>'
        for kind, title in [('register','Numerical / graph kernels'),('register_internal','Compiler runtime primitives'),('register_shape_function','Output shape functions')]:
            relevant = [row for row in subset if row['kind']==kind]
            if not relevant: continue
            page += f'<section><h2>{title} · {len(relevant)}</h2><table><thead><tr><th>Operation → implementation</th><th>Device selection</th><th>One-line purpose</th></tr></thead><tbody>'
            for row in relevant:
                identifier = f'entry-{row["line"]}'
                qualifiers = ', '.join(f'{k}={v}' for k,v in row['device'].items()) or 'wildcard / no device qualifier'
                description = describe(row)
                page += f'<tr id="{identifier}" data-registration="{kind}"><td><code>{html.escape(row["op"])}</code><br>'+source_anchor(alias,row['line'],row['symbol'])+f'</td><td>{html.escape(qualifiers)}</td><td>{html.escape(description)}</td></tr>'
                manifest['registrations'].append({k:v for k,v in row.items() if k not in ('description','body')} | dict(description=description,page=filename,fragment=identifier))
            page += '</tbody></table></section>'
        (out/filename).write_text(page+footer())
    text += '</tbody></table></section><section id="connection"><h2>How a Llama operation reaches packaged code</h2>'
    text += md('''
```text
Python Llama module / GraphSpec
    │ trace: typed graph operations (G1)
    ▼
KernelLibrary → native Analysis → built-in declarations → MojoRegistry
    │ registered name + type / api / arch / model → implementation
    ▼
builtin_kernels wrapper
    │ calls nn / linalg / algorithm with layout + dtype + shape parameters
    ▼
Mojo specialization → host code + target device code → compiled MEF (C1)
    │ init with actual named weights and device handles
    ▼
M1 execute → AsyncRT readiness / continuations → device driver submission
```

The package build precompiles reusable parametric code into `.mojoc`. Model-specific compiler work selects and specializes that code later. P1 carries implementation code and dependencies; checkpoint weights and request KV pages are separate resources. The built-in decoder has no explicit custom source extensions by default.

Follow [the Llama graph](decoder_trace.html), [compiler selection](mo_to_map.html), [Mojo code generation](mojo_codegen.html), [AsyncRT execution](asyncrt_execution.html) and [driver submission](driver.html) for the next boundaries.
''')
    for alias,needle,label in [('graph_analysis','M::Graph::Python::Analysis::ensureModule()','Analysis::ensureModule'),('registration_api','def register(','register / device selection')]:
        line = next(i for i,s in enumerate(sources[alias]['text'].splitlines(),1) if needle in s)
        text += source_anchor(alias,line,label)+' '
    text += '</section>'
    (out/'startup_packages.html').write_text(text+footer())
    # Split the machine-readable inventory too; large registration dumps are unnecessary.
    (out/'startup_packages.json').write_text(json.dumps({k:v for k,v in manifest.items() if k!='registrations'},indent=2)+'\n')
    for alias in modules:
        subset = [r for r in manifest['registrations'] if r['file']==alias]
        (out/('startup_inventory_'+alias.removeprefix('reg_')+'.json')).write_text(json.dumps(subset,indent=2)+'\n')
    print(f'Startup inventory: {len(packages_rows)} packages; {dict(counts)}; {len(modules)} module pages')
