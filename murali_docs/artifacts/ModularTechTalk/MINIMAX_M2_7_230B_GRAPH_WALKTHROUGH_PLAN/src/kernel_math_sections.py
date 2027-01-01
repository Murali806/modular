"""All-block math/GPU reader, exact source excerpts and small watch steppers."""
import html
import json
import math
import re
from deep_build import HERE, ROOT, FILES, prose, source


def code_color(text, highlights=(), output_highlights=()):
    chunks = re.split(r'("(?:[^"\\]|\\.)*"|\'(?:[^\'\\]|\\.)*\'|\#.*?$|//.*?$)', text, flags=re.M)
    keywords = r'\b(?:def|class|struct|comptime|var|return|if|else|elif|for|in|while|with|from|import|raises|case|match)\b'
    highlight_patterns = [
        rf'\b{re.escape(token)}\b' if token.isidentifier() else re.escape(token)
        for token in (*output_highlights, *highlights)
    ]
    tokens = '|'.join([*highlight_patterns, keywords])

    def format_token(match):
        token = match.group()
        if token in output_highlights:
            return f'<mark class="hl-output">{token}</mark>'
        if token in highlights:
            return f'<mark class="hl-shape">{token}</mark>'
        return f'<span class="tok-key">{token}</span>'

    out = []
    for i, chunk in enumerate(chunks):
        safe = html.escape(chunk)
        if i % 2:
            cls = 'tok-comment' if chunk.startswith(('#', '//')) else 'tok-string'
            out.append(f'<span class="{cls}">{safe}</span>')
        else:
            out.append(re.sub(tokens, format_token, safe))
    return ''.join(out)


def excerpt(alias, needle, length, title, highlights=(), output_highlights=()):
    lines = (ROOT/FILES[alias]).read_text().splitlines()
    exact = re.fullmatch(r'@(\d+)', needle)
    start = int(exact[1]) - 1 if exact else next(i for i,l in enumerate(lines) if needle in l)
    text = '\n'.join(f'{i+1:5}  {line}' if line else f'{i+1:5}'
                     for i,line in enumerate(lines[start:start+length], start))
    return ('<details class="comment"><summary>Source excerpt · '+html.escape(title)+'</summary><div><p>'+
            source(alias,needle,'Open the complete source')+f' · L{start+1}–{min(start+length,len(lines))}</p>'+
            '<pre class="diagram"><code>'+code_color(text, highlights, output_highlights)+'</code></pre></div></details>')


def animation(title, boxes, frames):
    data=json.dumps(frames).replace('<','\\u003c')
    return (f'<div class="animation" data-animation><h3>{html.escape(title)}</h3>'
            '<div class="anim-controls"><button data-prev type="button">Previous</button><button data-play type="button">Play</button><button data-next type="button">Next</button></div>'
            '<p class="anim-stage" aria-live="polite"></p><div class="anim-grid">'+
            ''.join(f'<div class="anim-box">{html.escape(b)}</div>' for b in boxes)+
            '</div><pre class="diagram anim-watch"></pre><script type="application/json">'+data+'</script></div>')


SNIPPETS = {
 'kernel-contract': [('device_mojo','def enqueue_function',24,'host launch API')],
 'quant-math': [('quant_gpu','comptime group_size = num_cols',16,'derive group/thread dimensions'),('quant_gpu','var kernel = _QuantizeFp8Kernel',43,'selected kernel and row-bounded grid')],
 'qkv-math': [('attention','def wqkv',16,'join Q/K/V declarations'),('qkv_kernel','var scratch_buffer = context.enqueue_create_buffer',21,'allocate selected FP8 GEMM scratch'),('quant_gpu','def value_epilogue_wrapper',24,'SM100 matmul followed by mapped epilogue')],
 'qk-norm': [('attention','def _apply_q_rms_norm',21,'full Q-projection reduction'),('norm_cache','def key_cache_input_fn',39,'load a logical row through paged cache'),('norm_cache','def key_cache_output_fn',39,'write normalized K back')],
 'partial-rope': [('rope','rotary_dim = int',19,'MiniMax frequency exponent'),('qk_rope','comptime has_nope_prefix',7,'selected prefix branch'),('qk_rope','def rope_fn',31,'token/request/position watch'),('qk_rope','if is_q_proj:',39,'Q and K helper calls')],
 'kv-math': [('qkv_kernel','def _store_fused_qkv_element',65,'split output columns into Q and K/V cache writes')],
 'attention-math': [('attention','attn_out = flash_attention_ragged',13,'causal Python call'),('sm100_attention','comptime KernelStruct = SM100MHA2Q',57,'actual SM100 entry and launch contract')],
 'attention-gpu': [('sm100_attention_body','if warp_idx < 8:',22,'softmax warps'),('sm100_attention_body','elif warp_idx < 12:',20,'correction warps'),('sm100_attention_body','if warp_idx == 13:',18,'load warp'),('sm100_attention_body','elif warp_idx == 12:',19,'MMA warp')],
 'output-residual': [('block','def _post_attention',35,'mode-specific residual/collective behavior')],
 'router-math': [('router','logits = self._gate_logits',13,'sigmoid and bias inputs'),('l_kernels','if n_groups == 1:',19,'single-group graph-op selection')],
 'router-gpu': [('router_gpu','comptime tokens_per_block = 4',42,'four token warps per block'),('router_gpu','comptime vec = 4 if n_routed_experts',18,'lane mapping'),('router_gpu','comptime for r in range(n_experts_per_tok)',40,'warp rounds, original scores and normalization')],
 'ep-math': [('ep_manager','def _common_grouped_matmul_metadata',19,'capacity metadata on CPU'),('ep_ops','elif is_fp8:',18,'distributed FP8 dispatch selection'),('ep_host','comptime fused_dispatch = dispatch_kernel',24,'bind the dispatch GPU entry')],
 'expert-math': [('strategy','class Fp8Strategy',26,'FP8 strategy'),('strategy','hidden, input_scales, expert_start, expert_ids, usage_stats',16,'grouped GEMM operand tuple')],
 'expert-gpu': [('gemm','comptime umma_shape: IndexList[3] = Index(64, 128, 32)',24,'selected grouped-GEMM configuration'),('sm100_config','def _compute_block_tile_shape',11,'derive block tile'),('gemm','var grid_dim = (',38,'persistent launch'),('gemm','var scheduler = TileScheduler[',14,'group offsets and tile scheduler')],
 'pipeline-math': [('gemm','comptime b200_smem',65,'shared bytes and stage-count formula'),('gemm','var base_ptr_smem = external_memory',22,'one CTA shared-memory address map'),('tma_state','struct PipelineState',40,'stage index and phase')],
 'silu-down': [('strategy','activated = _gated_activation_ops',16,'activation feeding grouped FP8 quantization'),('moe_fp8','down_inputs = (down_in, silu_scales)',22,'down operands preserve expert metadata')],
 'combine-math': [('ep_gpu','def combine_kernel',28,'combine GPU entry'),('block','def _post_mlp',38,'second residual / mode alternatives')],
 'tail-math': [('block','last_token_per_dev =',37,'last rows, norm, head and logits'),('l_linear','linear_outs = [',7,'head shards and allgather')],
 'kernel-programming': [('gpu_memory','def external_memory',28,'dynamic shared view API'),('gpu_sync','def barrier',25,'CTA synchronization API')],
}


EMBEDDING_OUTPUT_NAMES = (
    '{var output}', 'output', 'output_fn', 'output_shape', 'output_rank',
    'FusedOutputTensor', 'OutputFnType', '_lambda_store', 'result', 'outputs',
    'output_param_decls',
)
EMBEDDING_INPUT_NAMES = (
    '{var input}', '{var indices}', 'input', 'indices', 'input_fn', 'indices_fn',
    'embedding_shard', 'input_mask', 'indices_per_device', 'input_shape',
    'indices_shape', '_lambda_load', '_fused_load',
)
GRID_OUTPUT_DOMAIN = ('shape', 'num_packed_elems', 'unpacked_tail_length', 'packed_region_length')

EMBEDDING_SNIPPETS = {
 'embedding-shards-explanation': [
   ('embedding', 'def _per_device_call', 34, 'shard, safe local index, gather and mask'),
   ('embedding', '# Broadcast indices to all devices.', 10, 'broadcast IDs, gather on every rank, then allreduce'),
   ('block', 'h = self.embed_tokens(tokens, signal_buffers)', 19, 'DP splits after embedding', (), ('h',)),
 ],
 'embedding-accessors': [
   ('gather_adapter', 'struct Gather:', 53, 'Gather.execute and its three accessor callbacks',
    (), ('val',)),
 ],
 'embedding-call-path': [
   ('l_graph_gather', '    input, indices = TensorValue(input), TensorValue(indices)', 18,
    'Python gather declares and returns a symbolic result'),
   ('gather_gpu', '    _gather_impl[', 18, 'callback overload disables prefetch'),
   ('gather_gpu', 'def _gather_impl[', 115, 'host routine creates the callback and chooses the SIMD branch',
    (), ('idx',)),
   ('elementwise_host', 'def _elementwise_impl[', 77, 'CPU, plugin and standard GPU branches',
    (), ('shape', 'coords')),
 ],
 'embedding-launch': [
   ('cuda_targets', 'comptime NvidiaBlackwellFamily', 8, 'warp size and resident thread capacity'),
   ('cuda_targets', 'comptime _b100_target', 17, '128-bit SIMD target used by B200'),
   ('cuda_targets', 'comptime B200', 18, 'source B200 record with 148 SMs'),
   ('simd_info', 'def simd_width_of[', 16, 'SIMD width equals target bits divided by value bits'),
   ('elementwise_gpu', 'comptime registers_per_thread = 255', 30, 'B200 block size and NVIDIA loop-unroll defaults'),
   ('elementwise_gpu', '@527', 42, 'grid calculation, kernel construction and ctx.enqueue_function',
    (), (*GRID_OUTPUT_DOMAIN, 'length')),
 ],
 'embedding-grid': [
   ('elementwise_gpu', 'def _start_indices_of_nth_element[', 28, 'flat element offset to output coordinates',
    (), ('n', 'shape', 'res')),
 ],
 'embedding-thread': [
   ('elementwise_gpu', 'struct _GridStrideKernel[', 87, 'complete callable GPU entry, including bounds and tail handling',
    (), (*GRID_OUTPUT_DOMAIN, 'idx', 'base_idx', 'start_indices', 'si')),
   ('gather_gpu', 'var indices_index = DynamicCoord[.int64, indices_shape.size]()', 62, 'token ID lookup, input coordinates, SIMD load and output store',
    ('indices_index', 'data_index', 'data_indices', 'normalized_coords'), ('coords', 'data')),
 ],
 'embedding-memory': [
   ('grid_controls', 'struct PDL[', 41, 'wait for predecessor grids and release dependents'),
 ],
}


NORM_INPUT_NAMES = (
    '{var input}', 'input', 'input_fn', '_lambda_load', 'x', 'gamma', 'weight',
    'g_raw', 'gamma_with_offset', '_row_regs',
)
NORM_OUTPUT_NAMES = (
    '{var output}', 'output', 'output_fn', 'FusedOutputTensor', '_lambda_store',
    'result', 'output_param_decls',
)
NORM_SNIPPETS = {
 'norm-object-tree': [
   ('block', 'create_norm = functools.partial', 7, 'MiniMax RMSNorm factory'),
   ('l_norm', 'def __call__(self, x: TensorValue)', 23, 'cast and place gamma; record the graph op'),
   ('block', 'last_token_per_dev =', 23, 'last-token gather, allgather, final norm and head'),
 ],
 'norm-equation': [
   ('rms_body', '    def body[', 32, 'row body captures and FP32 square'),
   ('rms_body', 'var ssq = row.reduce', 48, 'row sum, rsqrt, gamma and the cast order'),
 ],
 'norm-call-path': [
   ('l_rms_graph', '    input = TensorValue(input)', 22, 'symbolic input, weight and result'),
   ('rowwise_gpu', 'struct _BlockKernel[', 38, 'the callable GPU entry and its row loop'),
 ],
 'norm-accessors': [
   ('rms_adapter', '        # Shape passed via `input.shape_coord()`', 54,
    'Mojo callbacks and compile-time row width'),
 ],
 'norm-launch': [
   ('rowwise_gpu', '    def dispatch_bs_default() raises', 37, 'SIMD gate and the launch arguments'),
   ('rowwise_gpu', '    # Pick BS adaptively:', 14, 'small, large and default block choices'),
 ],
 'norm-thread': [
   ('rowwise', '    comptime _FUSE_BYTE_BUDGET = 256', 11, 'static register-cache eligibility'),
   ('rowwise', '        comptime if Self._fuse:', 19, 'each thread stages two input chunks'),
 ],
 'norm-sync': [
   ('rms_monoids', '@510', 45, 'ReduceSum horizontal fold and parallel sum'),
   ('rms_block_sum', '    comptime smem_stride = n_warps + padding', 67,
    'warp partials, shared memory, broadcast and barriers'),
 ],
}


def lesson_cells(raw, stepper, stepper_id, snippets, input_names, output_names):
    """Render source-linked comments and a watch animation beside their topics."""
    def render(content, level):
        parts = re.split(rf'^{"#" * level} ', content, flags=re.M)
        # A parent can place its nested comments before the rest of its prose.
        before, _, after = parts[0].partition('\n<!-- nested-comments -->\n')
        body = prose(before)
        for part in parts[1:]:
            head, child = part.split('\n', 1)
            ident, title = head.split(' | ', 1)
            detail = render(child, level + 1)
            if ident == stepper_id:
                detail += stepper
            for alias, needle, length, label, *styles in snippets.get(ident, []):
                highlights = styles[0] if styles else ()
                output_highlights = styles[1] if len(styles) > 1 else ()
                detail += excerpt(
                    alias, needle, length, label, (*input_names, *highlights),
                    (*output_names, *output_highlights),
                )
            body += (f'<details class="comment" id="{html.escape(ident)}">'
                     f'<summary>{html.escape(title)}</summary><div>{detail}</div></details>')
        return body + prose(after)

    return render(raw, 3)


def animations():
    out={}
    out['embedding-math']=animation(
      'Watch · GPU 2 / block 15 / thread 12',
      ['GPU IDs', 'group index', '(t,d)', 'local ID', 'input view', '8 values', 'output store', 'bounds / done'],
      [
        dict(title='All threads enter _GridStrideKernel.__call__; follow one thread',active=[0],
             watch='block_idx.x=15; thread_idx.x=12\nwarp=0; lane=12; simd_width=8\n{OUTPUT:Output domain=[512,3072]}. {SHAPE:embedding_shard=E_1[25008,3072]}.'),
        dict(title='Compute this thread’s packed callback group',active=[1],done=[0],
             watch='tid = thread_idx.x + 128 * block_idx.x = 1932\nstride = 128 * 1536 = 196608\n{OUTPUT:base_idx=1932}; e=0; {OUTPUT:idx}=base_idx+e*stride=1932'),
        dict(title='Convert the flat value offset to token row and channel',active=[2],done=[0,1],
             watch='{OUTPUT:flat = idx * 8 = 15456}\n{OUTPUT:t = 15456 // 3072 = 5}; {OUTPUT:d = 15456 % 3072 = 96}\nself.func[8,8]({OUTPUT:Coord(5,96)}) → gather_elementwise_fn'),
        dict(title='Read the safe local token ID',active=[3],done=[0,1,2],
             watch='{OUTPUT:coords=(5,96)}; axis=0 → {SHAPE:indices_index=(5)}\nID[5]=25011; rank 1 starts at 25008; valid=1\n{SHAPE:indices_fn[1]((5)) → safe_local_ids[5] = 25011-25008=3}'),
        dict(title='Build the source coordinate while keeping the output coordinate',active=[4],done=[0,1,2,3],
             watch='{SHAPE:data_indices=(3,96)}; {OUTPUT:output coords stay (5,96)}\n0 <= 3 < 25008: the safe row is in range.\nSource element offset=3*3072+96=9312.'),
        dict(title='Load eight embedding values into this thread',active=[5],done=[0,1,2,3,4],
             watch='{SHAPE:input_fn[8,8]((3,96)) → input._lambda_load(...)}\n{OUTPUT:data} = [E_1[3,96], E_1[3,97], ..., E_1[3,103]]\nEight BF16 values = 16 bytes. No dot product or sum.'),
        dict(title='Store those eight values at eight different output channels',active=[6],done=[0,1,2,3,4,5],
             watch='{OUTPUT:output_fn[8,8]((5,96), data)} → {OUTPUT:output._lambda_store(...)}\n{OUTPUT:output[5,96…103]} receives the eight values; this rank’s mask=1.\n{OUTPUT:Output byte offset=(5*3072+96)*2=30912}.'),
        dict(title='The remaining unrolled groups are outside this output',active=[7],done=[0,1,2,3,4,5,6],
             watch='e=1 → {OUTPUT:idx=198540}; e=2 → {OUTPUT:395148}; e=3 → {OUTPUT:591756}\nAll are >=196608, so they are skipped. No scalar tail.\nThe PDL scope releases dependents. Mask/allreduce precede DP split.\nSOURCE-derived arithmetic; this stepper does not run a GPU kernel.'),
      ])
    out['norm-math']=animation(
      'Watch · one 3,072-channel RMSNorm row',
      ['block → row', 'thread loads', 'private sum', 'warp sums', 'block sum', 'normalize', 'output store'],
      [
        dict(title='Block 5 selects row 5',active=[0],
             watch='block_idx.x=5; grid_dim.x=64; block_dim.x=256\n{SHAPE:input row = 5}; follow thread_idx.x=12, warp 0, lane 12.'),
        dict(title='Thread 12 loads its two chunks',active=[1],done=[0],
             watch='stride = 256 × 8 = 2048 channels\n{SHAPE:input[5,96:104]} = eight 1s\n{SHAPE:input[5,2144:2152]} = eight 5s\nThe known-width Row path retains both chunks for the write phase.'),
        dict(title='Thread 12 adds FP32 squares and folds its private vector',active=[2],done=[0,1],
             watch='private acc has eight entries: each is 1² + 5² = 26\nstate.reduce() adds the eight entries → 208\n208 is only this thread’s contribution.'),
        dict(title='The eight warps publish their eight partial sums',active=[3],done=[0,1,2],
             watch='Each warp combines the sums from its 32 threads.\nLane 0 of each warp publishes to shared memory:\n[6656, 6656, 10240, 10240, 2304, 2304, 4096, 4096]\nBarrier 1: wait until all eight warp sums are ready.'),
        dict(title='Warp 0 combines the eight sums; all threads read the total',active=[4],done=[0,1,2,3],
             watch='Warp 0 lanes 0…7 read the eight scalars; lanes 8…31 contribute 0.\nWarp 0 lane 0 writes ssq=46592 to shared slot 0.\nBarrier 2: all threads can read ssq. Barrier 3: protect scratch reuse.'),
        dict(title='Thread 12 scales its cached values using the row statistic',active=[5],done=[0,1,2,3,4],
             watch=f'ssq/3072 = 15.1666667\ninv_rms = 1/sqrt(ssq/3072 + 1e-6) ≈ {1/math.sqrt(46592/3072+1e-6):.9f}\n{{SHAPE:gamma=1}} in the teaching row; cast x×inv_rms to BF16, then multiply gamma.'),
        dict(title='Thread 12 writes its two channel groups',active=[6],done=[0,1,2,3,4,5],
             watch='{OUTPUT:output[5,96:104]} = 0.255859375 per channel in the teaching row\n{OUTPUT:output[5,2144:2152]} = 1.28125 per channel\nOther threads write their own channels. SOURCE-derived example; no GPU measurement.'),
      ])
    frames=[]
    for p in [0,1,5,64]:
        a,b=2.0,3.0;c,s=math.cos(p),math.sin(p)
        frames.append(dict(title=f'Position{p}, pair j=0',active=[0,1],watch=f'nu_0=1; angle={p}; cos={c:.6f}; sin={s:.6f}\nx[0]=2; x[32]=3 → y[0]={a*c-b*s:.6f}, y[32]={a*s+b*c:.6f}\nChannels64…127 unchanged. Apply independently to each Q/K head.'))
    out['partial-rope']=animation('Watch · the same Q/K pair at different positions',['prefix0…31','prefix32…63','unchanged64…95','unchanged96…127'],frames)
    scores=[.2,-.4,1.1,.6,-.8,.3]; vals=[2,4,-1,3,5,7];m=-math.inf;l=0;o=0;frames=[]
    for chunk in range(3):
        ss=scores[2*chunk:2*chunk+2];vv=vals[2*chunk:2*chunk+2];nm=max(m,max(ss));alpha=0 if m==-math.inf else math.exp(m-nm);pp=[math.exp(x-nm) for x in ss];l=alpha*l+sum(pp);o=alpha*o+sum(x*y for x,y in zip(pp,vv));m=nm
        frames.append(dict(title=f'Watch query token5, key tile{chunk}',active=[2*chunk,2*chunk+1],done=list(range(2*chunk)),watch=f'Illustrative scores for visible keys0…5; future keys6…63 are masked.\ns={ss}; V[d]={vv}\nm={m:.6f}, l={l:.6f}, o[d]={o:.6f}; current o/l={o/l:.6f}\nReal kernel tile widths differ; this stepper isolates online-softmax arithmetic.'))
    out['attention-math']=animation('Watch · online softmax for token5, head13, one output channel',[f'key{i}' for i in range(6)],frames)
    out['router-gpu']=animation('Watch · block1 routes tokens4…7', ['warp0/token4','warp1/token5','warp2/token6','warp3/token7'],[
      dict(title='Four independent token warps load expert scores',active=[0,1,2,3],watch='block_idx.x=1; token_idx=block_idx.x×4+warp_id\nEach warp covers256 experts. Lane0 holds0…3 and128…131.'),
      dict(title='Follow warp1: retain biased keys and original scores',active=[1],watch='key[e]=sigmoid(logit[e])+bias[e]; score[e]=sigmoid(logit[e])\nEach lane sorts8 candidates locally.'),
      *[dict(title=f'Warp1 top-k round{r}',active=[1],watch=f'Warp max of current lane heads → selected expert for slot{r}.\nTie → lowest expert ID. Remove that winner; retain its unbiased score.\nOther token warps run the same algorithm on their own data.') for r in range(8)],
      dict(title='Lanes0…7 store selected IDs and normalized original scores',active=[0,1,2,3],watch='Each warp reduces only its8 selected original scores.\nweights sum to1 when the sum is nonzero and routed_scaling_factor=1.')])
    experts=[2,35,68,101,134,167,200,233]
    out['ep-math']=animation('Watch · token(rank3,row5) visits its selected experts',[f'rank{i} / expert{e}' for i,e in enumerate(experts)], [
      dict(title='Router defines eight destinations',active=list(range(8)),watch='Synthetic selected IDs=[2,35,68,101,134,167,200,233]\nFor each route retain(src_rank=3,src_row=5,slot).'),
      dict(title='Dispatch packs token rows and quantization metadata',active=list(range(8)),watch='Token hidden width3072. Destination=floor(expert/32).\nThe same token appears in8 assignments; its weights are not sent.'),
      dict(title='Each owner groups received rows by expert',active=list(range(8)),watch='row_offsets define packed segments; expert_ids choose weight sets.\nCounts depend on routing.16 rows/expert is only the uniform average.'),
      dict(title='Owners compute gate/up → SiLU×up → down',active=list(range(8)),watch='Every route returns a3072-wide output from its own expert network.'),
      dict(title='Combine returns and weights the eight outputs',active=[3],done=list(range(8)),watch='For synthetic channel d:\nscores=[.9,.8,.7,.6,.5,.4,.3,.2], outputs=[10,20,30,40,50,60,70,80]\nsum(score×output)/sum(score)=156/4.4=35.45454545\nStore at rank3,row5,channel d; add the retained residual.')])
    out['pipeline-math']=animation('Watch · a ring with3 slots (illustrative S)', ['slot0','slot1','slot2','TMEM accumulator'],[
      *[dict(title=f'K chunk{j}: slot{j%3}, generation{j//3}',active=[j%3,3],watch=f'chunk{j} covers features{128*j}…{128*j+127}\nProducer waits for EMPTY slot{j%3}; load input/scales; publish FULL.\nMMA waits for FULL; add contribution; release slot.\nThe SAME output tile retains its accumulated sum across chunks.\nThis3-slot visualization teaches reuse; source computes actual stage count.') for j in range(7)],
      dict(title='After all24 K chunks, write gate/up tile',active=[3],done=[0,1,2],watch='K=3072; BK=128;3072/128=24 chunks.\nDown projection uses1536/128=12 chunks.\nMMA_K=32:4 MMA depth steps fit one128-feature input chunk.')])
    return out


def build():
    anim=animations();sections=[]
    for part in re.split(r'^@@ ',(HERE/'kernel_math.md').read_text(),flags=re.M)[1:]:
        head,raw=part.split('\n',1);ident,title=head.split(' | ',1)
        if ident == 'embedding-math':
            body=lesson_cells(raw, anim[ident], 'embedding-thread', EMBEDDING_SNIPPETS,
                              EMBEDDING_INPUT_NAMES, EMBEDDING_OUTPUT_NAMES)
        elif ident == 'norm-math':
            body=lesson_cells(raw, anim[ident], 'norm-thread', NORM_SNIPPETS,
                              NORM_INPUT_NAMES, NORM_OUTPUT_NAMES)
        else:
            body=prose(raw)
            if ident in anim:body+=anim[ident]
        for args in SNIPPETS.get(ident,[]):body+=excerpt(*args)
        sections.append((ident,title,body))
    return sections
