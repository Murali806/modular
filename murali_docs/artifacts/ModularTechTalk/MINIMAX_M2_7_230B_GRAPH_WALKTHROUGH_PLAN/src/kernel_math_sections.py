"""All-block math/GPU reader, exact source excerpts and small watch steppers."""
import html
import json
import math
import re
from deep_build import HERE, ROOT, FILES, prose, source


def code_color(text):
    chunks = re.split(r'("(?:[^"\\]|\\.)*"|\'(?:[^\'\\]|\\.)*\'|\#.*?$|//.*?$)', text, flags=re.M)
    out = []
    for i, chunk in enumerate(chunks):
        safe = html.escape(chunk)
        if i % 2:
            cls = 'tok-comment' if chunk.startswith(('#', '//')) else 'tok-string'
            out.append(f'<span class="{cls}">{safe}</span>')
        else:
            out.append(re.sub(r'\b(def|class|struct|comptime|var|return|if|else|elif|for|in|while|with|from|import|raises|case|match)\b',
                              r'<span class="tok-key">\1</span>', safe))
    return ''.join(out)


def excerpt(alias, needle, length, title):
    lines = (ROOT/FILES[alias]).read_text().splitlines()
    start = next(i for i,l in enumerate(lines) if needle in l)
    text = '\n'.join(f'{i+1:5}  {line}' if line else f'{i+1:5}'
                     for i,line in enumerate(lines[start:start+length], start))
    return ('<details class="comment"><summary>Source excerpt · '+html.escape(title)+'</summary><div><p>'+
            source(alias,needle,'Open the complete source')+f' · L{start+1}–{min(start+length,len(lines))}</p>'+
            '<pre class="diagram"><code>'+code_color(text)+'</code></pre></div></details>')


def animation(title, boxes, frames):
    data=json.dumps(frames).replace('<','\\u003c')
    return (f'<div class="animation" data-animation><h3>{html.escape(title)}</h3>'
            '<div class="anim-controls"><button data-prev type="button">Previous</button><button data-play type="button">Play</button><button data-next type="button">Next</button></div>'
            '<p class="anim-stage" aria-live="polite"></p><div class="anim-grid">'+
            ''.join(f'<div class="anim-box">{html.escape(b)}</div>' for b in boxes)+
            '</div><pre class="diagram anim-watch"></pre><script type="application/json">'+data+'</script></div>')


SNIPPETS = {
 'kernel-contract': [('device_mojo','def enqueue_function',24,'host launch API')],
 'embedding-math': [('embedding','def _per_device_call',38,'vocabulary interval, safe index and gather'),('gather_gpu','def _gather_impl',30,'gather body contract')],
 'norm-math': [('rms_body','var ssq = row.reduce',49,'reduction, normalization, gamma and cast order')],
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


def animations():
    out={}
    out['norm-math']=animation('Watch · one3072-channel RMSNorm row', [f'channels {512*i}…{512*(i+1)-1}' for i in range(6)], [
      dict(title='Load six512-value regions of the same row',active=list(range(6)),watch='Illustrative values in region g are all g+1. Gamma=1.\nThe tensor still has shape[64,3072]; we watch token5 only.'),
      *[dict(title=f'Region{i}: add512×{i+1}² to the row sum',active=[i],done=list(range(i)),watch=f'partial={512*(i+1)**2}\nrunning sum after region{i}={512*sum(j*j for j in range(1,i+2))}') for i in range(6)],
      dict(title='Reduce → reciprocal RMS → scale every coordinate',active=list(range(6)),watch=f'sum_sq=46592; mean_sq=46592/3072=15.1666666667\ninv_rms=1/sqrt(mean_sq+1e-6)={1/math.sqrt(46592/3072+1e-6):.9f}\nThese regions illustrate partial sums; actual lane mapping follows rowwise dispatch.')])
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
        body=prose(raw)
        if ident in anim:body+=anim[ident]
        for args in SNIPPETS.get(ident,[]):body+=excerpt(*args)
        sections.append((ident,title,body))
    return sections
