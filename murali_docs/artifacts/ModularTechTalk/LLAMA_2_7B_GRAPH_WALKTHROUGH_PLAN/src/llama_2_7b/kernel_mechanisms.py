"""Focused annotations of the statements that hide the difficult mechanisms."""

DETAILS = {
 'gather': [
  ('How output coordinates become addresses','llama_gather','var data_index = indices_fn[1](indices_index)',
   'For axis=0, output (t,j) selects indices[t], then reads input (indices[t],j). The code builds DynamicCoord values using runtime axis predicates over compile-time coordinate positions, keeping coordinates in registers where possible. Embedding uses R=32000; final-hidden selection uses R=T.'),
  ('CPU error reporting versus GPU checking','llama_gather','error_index_ptr.value()[] = Int(data_index)',
   'A bad normalized CPU index is recorded through the error pointer and this element returns without a load. The safe-build GPU debug assertion traps invalid normalized indices. This is different from silently clamping IDs. The tokenizer should already have validated model token IDs.'),
  ('One load and the matching output store','llama_gather','var data = input_fn[simd_width, element_alignment](data_indices)',
   'The chosen input coordinate is loaded through the supplied SIMD/alignment closure, then output_fn stores at the original output coordinate. The channel axis remains 4096. A future-row prefetch is only a hint and does not replace this selected load.'),
 ],
 'rmsnorm': [
  ('Accumulator precision before squaring','reg_rowwise_normalization','var tile_accum = tile.cast[accum]()',
   'Casting before tile_accum×tile_accum makes square/reduction use the chosen accumulator type, rather than accumulating in the input storage dtype by accident. ReduceSum combines participant states across all 4096 channels. The returned inverse RMS is broadcastable; no output channel uses only its local partial sum.'),
  ('Gamma indexing and stride','reg_rowwise_normalization','comptime g_stride = 1 if reduce_dim == rank - 1 else 0',
   'Llama reduces the last channel dimension: gamma lane stride is one, so consecutive SIMD channels read consecutive gamma values. Other axis mappings can use stride zero to broadcast one gamma. col comes from the reduced-axis coordinate, independently of token row t.'),
  ('Rounding order is an explicit contract','reg_rowwise_normalization','comptime if multiply_before_cast:',
   'True multiplies gamma plus weight_offset in accumulator precision before casting the result. False casts the normalized value back first and multiplies gamma in input dtype. These expressions can differ numerically in low precision even though they have the same real-number formula.'),
 ],
 'rowwise': [
  ('When register caching is actually eligible','llama_rowwise','comptime _FUSE_BYTE_BUDGET = 256',
   'The _fuse guard requires requested caching, a GPU target, a non-split-K tier, inner-axis reduction, positive static columns, SIMD divisibility and a per-participant strip within the byte budget. D=4096 alone does not prove caching; launch distribution determines how many chunks a participant keeps.'),
  ('Warp-local versus block-local synchronization','llama_rowwise','# Row-local barrier for shmem staging:',
   'A warp tier can pack different rows into one block. Synchronizing the entire block for a warp-owned row can deadlock when only some warps cover valid rows in the last block. Shared row staging therefore uses syncwarp for the appropriate warp tier and the corresponding broader barrier for a block-owned row.'),
  ('The numerical body is injected into the scheduler','llama_rowwise','def launch[',
   'ContextParams fixes target, SIMD width, row axis, reduction-state geometry and scheduling tier. The norm body supplies square and write; CPU/GPU row launchers assign participant chunks and join states. Read the backend only after identifying these parameters.'),
 ],
 'matmul': [
  ('Block coordinates and actual matrix coverage','llama_gemm_multistage','var block_m = Int(block_idx_swizzle[1])',
   'In this selectable generic body, a block owns an output tile beginning at (block_m×BM, block_n×BN). QKV covers M=512 or 1, N=12288, K=4096; the number of covered logical tiles follows ceildiv(M,BM) and ceildiv(N,BN). BM/BN/BK are chosen configuration parameters, not the small matrix dimensions of the model.'),
  ('Circular staging and the K loop','llama_gemm_multistage','for k_tile_id in range(num_iters):',
   'The runtime K loop traverses all input-depth tiles. Circular shared iterators stage future A/B tiles while register fragments feed MMA. The static-iteration branch handles cases whose operands are already shared/local; it does not remove required K contributions.'),
  ('Wait before consumers read staged tiles','llama_gemm_multistage','async_copy_wait_group(Int32(num_pipeline_stages - 2))',
   'The selected multistage body waits for the required copy group and synchronizes participants before consuming/reusing shared tiles. These waits protect a device-internal producer/consumer pipeline. Host AsyncRT only makes the operation ready/submitted/completed; it does not replace these GPU barriers.'),
  ('Analytical traffic and intensity','reg_linalg','def epilogue_fn[',
   'For an unfused projection with two-byte A/W/C payloads, a one-read/one-write analytical baseline is bytes=2×(M×K+K×N+M×N), MACs=M×K×N and FLOPs/byte=2×MACs/bytes. Real tiling can reread weights/inputs, CPU packing adds work and fusion changes stores. Required bandwidth=estimated_bytes/target_seconds; this is a planning calculation, not measured traffic.'),
 ],
 'rope_split_store': [
  ('Split boundaries and per-element regions','rope_kernel','var qk_offset = q_dim + k_dim',
   'With Q and K widths 4096, boundaries are Q=[0,4096), K=[4096,8192), V=[8192,12288). A processed (global_token_idx,col) maps to Q output or to a K/V head/channel. K and V subtract their respective region starts before dividing by head_size=128.'),
  ('SIMD width must respect rotary pairs','rope_kernel','comptime kernel_simd_width = gcd(target_simd_width, head_size)',
   'The implementation takes the GCD of the target SIMD width and head_size, then asserts width≥2 and exact head divisibility. Non-interleaved safetensors processing loads two half-width strips, interleaves for complex multiplication, and restores their original positions.'),
  ('Actual launch extent and cache payload','rope_kernel','var launch_shape = (total_seq_len, combined_dim)',
   'The logical elementwise launch extent is (T,12288); the mapper decides participant/block geometry. At two-byte values QKV is 12 MiB for T=512, Q output is 4 MiB, and new K/V writes are 8 MiB for this layer. Across 32 layers the prompt KV payload is 256 MiB. The flat QKV buffer is transient; cached K/V survive decode.'),
 ],
 'kv_address': [
  ('Page index and slot are computed before the LUT read','kv_types','var lut_block_index, tok_in_block_idx = divmod(',
   'This is the PagedKVCache method. divmod(p,page_size) selects the logical page and within-page token. It checks slot, request and lookup extents before loading lookup_table[batch_idx,lut_block_index]. A continuous cache overload uses a different mapping; its similarly named row_idx is not this path.'),
  ('Physical stride is not always packed page size','kv_types','return block_idx * self._stride() + UInt32(tok_in_block_idx)',
   'The physical row is block_idx×stride+slot. The stride comes from the selected cache view and may account for a padded backing page pitch. Multiply that row by the layer/head/channel view strides for element addressing. The six-axis packed formula in this guide is valid only without extra page padding.'),
  ('Pool capacity, valid tokens and external lifetime','kv_types','struct PagedKVCacheCollection[',
   'At page_size=128, one physical block holds 128×0.5 MiB=64 MiB of two-byte Llama K/V across 32 layers. A 513-token request needs five assigned blocks (320 MiB capacity) but has only 256.5 MiB valid payload. The borrowed collection does not own DeviceBuffers; runtime keepalives retain the backing allocation. Attention must use valid lengths, not every assigned slot.'),
 ],
 'causal_softmax': [
  ('The producer stores base-two LSE','llama_attn_sm100_combine','# LSE and reduction accumulate in f32',
   'The selected FA4 split-K contract exposes normalized o_partial and lse_partial in float32. A partition LSE is log2(local_denominator)+local_max in the same scaled domain as the producer. Treating it as a natural-log value changes the weighting and can silently corrupt outputs.'),
  ('Warp-reduce a stable global normalizer','llama_attn_sm100_combine','var global_lse = log2(sum_exp) + m',
   'The combine first takes m=max(partition LSE). Each participant accumulates exp2(lse−m); warp.sum forms the global sum. log2(sum)+m is the global LSE. The final scale for partition r is exp2(lse_r−global_lse), applied to its already normalized output.'),
  ('An all-empty partition row has an explicit guard','llama_attn_sm100_combine','if m == min_or_neg_inf[_ACC]():',
   'If every real partition has LSE=−∞, subtracting −∞ from −∞ would produce NaN. This particular combine body writes zero and returns before the exponential reduction. It is a source guard in this backend, not a universal claim about every softmax API.'),
 ],
 'sampling_policy': [
  ('Logits mode is an actual call parameter','llama_topk','topk_topp_sampling_from_prob[dtype, out_idx_type, from_logits=True](',
   'The caller forwards logits directly with temperature, min-p, top-p, top-k and seed arguments. from_logits=True makes the sampler perform the needed logits-to-probability statistics internally. The historical function name from_prob does not imply that the caller allocated a full probability matrix.'),
  ('Pivot search has cooperative reduction state','llama_topk_fi','def _block_reduce_pivot_bounds[',
   'The module has a fused pivot-bound reduction joining two sums plus min/max. These statistics let its search/filter logic update candidate bounds without fully sorting every vocabulary value. Read the caller and branch before assuming a given helper/geometry is selected.'),
  ('CPU greedy is an explicit wrapper branch','reg_kernels','if max_k == 1:',
   'The registered wrapper special-cases max_k==1 on CPU and calls argmax. Otherwise it invokes nn.topk.fused_token_sampling_cpu, which uses candidate values under its documented limits. GPU fused sampling has a separate algorithm and policy contract; these are not interchangeable launch descriptions.'),
  ('CPU argmax scans the vocabulary axis','kernel_argmax_cpu','def argmax(',
   'The CPU argmax canonicalizes the requested axis and requires the innermost axis. For logits(B,32000), axis_size is 32000 and output extent along that axis is one. It partitions independent rows/work chunks and tracks value/index pairs over the full axis; it does not compute a matrix product or tokenize the selected output.'),
 ],
}


def microscope(sources, key):
    if key not in DETAILS:
        return ''
    from kernel_pages import E, source, snippet
    text='<section id="mechanism"><h2>Implementation microscope · addresses, participants and state</h2>'
    for i,(title,alias,needle,detail) in enumerate(DETAILS[key]):
        event=dict(alias=alias,needle=needle)
        link,spec=source(sources,event)
        text+=f'<details class="kernel-step" id="mechanism-{i+1}"><summary>{E(title)}</summary><p>{E(detail)}</p><div class="source-refs">{link}</div>{snippet(sources,event,spec)}</details>'
    return text+'</section>'
