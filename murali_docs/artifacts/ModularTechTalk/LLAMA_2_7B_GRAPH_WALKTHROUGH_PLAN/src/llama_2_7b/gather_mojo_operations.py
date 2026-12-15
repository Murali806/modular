"""Original small examples explaining every gather/scatter file registration."""

CALLEES = {
    'mo.gather': ('llama_gather', 'def gather[', 'def _no_prefetch('),
    'mo.gather_nd': ('llama_gather', 'def gather_nd['),
    'mo.gather_sum': ('llama_gather', 'def gather_sum['),
    'index_tensor': ('gather_index_tensor', 'def index_tensor['),
    'advanced_indexing_getitem': ('gather_index_tensor', 'def advanced_indexing_getitem['),
    'mo.scatter_nd': ('llama_gather', 'def scatter_nd['),
    'mo.scatter_nd.skip_oob_indices': ('llama_gather', 'def scatter_nd_generator['),
    'mo.tile': ('gather_tile', 'def tile['),
    'mo.concat': ('llama_concat', 'def fused_concat['),
    'mo.split': ('llama_split', 'def split['),
    'mo.shard_and_stack': ('gather_shard_and_stack', 'def shard_and_stack['),
    'mo.mutable.store.slice': ('llama_slice', 'def copy_to_slice['),
    'mo.scatter_set_constant': ('llama_gather', 'def scatter_set_constant['),
    'mo.apply_packed_bitmask': ('llama_gather', 'def apply_packed_bitmask['),
    'advanced_indexing_setitem_inplace': ('gather_index_tensor', 'def advanced_indexing_setitem_inplace['),
    'advanced_indexing_setitem': ('gather_index_tensor', 'def advanced_indexing_setitem_inplace['),
    'mo.sliced.add.ragged': ('llama_slice', 'def sliced_add['),
}
for suffix in ('add', 'mul', 'min', 'max'):
    CALLEES['mo.scatter_nd.' + suffix] = ('llama_gather', 'def scatter_nd_generator[')
for suffix in ('', '.add', '.mul', '.min', '.max'):
    CALLEES['mo.scatter' + suffix] = ('llama_gather', 'def scatter_elements[')

# Each pair is (why this implementation form, illustrative input/output).
# The registry inventory verifies exact coverage, including intentionally
# non-executable wrappers. Tiny examples here teach general operation semantics;
# the main gather walkthrough retains the actual Llama tensor dimensions.
EXAMPLES = {
    'mo.squeeze_shape': (
        'Edit a short buffer of dimension values so later operations know the reduced rank. '
        'Removing a shape entry is different from copying activation elements.',
        'input shape-vector VALUES [1,512,4096], remove positions [0]\n'
        '    → output VALUES [512,4096]\n'
        'output buffer shape is [2]: it holds TWO integers.'),
    'mo.unsqueeze_shape': (
        'Insert singleton axes where requested, preserving the other dimension values. '
        'Insertion positions refer to the output rank, which already includes the new axes.',
        'input VALUES [512,4096], insert positions [0]\n'
        '    → output VALUES [1,512,4096]\n'
        'output buffer shape [3]; no embedding values have been duplicated.'),
    'mo.broadcast_shape': (
        'Right-align dimension lists so elementwise operations can derive one compatible '
        'output shape without materializing broadcasted data.',
        'shape A [512,1]\nshape B     [4096] → align as [1,4096]\n'
        'compare from the right → [512,4096]\n'
        'a pair such as 3 versus 5 is incompatible when neither dimension is 1.'),
    'mo.gather': (
        'Supply reading and writing callbacks so one coordinate algorithm works with '
        'different layouts and compiler-selected expressions.',
        'E[32000,4096], IDs[512], axis=0\n'
        'IDs[1]=42; E[42,128]=0.5 → X[1,128]=0.5\n'
        'Only the selected source row changes; destination token row stays 1.'),
    'mo.gather_nd': (
        'A tuple can select multiple input axes at once. The wrapper forwards batchDims '
        'and typed views rather than implementing tuple indexing again.',
        'A = [[10,11,12], [20,21,22]]\n'
        'index tuples [[0,2], [1,0]], batchDims=0\n'
        '    → [A[0,2], A[1,0]] → [12,20]'),
    'mo.gather_sum': (
        'Gather several rows and reduce them along the designated indices dimension in one '
        'operation. This is useful for embedding-bag-style sums, not ordinary Llama token lookup. '
        'This wrapper requires int32 indices.',
        'E[32000,4096]; IDs int32 [1,2] with values [[7,42]]\n'
        'output shape [1,4096]\n'
        'channel 128: E[7,128]=0.5 and E[42,128]=-1\n'
        '    → output[0,128] = 0.5 + (-1) = -0.5'),
    'index_tensor': (
        'Carry the number of preserved batch dimensions alongside index tuples. '
        'The numerical helper has target-specific paths; its CPU specialization has '
        'stricter rank/slicing constraints, so a name match is not proof that every indexing case works.',
        'compatible small case: data [[10,11,12],[20,21,22]], batch_dims=0\n'
        'indices [[0,2],[1,0]] → selected values [12,20]\n'
        'CPU helper requires rank(data)>=2, rank(indices)=2,\n'
        'and tuple length + batch_dims == data rank.'),
    'advanced_indexing_getitem': (
        'Accept several integer index tensors and build readers for them. '
        'This supports combinations of indexed axes without embedding a new storage representation '
        'in the coordinate algorithm. This wrapper rejects Boolean index dtype.',
        'A = [[10,11,12],[20,21,22]]\n'
        'row IDs [0,1], column IDs [2,0], start_axis=0\n'
        'paired lookup → [A[0,2],A[1,0]] → [12,20]\n'
        'This is paired indexing, not the Cartesian product of both lists.'),
    'mo.scatter_nd': (
        'Use tuples to select destinations, then apply updates. Unselected values retain '
        'their input meaning. Duplicate destinations need care; assignment does not imply '
        'a deterministic reduction.',
        'input [[1,2],[3,4]]\nindices [[0,1]], updates [9]\n'
        '    → output [[1,9],[3,4]]\n'
        'The tuple addresses where to WRITE, unlike a gather tuple.'),
    'mo.scatter_nd.skip_oob_indices': (
        'Choose a compile-time out-of-bounds policy that skips invalid tuples. '
        'Valid negative indices are normalized before indexing; -1 is not a skip marker.',
        'input [10,20,30], tuples [[5],[-1]], updates [99,7]\n'
        '5 is invalid → skip; -1 is valid → position 2\n'
        '    → output [10,20,7]'),
    'mo.scatter_nd.add': (
        'Multiple updates can address the same destination. Atomic addition avoids losing '
        'one update when work items contend. Floating-point accumulation order may still vary.',
        'input [10,20,30], tuples [[1],[1]], updates [3,4]\n'
        'destination 1 combines: 20 + 3 + 4 = 27\n'
        '    → [10,27,30]'),
    'mo.scatter_nd.mul': (
        'Pass a multiplication reduce_fn into the shared atomic-reduction mechanism. '
        'This reuses destination/index handling while changing the combination rule.',
        'input [10,20,30], tuples [[1],[1]], updates [2,3]\n'
        'destination 1 combines: 20 × 2 × 3 = 120\n'
        '    → [10,120,30]'),
    'mo.scatter_nd.min': (
        'Use a minimum reduce_fn to keep the smallest value at each addressed destination. '
        'The same tuple traversal and atomic-update mechanism can serve several reductions.',
        'input [10,20,30], tuples [[1],[1]], updates [7,12]\n'
        'destination 1 combines: min(20,7,12)=7\n'
        '    → [10,7,30]'),
    'mo.scatter_nd.max': (
        'Use a maximum reduce_fn to keep the largest value at each addressed destination, '
        'without rewriting the tuple/address machinery.',
        'input [10,20,30], tuples [[1],[1]], updates [7,25]\n'
        'destination 1 combines: max(20,7,25)=25\n'
        '    → [10,25,30]'),
    'mo.scatter': (
        'Change only one destination axis; the other coordinates come from the update position. '
        'Axis validation and normalization make the address rule explicit.',
        'input [[10,20,30]], axis=1\nindices [[2,0]], updates [[9,8]]\n'
        'update[0,0]=9 → destination[0,2]\n'
        'update[0,1]=8 → destination[0,0]\n'
        '    → [[8,20,9]]'),
    'mo.scatter.add': (
        'An axis operand supplies the runtime axis; atomic addition combines colliding '
        'element updates instead of overwriting a previously accumulated value.',
        'input [[10,20,30]], axis value 1\nindices [[1,1]], updates [[3,4]]\n'
        '    → [[10,27,30]] because 20+3+4=27'),
    'mo.scatter.mul': (
        'Read the runtime axis and use the local multiplication callback with the shared '
        'atomic reducer. The callback changes the arithmetic, not the indexing rule.',
        'input [[10,20,30]], axis value 1\nindices [[1,1]], updates [[2,3]]\n'
        '    → [[10,120,30]] because 20×2×3=120'),
    'mo.scatter.min': (
        'Keep a minimum across the existing element and updates addressed along the '
        'runtime axis. A reduction callback separates that rule from traversal.',
        'input [[10,20,30]], axis value 1\nindices [[1,1]], updates [[7,12]]\n'
        '    → [[10,7,30]]'),
    'mo.scatter.max': (
        'Keep a maximum across the existing element and updates while reusing '
        'axis normalization and collision-safe update machinery.',
        'input [[10,20,30]], axis value 1\nindices [[1,1]], updates [[7,25]]\n'
        '    → [[10,25,30]]'),
    'mo.broadcast_to': (
        'A dynamic target-shape operand must first be interpreted and checked. '
        'This registration expects the compiler to simplify to mo.static.broadcast_to; '
        'its direct execute intentionally raises.',
        'input shape [1,4096], target-shape values [512,4096]\n'
        'shape callback validates compatible axes\n'
        '    → static-form broadcast operation\n'
        'Do not call this execute expecting a normal data kernel.'),
    'mo.static.broadcast_to': (
        'A zero stride can represent repeated access along an expanded axis without '
        'first replicating the source. Its execute can still materialize through view_copy_impl '
        'if the compiler retains that copy.',
        'source shape [1,4096], output shape [512,4096]\n'
        'view strides [0,1]: view[t,j] reads source[0,j]\n'
        'moving t by 1 changes the source offset by ZERO elements\n'
        'A materialized output, if needed, has 512 distinct destination rows.'),
    'mo.reshape': (
        'The shape operand may include inference/validation work. The compiler is expected '
        'to simplify to mo.static.reshape, optionally using the shape function first. '
        'The dynamic wrapper intentionally raises if its execute is called.',
        'contiguous input shape [2,3], requested shape [3,2]\n'
        'same six elements → validated shape → static-form reshape\n'
        'This step changes geometry, not the order of the six values.'),
    'mo.static.reshape': (
        'Build a compatible reshaped view and pass it to view_copy_impl. '
        'Separating view construction from copying lets the compiler fold/fuse a view '
        'where legal; a surviving execute can still copy values.',
        'row-major storage [1,2,3,4,5,6]\n'
        '[2,3] view: [[1,2,3],[4,5,6]]\n'
        '[3,2] view: [[1,2],[3,4],[5,6]]\n'
        'View construction alone references the same underlying six values.'),
    'mo.transpose': (
        'Permute dimensions and strides together so the view computes correct addresses. '
        'Materialization is a separate operation; swapping only dimension labels would '
        'produce wrong indexing.',
        'A [[1,2,3],[4,5,6]], shape [2,3], strides [3,1]\n'
        'permutation [1,0] → view shape [3,2], strides [1,3]\n'
        'logical values [[1,4],[2,5],[3,6]]\n'
        'view[1,0] offset = 1*1+0*3 = 1 → value 2'),
    'mo.slice': (
        'Express starts, stops and steps as an adjusted view. Pointer offset, shape, '
        'stride and alignment must stay consistent so later loads see the correct elements.',
        'input [10,20,30,40,50,60]\n'
        'start=1, stop=6 (exclusive), step=2\n'
        'view values [20,40,60], shape [3], stride [2]\n'
        'view starts one element past the input base.'),
    'mo.tile': (
        'Repeat values according to the repeats vector. This operation has a numerical '
        'implementation and a shape helper; a repeated logical result is not automatically '
        'just a metadata-only view.',
        'input [[1,2]], repeats [2,2]\n'
        'output shape [2,4]\n'
        'output [[1,2,1,2], [1,2,1,2]]'),
    'mo.concat': (
        'Use a variadic group of input readers plus one output epilogue. '
        'The implementation chooses which input supplies each output segment. '
        'The source explicitly copy-captures wrappers for device-safe access.',
        'A shape [1,2] = [[1,2]], B shape [1,3] = [[3,4,5]], axis=1\n'
        'output [1,5] = [[1,2,3,4,5]]\n'
        'output column 3 reads B column 1.'),
    'mo.split': (
        'A fixed-size tuple of output tensor views describes several destinations. '
        'The wrapper normalizes the axis and exposes dynamic layouts consistently to the '
        'numerical split helper. It does not allocate each payload just by making that tuple.',
        'input [[1,2,3,4,5]], axis=1, output sizes [2,3]\n'
        'output 0 [[1,2]], shape [1,2]\n'
        'output 1 [[3,4,5]], shape [1,3]\n'
        'Output shapes carry the partition sizes into the numerical call.'),
    'split_ith_output_shape': (
        'Compute the geometry of one split result so the compiler can prepare its '
        'destination. Validate the requested result number and total split sizes. '
        'The direct execute is deliberately not a data kernel.',
        'input shape [1,5], axis=1, split sizes [2,3], output_index=1\n'
        'sum(sizes)=5 → valid; choose second partition\n'
        '    → returned shape [1,3], not values [3,4,5]'),
    'mo.shard_and_stack': (
        'Shard each same-shaped input across output devices and introduce a leading '
        'axis for the input group. DeviceContextArray supplies the relevant contexts. '
        'The numerical implementation validates shapes and chooses its placement/copy path.',
        'input A=[0,1,2,3], input B=[10,11,12,13], split axis 0\n'
        'two output devices, each gets half of each input\n'
        'device 0 output [[0,1],[10,11]], shape [2,2]\n'
        'device 1 output [[2,3],[12,13]], shape [2,2]\n'
        'This is package capability, not a claim that this embedding uses tensor parallelism.'),
    'mo.mutable.store': (
        'Declare a store effect while its elementwise value transformation is identity. '
        'The compiler supplies the mutable-store path; direct execute intentionally raises.',
        'incoming numerical value 7 → elementwise(7) returns 7\n'
        'the store effect writes that value to its destination buffer\n'
        'Returning the same number does not imply the operation has no memory effect.'),
    'mo.mutable.store.slice': (
        'Write only the selected destination slice. Mutation needs access to the existing '
        'buffer; the slice input and start/stop/step tensors describe what to copy and where.',
        'destination [0,0,0,0], input slice [7,8]\n'
        'start=1, stop=3, step=1 → destination becomes [0,7,8,0]\n'
        'The other destination elements stay in their original positions.'),
    'mo.scatter_set_constant': (
        'All selected locations get one shared fill value, so an updates tensor is '
        'unnecessary. Each indices row is a (row,column) pair into rank-2 mutable data.',
        'data initially [[0,0,0],[0,0,0]]\n'
        'indices [[0,2],[1,0]], fill=5\n'
        '    → [[0,0,5],[5,0,0]]\n'
        'indices must have exactly two columns.'),
    'mo.apply_packed_bitmask': (
        'Keep 32 permission bits per int32 word and apply them while writing logits. '
        'This avoids materializing a full Boolean mask. The numerical kernel also '
        'preserves a model-excluded -infinity value even if the grammar rejects it.',
        'logits shape [1,32000]; mask shape [1,1000] because 32000/32=1000\n'
        'token v=42 → mask word 42//32=1, bit 42%32=10\n'
        'bit=1 → retain logit; bit=0 → fill_value\n'
        'exception: an existing -infinity stays -infinity.'),
    'advanced_indexing_setitem_inplace': (
        'Build index/update callbacks and mutate the specified locations of the existing '
        'input. Callers must account for that mutation; this is not a promise of an independent copy.',
        'A [[1,2],[3,4]], row IDs [0,1], column IDs [1,0], updates [9,8]\n'
        'paired destinations (0,1) and (1,0)\n'
        '    → same A storage now logically [[1,9],[8,4]]'),
    'advanced_indexing_setitem': (
        'First copy the input into the output, then reuse the in-place updater on that '
        'output. The explicit copy preserves the unselected values and the original input.',
        'A [[1,2],[3,4]] → copy to new result\n'
        'update result at (0,1)=9 and (1,0)=8\n'
        'A remains [[1,2],[3,4]]; result becomes [[1,9],[8,4]]'),
    'mo.sliced.add.ragged': (
        'Use the int64 boundary value lora_end_idx[0] to add only the LoRA-enabled '
        'prefix of rows. The remaining rows copy a unchanged; the wrapper forwards typed '
        'rank-2 views instead of duplicating that branch logic.',
        'a shape [512,4096], compatible b, lora_end_idx VALUES [128]\n'
        'rows   0..127: c[row,col] = a[row,col] + b[row,col]\n'
        'rows 128..511: c[row,col] = a[row,col]\n'
        'at an active position a=2,b=3 → c=5; at an inactive position a=2 → c=2'),
}
