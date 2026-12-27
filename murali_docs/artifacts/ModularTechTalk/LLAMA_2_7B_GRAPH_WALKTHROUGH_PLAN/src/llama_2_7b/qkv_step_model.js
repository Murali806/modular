/* Deterministic teaching states. Real arithmetic; source-derived geometry. */
(function (root) {
  'use strict';
  const M = typeof module !== 'undefined' && module.exports ? require('./qkv_projection_model.js') : root.QKVProjection;
  const fmt = value => Number(value).toLocaleString('en-US', {maximumFractionDigits:4});
  const stagingFrames = [0,1,2,3,4,5,7,10,11,14];
  const counts = [0,6,5,10,513,7,7,5,5,7];
  const clamp = (value,max) => Math.max(0,Math.min(max,Math.trunc(Number(value)||0)));
  const scalar = count => M.prefix(5,130,count,'sparse');
  function frame(player,index,options={}) {
    const step = clamp(player,9), i = clamp(index,(counts[step]||1)-1);
    const f = {step,index:i,count:counts[step],source:'mma',highlight:[],title:'',description:'',math:'',note:'',watches:{},data:{}};
    function set(title,description,source,highlight,math) {
      Object.assign(f,{title,description,source,highlight,math});
    }
    if(step===1) {
      const titles=['Start with the output rectangle','Cut the columns into groups of 128','Cut the rows into groups of 128','Put four warp tiles inside each block tile','Give each warp 32 threads','Submit this grid and this block size'];
      const descriptions=[
        '512 token rows. Each row has 4096 Q, 4096 K and 4096 V features. The chosen block tile is 128 × 128 output values.',
        '12288 ÷ 128 = 96 column tiles. The first 32 belong to Q, the next 32 to K, and the last 32 to V.',
        '512 ÷ 128 = 4 row tiles. Every crossing of a row tile and a column tile is one block’s output rectangle.',
        'A 128 × 128 block tile contains a 2 × 2 arrangement of 64 × 64 warp tiles. All four warps share the block’s input staging.',
        '4 warps × 32 threads = 128 threads. block_dim counts threads; 128 × 128 is the output tile size.',
        'The host passes grid_dim=(96,4,1) and block_dim=(128,1,1). The GPU schedules these 384 blocks on available SMs.'
      ];
      const maths=['C[512,12288] = A[512,4096] × Wstack[12288,4096]ᵀ','grid.x = ceil(12288 / 128) = 96','grid.y = ceil(512 / 128) = 4; blocks = 96 × 4 = 384','warps/block = (128 / 64) × (128 / 64) × 1 = 4','block_dim = (4 × 32, 1, 1) = (128,1,1)','384 blocks × 128 threads = 49,152 launched threads'];
      set(titles[i],descriptions[i],i<3?'grid':i<5?'step-threads':'step-enqueue',
          i<3?[i===2?'uceildiv(m':'uceildiv(n']:i<5?['num_warps_m()','num_warps_n()','WARP_SIZE','return self.block_tile_shape']:['grid_dim=','block_dim='],maths[i]);
      f.watches={'grid.x':i>=1?96:'?', 'grid.y':i>=2?4:'?', 'grid.z':1, 'warps/block':i>=3?4:'?', 'threads/block':i>=4?128:'?'};
      f.note='The 112 MiB total is A + W + C in global memory. This block stages 64 KiB of inputs in shared memory. One thread holds many output accumulators.';
      f.data={phase:i,rows:4,columns:96,blocks:384,threads:128};
    } else if(step===2) {
      const titles=['Choose Q[5,130]','Find its logical block','Find its warp','Find the accumulator owner','See the other values held by this lane'];
      const desc=[
        'Follow token row 5 and Q feature 130. We will keep this coordinate through loading, accumulation and the store.',
        'Row 5 is in row tile 0. Column 130 is in column tile 1. The block owns C[0:128,128:256]. Coordinates here are (row tile, column tile).',
        'Inside that block the coordinate is (5,2). Both are below 64, so it belongs to warp 0’s upper-left 64 × 64 region.',
        'For this first 16 × 8 MMA fragment, lane 21 holds the accumulator at local (5,2). All 32 lanes cooperate in the MMA.',
        'Lane 21 holds four values in this fragment, and 32 fragments across the warp tile: 4 × 32 = 128 accumulator values. These are values, not a measured register-allocation count.'
      ];
      set(titles[i],desc[i],i<3?'warp-map':i===3?'step-lane':'accumulators',
          i<2?['var block_m','var block_n']:i===2?['var warp_y']:i===3?['lane // 4','(lane % 4)']:['c_reg_tile','row_major','fill(0)'],
          ['C[5,130] = Q[token 5, feature 130]','block_m = floor(5/128)=0; block_n = floor(130/128)=1','warp_y=0, warp_x=0 → warp_id=0×2+0=0','lane=21: row=21//4=5; col=128+(21%4)×2=130','lane 21 → (5,130), (5,131), (13,130), (13,131)'][i]);
      f.watches={'block (m,n)':'(0,1)','local (row,col)':'(5,2)','warp':0,'owner lane':i>=3?21:'?','values/thread':i===4?128:'?'};
      f.note='Block remapping may change which raw block_idx reaches this tile. The logical output coordinates stay the same.';
      f.data={phase:i,lane:21,coords:[[5,130],[5,131],[13,130],[13,131]]};
    } else if(step===3) {
      const s=M.snapshot({step:stagingFrames[i]});
      const titles=['Reserve four shared slot pairs','Issue copies for chunk 0','Issue copies for chunk 1','Issue copies for chunk 2','Wait before using chunk 0','Read ready operands into warp fragments','Prefetch chunk 3 while computing chunk 0','Keep the sums; chunk 0 is consumed','Wait before using chunk 1','Reuse slot 0 for chunk 4'];
      const desc=[
        'One block shares one A ring and one W ring. A logical slot pair holds 8 KiB from A and 8 KiB from Wstack. All threads use these shared buffers.',
        'Copy A rows 0–127 and Wstack rows 128–255, with k=0–31. Issuing a copy does not mean it has finished.',
        'Copy the same A/W rows with k=32–63 into slot pair 1. Chunk 0 remains in slot pair 0.',
        'Copy k=64–95 into slot pair 2. Four pipeline slots allow three initial prefetches and room to continue the pipeline.',
        'async_copy_wait_group waits for the required older group. barrier then makes the block agree before reading. Later groups may still be outstanding.',
        'Load the ready chunk’s operands into the lanes’ register fragments. These fragments feed the warp’s matrix instruction in step 4.',
        'Slot pair 3 receives k=96–127. The diagram separates this overlapping copy from calculation so both are visible.',
        'Step 4 has added both 16-feature contributions from chunk 0. The accumulators survive. The old input slot can be reused after its readers finish.',
        'The next required chunk is 1. Wait and synchronize before its shared data are used.',
        'Chunk 4 covers k=128–159 and maps to 4 mod 4 = slot 0. Chunk 0’s values have already been consumed; its accumulated contribution is retained.'
      ];
      const source=i===0?'step-shared':i===5?'step-load':i===6||i===9?'step-refill':i===7||i===8?'step-advance':'step-prefetch';
      set(titles[i],desc[i],source,
          i===0?['external_memory','address_space=.SHARED','a_smem_size']:i===4||i===8?['async_copy_wait_group','barrier()']:i===5?['mma_op.load_a','_load_b_frags']:i===7?['barrier()']:['stage in range','_copy_tile_to_sram','prefetch_tile_id','async_copy_commit_group'],
          i===0?'4 × (128×32 + 128×32) × 2 bytes = 65,536 bytes = 64 KiB':`chunk ${s.sharedChunk}: A[0:128,${s.sharedChunk*32}:${s.sharedChunk*32+32}] × Wstack[128:256,${s.sharedChunk*32}:${s.sharedChunk*32+32}]ᵀ`);
      f.watches={'chunk shown':s.sharedChunk,'slot pair':s.sharedSlot,'k range':`${s.sharedChunk*32}–${s.sharedChunk*32+31}`,'bytes/pair':'16 KiB','shared/block':'64 KiB'};
      f.note='Each pair represents matching A and W slots. Physically the A ring is followed by the W ring; the four logical pairs are not four interleaved allocations.';
      f.data={...s,phase:i};
    } else if(step===4) {
      const chunk=i===0?0:Math.floor((i-1)/4), sub=i===0?0:(i-1)%4;
      const half=Math.floor(sub/2), computing=i>0&&sub%2===1;
      const s=M.snapshot({step:i===0?0:M.starts[chunk]+1+(half?3:0)+(computing?1:0)});
      const k0=chunk*32+half*16;
      set(i===0?'Start the output accumulators at zero':`Chunk ${chunk} of 127 · ${computing?'add':'load'} k=${k0}–${k0+15}`,
          i===0?'Each thread keeps 32 fragments × 4 FP32 values. The same accumulators remain live across all 128 input chunks.':
          computing?'All 32 lanes cooperate. The source loops over 4 × 8 MMA output fragments to update the warp’s 64 × 64 tile. We zoom into Q[5,130].':
          'Read the next 16-feature operand fragments from ready shared data. Loading operands leaves the accumulated sum unchanged.',
          i===0?'accumulators':computing?(half?'step-mma-loop':'mma'):chunk===0&&half===0?'step-load':'step-runtime-load',
          i===0?['c_reg_tile','fill(0)']:computing?['mma_op.mma','c.vectorize','comptime for m_mma','comptime for n_mma','var accum','mma(','c_frag.store']:['mma_op.load_a','_load_b_frags'],
          i===0?'acc = 0':computing?`acc = ${fmt(s.previous)} + ${fmt(s.halfSum)} = ${fmt(s.acc)}`:`acc stays ${fmt(s.acc)}; next 16 products sum to ${fmt(s.halfSum)}`);
      f.watches={'chunk':chunk,'K completed':s.completedK,'K half':i===0?'—':`${half+1}/2`,'contribution':i===0?0:s.halfSum,'acc Q[5,130]':s.acc};
      f.note='Synthetic BF16 inputs: chunk sums repeat 60, 120, 180. Finish K evaluates all remaining chunks: FP32 15,300. Output storage comes in step 6.';
      f.data={...s,phase:i===0?'zero':computing?'mma':'load',chunk,half,computing,k0};
    } else if(step===5) {
      const count=Math.min(i,4), k=Math.max(0,Math.min(i-1,3));
      const values=M.operands(5,130,k,'sparse');
      set(['Start with zero','Product for k=0','Add the product for k=1','Add the negative product for k=2','Add the product for k=3','Include the remaining 4092 products','Locate the head and channel'][i],
          i===0?'Use the page’s small, synthetic example: A begins [1,2,3,4], and this W row begins [0.5,1,−1,2]. All later products are zero.':
          i<5?`Teaching expansion: ${values.a} × ${values.w} = ${values.a*values.w}. Add this product to the same output value. The actual source performs a collective MMA, not a scalar loop for this animation frame.`:
          i===5?'Products for k=4…4095 are all zero. They are still part of the mathematical dot product. The complete pre-RoPE value is 7.5.':
          'Feature 130 belongs to head 1, channel 2 when the Q tensor is viewed as 32 heads of 128 channels. RoPE has not changed this value yet.',
          i===6?'step-lane':'step-mma-loop',i===6?['lane // 4','(lane % 4)']:['var accum','mma(','c_frag.store'],
          i===0?'acc = 0':i<5?`${fmt(scalar(count-1))} + (${values.a} × ${values.w}) = ${fmt(scalar(count))}`:i===5?'0.5 + 2 − 3 + 8 + 0 = 7.5':'Q[5,130] ↔ Q[5,1,2]; 130 = 1×128 + 2');
      f.watches={'k':i===0?'—':i<5?k:'4…4095','acc':scalar(count),'complete dot product':i>=5?'7.5':'pending','owner lane':21};
      f.note='The four scalar additions explain the dot product. One MMA collectively computes many such values; these are not four separate GPU launches or scalar source iterations.';
      f.data={phase:i,k,count,acc:scalar(count),previous:scalar(Math.max(0,count-1)),operands:values};
    } else if(step===6) {
      const fixture=options.fixture==='dense'?'dense':'sparse', final=M.prefix(5,130,4096,fixture), rounded=M.bf16(final);
      set(['The FP32 sum is still private','Cast into shared output staging','Wait for the block’s staging writes','Choose the wider store layout','Regroup eight adjacent BF16 values','Issue the vector store','The output value is stored'][i],
          [
            `Lane 21 holds ${fmt(final)} for Q[5,130]. Global C has not been written by this step yet.`,
            `copy_local_to_shared converts FP32 ${fmt(final)} to BF16 ${fmt(rounded)} and rearranges fragments in shared memory. This reuses input staging storage.`,
            'barrier makes the staging writes visible before other lanes read them for output. The accumulator owner and the storing lane can differ.',
            'A 128-bit write holds eight BF16 values. The warp uses eight lane positions across columns and four across rows.',
            'Lane 8 reads the group C[5,128:136] from staging. Q[5,130] is the third value in that group.',
            'copy_sram_to_dram writes the eight-value group to global C. Other lanes write their assigned groups.',
            `C[5,130] now contains ${fmt(rounded)}. The later consumer can read it once its execution dependency is satisfied.`
          ][i],i<=2?'stage-output':i===3?'step-store-layout':'store',
          i<2?['copy_local_to_shared','accum_smem_warp_tile','c_reg_tile']:i===2?['barrier()']:i===3?['thread_rows','thread_cols','warp_layout']:['if c_tile_in_range','copy_sram_to_dram','c_gmem_warp_tile'],
          i<=2?`FP32 ${fmt(final)} → BF16 ${fmt(rounded)}`:i===3?'thread_cols = 64/8 = 8; thread_rows = 32×8/64 = 4':`lane 8: col=128+(8%8)×8=128; row=8//8+4×1=5`);
      f.watches={'FP32 sum':final,'BF16 staged':i>=1?rounded:'pending','accumulator lane':21,'store lane':8,'global C[5,130]':i===6?rounded:'pending'};
      f.note=fixture==='dense'?'This fixture makes rounding visible: 15,300 is nearest to BF16 15,296. No other lane’s output is added to this one.':'7.5 is exactly representable in BF16. Staging changes who stores the value; it does not add independent output elements together.';
      f.data={phase:i,fixture,final,rounded,stored:i===6};
    } else if(step===7) {
      const rows=[1,512,513].includes(Number(options.rows))?Number(options.rows):513;
      const rowTiles=Math.ceil(rows/128), start=(rowTiles-1)*128, valid=rows-start;
      set(['Check the number of row tiles','Bound the input rows','Check the output warp’s range','Store only valid output rows','Keep exactly the requested output shape'][i],
          [
            `${rows} output rows need ${rowTiles} row tile${rowTiles===1?'':'s'} if this 128-row tile is used. Inspect the last tile.`,
            `The last block begins at row ${start}. Only ${valid} of its 128 row positions refer to valid A rows. The input iterator carries that row bound.`,
            'Each warp checks whether its whole output region fits. A partial warp tile takes the bounded store path.',
            valid===128?'All four warp tiles fit. They can use the full-tile copy.':'The partial warp stores only the rows left. Warps starting beyond M have zero valid rows and must not write outside C.',
            `C has exactly [${rows},12288] values. Each valid value still sums all 4096 input-feature products.`
          ][i],i===0?'grid':i===1?'step-input-bounds':i===2?'step-output-bounds':'store',
          i===0?['uceildiv(m']:i===1?['a_row0','num_valid_rows=M - a_row0']:i===2?['warp_row','c_tile_in_range']:valid===128?['if c_tile_in_range','copy_sram_to_dram[thread_layout']:['masked=True','dst_num_valid_rows'],
          i<2?`ceil(${rows}/128)=${rowTiles}; last start=${start}; valid=${rows}−${start}=${valid}`:`valid rows for warp 0 = max(0, min(64, ${rows} − ${start})) = ${Math.min(64,valid)}`);
      f.watches={'M':rows,'last block start':start,'valid rows/block':valid,'masked rows/block':128-valid,'products/output':4096};
      f.note=rows===1?'Decode bounds illustration only: the dispatcher can select a different small-M/GEMV kernel. This picture does not claim a measured decode launch.':'The same row bounds protect input loads and output stores. N=12288 and K=4096 divide this example’s tile sizes exactly.';
      f.data={phase:i,rows,rowTiles,start,valid,stored:i===4};
    } else if(step===8) {
      const mode=['ordinary','warp','grid'].includes(options.mode)?options.mode:'grid';
      const precision=options.precision==='fp32'?'fp32':'bf16';
      const partitions=mode==='grid'?4:mode==='warp'?2:1;
      const partials=Array.from({length:partitions},(_,p)=>{
        const start=p*4096/partitions,end=(p+1)*4096/partitions;
        const sum=M.prefix(5,130,end)-M.prefix(5,130,start);
        return {start,end,sum,stored:mode==='grid'&&precision==='bf16'?M.bf16(sum):sum};
      });
      const reduced=partials.reduce((sum,p)=>Math.fround(sum+p.stored),0);
      const titles=mode==='grid'?['Split K among four blocks for this output tile','Compute four independent partial tiles','Write each partial to its own workspace slab','Launch the reduction over the workspace','Write one completed output tile']:
        mode==='warp'?['Split K among two warp groups in one block','Compute two partial tiles inside this block','Share the partials inside the block','Add matching partials; keep group 0','Write the completed output tile']:
        ['One block owns this output tile','Loop over all 128 K chunks','Keep the same accumulators','No split-K reduction is needed','Write the completed output tile'];
      const descriptions=mode==='grid'?[
        'Four blocks work on the same output coordinates, using different 1024-feature K ranges. Across the whole output, grid.z becomes 4.',
        'Each block computes a full partial output tile for its own K range. All four partials refer to the SAME C coordinates.',
        `The workspace is [4,512,12288]. In this selection its elements are ${precision.toUpperCase()}; the type is chosen by the source’s reduction-scheme define.`,
        'A later reduction adds the four workspace values for each output coordinate. Unlike independent Q/K/V outputs, these partials must be added.',
        'The reduction writes the final C. The original ordinary walkthrough uses no workspace or extra reduction launch.'
      ]:mode==='warp'?[
        'This alternative has two K groups, each with four spatial warps: eight warps and 256 threads in the block. The grid still has one block per output tile.',
        'Group 0 covers k=0–2047; group 1 covers k=2048–4095. Both compute partials for the same output tile.',
        'warp_split_k_reduction moves partials through shared memory inside this block, with barriers.',
        'Matching partials are added. Extra K groups return; group 0 continues to the output store.',
        'There is one final result per C coordinate. This in-block reduction does not use the separate grid-split workspace.'
      ]:[
        'Keep the walkthrough’s ordinary setup: one K partition, four warps and 128 threads in the block.',
        'Each new K chunk contributes to the same FP32 accumulators.',
        'At the end of the K loop each accumulator already contains all 4096 products for its own output.',
        'The one-K-partition case bypasses both partition reduction paths.',
        'Cast and store this block’s own output values. Independent output values are never summed together.'
      ];
      const source=mode==='grid'?['step-workspace','step-split-launch','step-split-dtype','step-split-reduce','step-split-reduce'][i]:mode==='warp'?['k-count','mma','step-warp-reduce','step-warp-reduce','store'][i]:['k-count','mma','mma','step-warp-reduce','store'][i];
      set(titles[i],descriptions[i],source,
          mode==='grid'?[['num_k_partitions > 1','enqueue_create_buffer','row_major'],['enqueue_function','tensor_work_space','grid_dim'],['split_k_reduction_scheme','OUTPUT_PRECISION','split_k_reduction_type'],['_split_k_reduce_impl','tensor_work_space'],['_split_k_reduce_impl','tensor_work_space']][i]:
          i===0?['num_warp_k_partitions']:i<3&&mode==='ordinary'||i===1?['mma_op.mma']:i<4?['num_warp_k_partitions > 1','warp_split_k_reduction','return']:['copy_sram_to_dram'],
          i===0?`K=${4096} ÷ ${partitions} = ${4096/partitions} features/partition`:
          `${partials.map(p=>fmt(i>=2?p.stored:p.sum)).join(' + ')} = ${fmt(i>=2?reduced:15300)}${i===4?` → BF16 ${fmt(M.bf16(reduced))}`:''}`);
      f.watches={'K partitions':partitions,'threads/block':mode==='warp'?256:128,'grid.z':mode==='grid'?4:1,'workspace':mode==='grid'?precision.toUpperCase():'none','final BF16':i===4?M.bf16(reduced):'pending'};
      f.note=mode==='grid'?'BF16 workspace rounds each partial before the later sum; FP32 workspace retains these example partials. The complete source default is define 2 (output precision).':mode==='warp'?'Two K groups are an alternative configuration. Each group has four warps covering the same 128 × 128 output tile.':'Q, K and V occupy different output columns. Summing K partitions is a different operation from joining Q/K/V columns.';
      f.data={phase:i,mode,precision,partitions,partials,reduced,final:M.bf16(reduced)};
    } else if(step===9) {
      set(['Python records the producer and consumer','The host submits the compiled GEMM','The GPU performs loading and accumulation','The GPU writes the QKV output','The dependency permits the next reader','RoPE and cache placement use the completed QKV','Attention reads Q and the layer’s K/V cache'][i],
          [
            'During tracing, qkv = self.qkv_proj(x) creates a symbolic QKV result. The later Python call records how this result feeds RoPE and the cache.',
            'At runtime the host enqueues GEMM with device inputs and output storage. Submission can return before all GPU stores finish.',
            'The blocks perform steps 1–6: shared copies, waits, matrix instructions and output staging.',
            'The output C is [512,12288]. Its three column ranges hold Q, K and V. They are three distinct projections.',
            'The compiled execution respects the producer-to-consumer dependency. The qkv=qkv operand below records that data edge during tracing.',
            'Q and K receive position-dependent rotation. K and V go to the layer’s KV cache. Token offsets, frequencies and cache metadata guide this operation.',
            'The returned Q is viewed as [512,32,128]. Attention uses this Q and the corresponding K/V entries. The earlier 7.5 value was before RoPE.'
          ][i],['step-qkv','step-enqueue','mma','store','rope','rope','step-attention'][i],
          [['qkv = self.qkv_proj'],['enqueue_function','grid_dim','block_dim'],['mma_op.mma'],['copy_sram_to_dram'],['xq = rope_split_store_ragged','qkv=qkv'],['input_row_offsets=','freqs_cis=','kv_collection=','layer_idx='],['input=xq','kv_collection=']][i],
          i<3?'X[512,4096] × Wstack[12288,4096]ᵀ → C[512,12288]':i<5?'Q = C[:,0:4096]; K = C[:,4096:8192]; V = C[:,8192:12288]':'Q → RoPE → attention; K → RoPE → cache; V → cache');
      f.watches={'phase':i===0?'trace':'runtime','host submitted':i>=1?'yes':'no','GEMM output ready':i>=3?'yes':'no','consumer may read':i>=4?'yes':'wait','cache updated':i===6?'yes':'pending'};
      f.note=i>=4?'This Python source declares the graph handoff. The compiled execution performs it; Python is not reading every Q/K/V element.':'The teaching frames show dependency order. They do not show elapsed GPU time or imply that host submission waits for the result.';
      f.data={phase:i,ready:i>=3,consumer:i>=4,cache:i===6};
    }
    return f;
  }
  const api={frame,counts,stagingFrames,fmt};
  if(typeof module!=='undefined'&&module.exports) module.exports=api;
  else root.QKVStepModel=api;
})(globalThis);
