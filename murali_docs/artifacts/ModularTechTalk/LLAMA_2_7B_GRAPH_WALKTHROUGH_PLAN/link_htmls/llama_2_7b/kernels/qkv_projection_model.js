/* Source-derived GEMM geometry; CPU teaching arithmetic, not GPU timing. */
(function (root) {
  'use strict';
  const config = Object.freeze({
    M:512, N:12288, K:4096, BM:128, BN:128, BK:32,
    WM:64, WN:64, MMA_M:16, MMA_N:8, MMA_K:16,
    stages:4, threads:128, warps:4, chunks:128,
    grid:[96,4,1], block:[128,1,1], sharedBytes:65536
  });
  const events = [], starts = [];
  const slots = Array.from({length:4}, () => ({chunk:null, state:'empty'}));
  let completedK = 0;
  function add(phase, chunk, extra = {}) {
    events.push(Object.freeze({
      phase, chunk, completedK, ...extra,
      slots:slots.map(slot => Object.freeze({...slot}))
    }));
  }
  add('plan', 0);
  for (let chunk=0; chunk<3; chunk++) {
    slots[chunk] = {chunk, state:'issued'};
    add('prefetch', 0, {copyChunk:chunk, initial:true});
  }
  for (let chunk=0; chunk<128; chunk++) {
    starts.push(events.length);
    slots[chunk%4] = {chunk, state:'ready'};
    add('wait', chunk);
    add('fragments', chunk, {half:0});
    completedK = chunk*32+16;
    add('mma', chunk, {half:0});
    const future = chunk+3;
    if (future<128) {
      slots[future%4] = {chunk:future, state:'issued'};
      add('prefetch', chunk, {copyChunk:future, initial:false});
    } else {
      add('drain', chunk);
    }
    add('fragments', chunk, {half:1});
    completedK = chunk*32+32;
    add('mma', chunk, {half:1});
    slots[chunk%4] = {chunk, state:'consumed'};
    add('keep', chunk);
  }
  const castStep = events.length;
  add('cast', 127);
  add('regroup', 127);
  add('store', 127);
  add('consumer', 127);

  const clamp = (value, max) => Math.max(0, Math.min(max, Math.trunc(Number(value)||0)));
  function operands(row, column, k, fixture='dense') {
    if (fixture==='sparse') {
      return {a:k<4?k+1:0, w:k<4?[0.5,1,-1,2][k]:0};
    }
    return {
      a:(row%4+1)*(k%4+1),
      w:(column%4+1)*(Math.floor(column/4096)+1)*(Math.floor(k/32)%3+1)/8
    };
  }
  function prefix(row, column, count, fixture='dense') {
    count = clamp(count, 4096);
    if (fixture==='sparse') return [0,0.5,2.5,-0.5,7.5][Math.min(count,4)];
    const chunks = Math.floor(count/32), tail = count%32;
    const remaining = chunks%3;
    const cycleSum = Math.floor(chunks/3)*6+remaining*(remaining+1)/2;
    const tailRemaining = tail%4;
    const tailSum = Math.floor(tail/4)*10+tailRemaining*(tailRemaining+1)/2;
    const factor = (row%4+1)*(column%4+1)*(Math.floor(column/4096)+1);
    return factor*(cycleSum*10+(chunks%3+1)*tailSum/8);
  }
  // Round a finite FP32 value to BF16, round-to-nearest, ties-to-even.
  const bits = new DataView(new ArrayBuffer(4));
  function bf16(value) {
    bits.setFloat32(0,value,false);
    let word = bits.getUint32(0,false);
    word = (word+0x7fff+((word>>>16)&1))>>>0;
    bits.setUint32(0,word&0xffff0000,false);
    return bits.getFloat32(0,false);
  }
  function snapshot(options={}) {
    const rowTile = clamp(options.rowTile,3);
    const columnTile = options.columnTile===undefined?1:clamp(options.columnTile,95);
    const warp = clamp(options.warp,3);
    const step = clamp(options.step,events.length-1);
    const fixture = options.fixture==='sparse'?'sparse':'dense';
    const event = events[step];
    const row0 = rowTile*128, column0 = columnTile*128;
    const warpRow = row0+Math.floor(warp/2)*64;
    const warpColumn = column0+warp%2*64;
    // Track the first accumulator in lane 21's first m16n8 fragment.
    const row = warpRow+5, column = warpColumn+2;
    const projection = ['Q','K','V'][Math.floor(column/4096)];
    const feature = column%4096;
    const chunk = event.chunk;
    const half = event.half===undefined?(event.completedK>chunk*32+16?1:0):event.half;
    const kStart = chunk*32+half*16;
    const acc = prefix(row,column,event.completedK,fixture);
    const halfSum = prefix(row,column,kStart+16,fixture)-prefix(row,column,kStart,fixture);
    const carried = prefix(row,column,chunk*32,fixture);
    const final = prefix(row,column,4096,fixture);
    const copyChunk = event.copyChunk===undefined?null:event.copyChunk;
    const sharedChunk = copyChunk===null?chunk:copyChunk;
    const sampleStart = sharedChunk*32+(copyChunk===null?half*16:0);
    const products = Array.from({length:16},(_,i) => {
      const k = kStart+i, {a,w} = operands(row,column,k,fixture);
      return {k,a,w,product:a*w};
    });
    const peers = Array.from({length:4},(_,i) => {
      const m = warpRow+5+(i>=2?8:0), n = warpColumn+2+i%2;
      return {row:m,column:n,value:prefix(m,n,event.completedK,fixture)};
    });
    return {
      ...event, step, fixture, rowTile, columnTile, warp, row0, column0,
      warpRow, warpColumn, row, column, projection, feature, kStart,
      block:rowTile*96+columnTile, ownerThread:warp*32+21, storeThread:warp*32+8,
      acc, carried, halfSum, final, rounded:bf16(final), products, peers,
      previous:event.phase==='mma'?acc-halfSum:acc,
      chunkSum:prefix(row,column,(chunk+1)*32,fixture)-carried,
      copyChunk, sharedChunk, sampleStart, sharedSlot:sharedChunk%4,
      stored:event.phase==='store'||event.phase==='consumer',
      sample:Array.from({length:4},(_,i) => {
        const k=sampleStart+i;
        return {k,...operands(row,column,k,fixture)};
      })
    };
  }
  const api = {config,events,starts,castStep,operands,prefix,bf16,snapshot};
  if (typeof module!=='undefined' && module.exports) module.exports=api;
  else root.QKVProjection=api;
})(globalThis);
