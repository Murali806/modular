/* CPU checks of educational arithmetic; does not execute Mojo or a GPU. */
const assert=require('node:assert/strict');
const model=require('./gather_gpu_model.js');
for(const [target,grid,block,cap,decodeGrid] of [
  ['H100',1024,256,33792,2],['B200',2048,128,75776,4]
]){
  const s=model.sizing(target,512);
  assert.deepEqual([s.length,s.packed,s.tail,s.grid,s.block,s.cap],
                   [2097152,262144,0,grid,block,cap]);
  assert.equal(model.sizing(target,1).grid,decodeGrid);
  assert.equal(model.sizing(target,512,{width:4}).grid,grid*2);
  assert.equal(model.sizing(target,0).grid,0);
  const trace=model.scenario(target,'prefill');
  assert.deepEqual([trace.index,trace.offset,trace.row,trace.channel],[2576,20608,5,128]);
  assert.equal(trace.attempts.filter(p=>p.valid).length,1);
  assert.equal(trace.blockIndex*block+trace.threadIndex,2576);
  const batch=model.scenario(target,'capped');
  assert.equal(batch.grid,cap);
  assert.equal(batch.attempts.filter(p=>p.valid).length,2);
  assert.equal(batch.row,target==='H100'?16896:18944);
  assert.equal(batch.channel,0);
  const end=model.snapshot(target,'prefill',6),start=model.snapshot(target,'prefill',0);
  assert(end.stored&&end.loaded&&end.idRead&&end.running&&end.queued&&end.built);
  assert(!start.stored&&!start.loaded&&!start.idRead&&!start.running&&!start.queued&&!start.built);
}
assert.equal(model.sizing('H100',1048575).shapeBits,32);
assert.equal(model.sizing('H100',1048576).shapeBits,64);
assert.deepEqual([model.sizing('H100',1,{channels:10}).packed,model.sizing('H100',1,{channels:10}).tail],[1,2]);
assert.equal(model.clcChoice('H100',512,{enabled:true}).route,'grid-stride');
for(const [tokens,route,grid,block] of [[512,'CLC',512,128],[1,'short-work grid-stride',8,64],[0,'no launch',0,128]]){
  const s=model.clcChoice('B200',tokens,{enabled:true});
  assert.deepEqual([s.route,s.grid,s.block],[route,grid,block]);
  assert.equal(s.stride,s.grid*s.block);
}
assert.equal(model.clcChoice('B200',1024,{enabled:true,channels:64}).route,'short-work grid-stride');

// Verify full group coverage independently with a membership set, including
// partial blocks, a deliberately capped teaching grid and multiple outer loops.
for(const [packed,block,grid] of [[1,8,1],[21,4,2],[1003,8,3],[262144,256,1024]]){
  const c={packed,block,grid,stride:block*grid,elemsPerThread:4,width:8,channels:4096};
  const seen=new Set();
  for(let tid=0;tid<c.stride;tid++){
    for(let iteration=0;tid+iteration*c.stride*4<packed;iteration++){
      for(let e=0;e<4;e++){
        const p=model.group(c,tid,e,iteration);
        if(p.valid){assert(!seen.has(p.index),'duplicate output group');seen.add(p.index);}
      }
    }
  }
  assert.equal(seen.size,packed);
}

// Compare grouped callback addressing with ordinary row gather on a tiny
// deterministic matrix. A small grid forces repeated strides independently
// of the large-device defaults; no physical GPU parameters are claimed.
const E=Array.from({length:3},(_,r)=>Array.from({length:12},(_,c)=>100*r+c));
const ids=[2,0,1,2,2,0,1],expected=ids.flatMap(id=>E[id]);
const c={packed:expected.length/4,block:2,grid:2,stride:4,elemsPerThread:4,width:4,channels:12};
const actual=Array(expected.length).fill(undefined);
for(let tid=0;tid<c.stride;tid++)for(let iteration=0;tid+iteration*c.stride*4<c.packed;iteration++)for(let e=0;e<4;e++){
  const p=model.group(c,tid,e,iteration);if(!p.valid)continue;
  for(let lane=0;lane<c.width;lane++)actual[p.offset+lane]=E[ids[p.row]][p.channel+lane];
}
assert.deepEqual(actual,expected);
assert.throws(()=>model.sizing('unknown',1),RangeError);
assert.throws(()=>model.sizing('H100',-1),RangeError);
assert.throws(()=>model.group(model.sizing('H100',1),-1),RangeError);
assert.throws(()=>model.snapshot('H100','prefill',7),RangeError);
console.log('CPU-RUN PASS: launch sizing, CLC alternatives, empty/tail/index-width cases, trace coordinates, exactly-once group coverage, reference row-gather parity, replay state and input guards.');
