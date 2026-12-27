/* CPU teaching model. Copy rows are an illustrative issue sequence, not GPU timing. */
(function (root) {
  'use strict';
  const M = typeof module !== 'undefined' && module.exports ?
    require('./puzzle_16_manual_tiling_model.js') : root.Puzzle16Math;
  const matrix = fn => Array.from({length:3}, (_, r) => Array.from({length:3}, (_, c) => fn(r,c)));
  const events = [{phase:'init', tile:0, stage:0, lines:[204,205]}];
  for (let tile=0; tile<3; tile++) {
    for (const which of ['a','b']) for (let copyRow=0; copyRow<3; copyRow++) {
      events.push({phase:'load', tile, which, copyRow, stage:which==='a'?1:2,
        lines:which==='a'?[217,218,219]:[220,221,222]});
    }
    events.push({phase:'wait',tile,stage:3,lines:[225]});
    events.push({phase:'ready',tile,stage:4,lines:[226]});
    for (let k=0; k<3; k++) events.push({phase:'compute',tile,k,stage:5,lines:[229,230]});
    events.push({phase:'combine',tile,stage:6,lines:[232]});
  }
  events.push({phase:'store',tile:2,stage:7,lines:[235,236]});

  function snapshot(block, step, completedBlocks=[], worker=0) {
    block=Math.max(0,Math.min(8,Math.trunc(block)));
    step=Math.max(0,Math.min(events.length-1,Math.trunc(step)));
    worker=Math.max(0,Math.min(8,Math.trunc(worker)));
    const event=events[step], {phase,tile,k=-1,which=null,copyRow=-1}=event;
    const blockRow=Math.floor(block/3), blockCol=block%3;
    const row0=blockRow*3, col0=blockCol*3, localRow=Math.floor(worker/3), localCol=worker%3;
    const row=row0+localRow, col=col0+localCol;
    const completedK=phase==='init'?0:phase==='store'?9:
      tile*3+(phase==='compute'?k+1:phase==='combine'?3:0);
    const accumulators=matrix((r,c)=>M.dot(row0+r,col0+c,0,completedK));
    const previous=matrix((r,c)=>M.dot(row0+r,col0+c,0,completedK-(phase==='compute'?1:0)));
    const partials=Array.from({length:3},(_,t)=>matrix((r,c)=>
      M.dot(row0+r,col0+c,t*3,Math.max(t*3,Math.min(completedK,t*3+3)))));
    const finalPartials=Array.from({length:3},(_,t)=>matrix((r,c)=>M.dot(row0+r,col0+c,t*3,t*3+3)));
    const issuedRows=role=>phase==='init'?0:phase!=='load'?3:
      role==='a'?(which==='a'?copyRow+1:3):(which==='b'?copyRow+1:0);
    const shared=role=>matrix((r,c)=>{
      let fromTile=tile;
      let state='ready';
      if (phase==='init') fromTile=-1;
      else if (phase==='load') {
        if (r<issuedRows(role)) state='pending';
        else { fromTile--; state='old'; }
      }
      if (fromTile<0) return {value:null,state:'empty',row:null,col:null,loader:c};
      const gr=role==='a'?row0+r:fromTile*3+r, gc=role==='a'?fromTile*3+c:col0+c;
      return {value:(role==='a'?M.A:M.B)[gr][gc],state,row:gr,col:gc,loader:c};
    });
    const copies=phase==='load'?[0,1,2].map(loader=>{
      const r=copyRow, c=loader;
      const gr=which==='a'?row0+r:tile*3+r, gc=which==='a'?tile*3+c:col0+c;
      return {loader,which,row:r,col:c,globalRow:gr,globalCol:gc,
        value:(which==='a'?M.A:M.B)[gr][gc],elementOffset:gr*9+gc,byteOffset:(gr*9+gc)*4};
    }):[];
    const complete=new Set(completedBlocks);
    complete.delete(block);
    if (phase==='store') complete.add(block);
    const output=M.C.map((values,r)=>values.map((v,c)=>complete.has(Math.floor(r/3)*3+Math.floor(c/3))?v:null));
    return {...event,block,step,worker,blockRow,blockCol,row0,col0,localRow,localCol,row,col,k,which,copyRow,
      completedK,accumulators,previous,partials,finalPartials,
      carried:matrix((r,c)=>M.dot(row0+r,col0+c,0,tile*3)),
      selectedAcc:accumulators[localRow][localCol],isLoader:worker<3,
      sharedA:shared('a'),sharedB:shared('b'),copies,
      issuedA:issuedRows('a')*3,issuedB:issuedRows('b')*3,
      output,finishedBlocks:[...complete].sort((a,b)=>a-b),totalStores:complete.size*9};
  }
  const stageStep=(tile,stage)=>1+tile*12+({1:0,2:3,3:6,4:7,5:8,6:11}[stage]??0);
  const api={A:M.A,B:M.B,C:M.C,dot:M.dot,events,snapshot,stageStep};
  if (typeof module !== 'undefined' && module.exports) module.exports=api;
  else root.Puzzle16Idiomatic=api;
})(globalThis);
