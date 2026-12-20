/* Source-derived arithmetic and replay state. No GPU execution or timing model. */
(function(root){'use strict';
  const targets={H100:{sm:132,block:256,warp:32,threadsPerSM:2048,registers:65536},
                 B200:{sm:148,block:128,warp:32,threadsPerSM:2048,registers:65536}};
  const modes={prefill:{tokens:512,tid:2576,e:0},decode:{tokens:1,tid:0,e:0},
               capped:{tokens:32768,tid:0,e:1}};
  function sizing(target,tokens,{width=8,channels=4096,waves=32}={}){
    if(!Object.hasOwn(targets,target))throw new RangeError('Unknown target');
    if(!Number.isSafeInteger(tokens)||tokens<0||[width,channels,waves].some(n=>!Number.isSafeInteger(n)||n<1))throw new RangeError('Invalid dimensions');
    const t=targets[target],length=tokens*channels;
    if(!Number.isSafeInteger(length))throw new RangeError('Shape exceeds exact JS integer range');
    const packed=Math.floor(length/width),tail=length%width;
    const cap=t.sm*Math.floor(t.threadsPerSM/t.block)*waves;
    const grid=length===0?0:Math.max(1,Math.min(Math.ceil(packed/t.block),cap));
    return {target,tokens,channels,width,length,packed,tail,cap,grid,block:t.block,
            stride:t.block*grid,elemsPerThread:4,shapeBits:length<=4294967295?32:64};
  }
  function group(config,tid,e=0,iteration=0){
    if(!Number.isSafeInteger(tid)||tid<0||tid>=config.stride||!Number.isInteger(e)||e<0||e>=config.elemsPerThread||!Number.isSafeInteger(iteration)||iteration<0)throw new RangeError('Invalid thread or loop position');
    const base=tid+iteration*config.stride*config.elemsPerThread;
    const index=base+e*config.stride,valid=index<config.packed,offset=index*config.width;
    return {tid,base,index,valid,offset,row:Math.floor(offset/config.channels),channel:offset%config.channels,
            blockIndex:Math.floor(tid/config.block),threadIndex:tid%config.block,e,iteration};
  }
  function scenario(target='H100',mode='prefill'){
    if(!Object.hasOwn(modes,mode))throw new RangeError('Unknown example');
    const {tokens,tid,e}=modes[mode],c=sizing(target,tokens),p=group(c,tid,e);
    return {...c,...p,mode,id:42,attempts:Array.from({length:4},(_,n)=>group(c,tid,n))};
  }
  function snapshot(target,mode,step){
    if(!Number.isInteger(step)||step<0||step>6)throw new RangeError('Invalid event');
    const s=scenario(target,mode);
    return {...s,step,built:step>=1,queued:step>=2,running:step>=3,idRead:step>=4,loaded:step>=5,stored:step>=6};
  }
  function clcChoice(target,tokens,{enabled=false,width=8,channels=4096}={}){
    const s=sizing(target,tokens,{width,channels});
    if(!s.length)return {...s,route:'no launch'};
    if(!enabled||target!=='B200')return {...s,route:'grid-stride'};
    const tiles=Math.ceil(s.packed/(s.block*4));
    if(Math.floor(channels/width)<9||tiles<=1){
      const block=64,cap=targets[target].sm*Math.floor(2048/block)*32;
      const grid=Math.max(1,Math.min(Math.ceil(s.packed/block),cap));
      return {...s,block,cap,grid,stride:block*grid,route:'short-work grid-stride'};
    }
    const grid=Math.max(1,tiles);
    return {...s,grid,stride:s.block*grid,route:'CLC'};
  }
  const api={targets,sizing,group,scenario,snapshot,clcChoice};
  root.GatherGPU=api;if(typeof module!=='undefined')module.exports=api;
})(typeof window!=='undefined'?window:globalThis);
