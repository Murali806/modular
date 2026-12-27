/* CPU-only numerical and browser validation of the documentation animation. */
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const crypto = require('node:crypto');
const M = require('./puzzle_16_manual_tiling_model.js');
const provenance = JSON.parse(fs.readFileSync(path.join(__dirname, 'puzzle_16_sources/provenance.json'), 'utf8'));
const source = fs.readFileSync(path.join(__dirname, 'puzzle_16_sources/p16.mojo.txt'), 'utf8');
assert.equal(crypto.createHash('sha256').update(source).digest('hex'), provenance.source_sha256);

// Independent closed form: sum((9*r+k)*(18*k+2*c), k=0..n-1).
function reference(r, c, n = 9) {
  return 18*r*c*n + (162*r+2*c)*n*(n-1)/2 + 18*n*(n-1)*(2*n-1)/6;
}
assert.equal(M.PER_BLOCK, 70);
assert.equal(M.TOTAL, 630);
for (let r=0;r<9;r++) for (let c=0;c<9;c++) {
  assert.equal(M.A[r][c],9*r+c);
  assert.equal(M.B[r][c],18*r+2*c);
  assert.equal(M.C[r][c],reference(r,c));
}
assert.equal(M.C[0][0],3672);
assert.equal(M.C[8][8],61272);
let prior = null;
for (let frame=0;frame<M.TOTAL;frame++) {
  const s=M.snapshot(frame,frame%3,Math.floor(frame/3)%3);
  for (let r=0;r<3;r++) for (let c=0;c<3;c++) {
    assert.equal(s.accumulators[r][c],reference(s.row0+r,s.col0+c,s.completedK));
    assert.equal(s.partials.reduce((sum,p)=>sum+p[r][c],0),s.accumulators[r][c]);
    for (let t=0;t<3;t++) {
      const end=Math.max(t*3,Math.min(s.completedK,t*3+3));
      assert.equal(s.partials[t][r][c],reference(s.row0+r,s.col0+c,end)-reference(s.row0+r,s.col0+c,t*3));
    }
    for (const [data,matrix] of [[s.sharedA,M.A],[s.sharedB,M.B]]) {
      const x=data[r][c];
      if (x.state==='empty') assert.equal(x.value,null);
      else assert.equal(x.value,matrix[x.row][x.col]);
    }
  }
  assert.equal(s.output.flat().filter(v=>v!==null).length,s.totalStores);
  for(let r=0;r<9;r++)for(let c=0;c<9;c++)if(s.output[r][c]!==null)assert.equal(s.output[r][c],reference(r,c));
  for(const term of s.terms) assert.equal(term.running,reference(s.row,s.col,term.k+1));
  if(prior && prior.block===s.block) {
    if(s.phase!=='add')assert.deepEqual(s.accumulators,prior.accumulators);
    assert.equal(s.loads-prior.loads,s.phase==='load'?2:0);
    assert.equal(s.stored-prior.stored,s.phase==='store'?1:0);
  }
  prior=s;
}
const overwritten=M.snapshot(21);
assert.equal(overwritten.sharedA[0][0].value,3);
assert.equal(overwritten.sharedA[0][0].state,'current');
assert.equal(overwritten.sharedA[0][1].value,1);
assert.equal(overwritten.sharedA[0][1].state,'old');
assert.equal(overwritten.selectedAcc,90);
assert.equal(M.snapshot(20).selectedAcc,90);
assert.equal(M.snapshot(40).selectedAcc,990);
assert.equal(M.snapshot(60).selectedAcc,3672);
assert.equal(M.snapshot(60).output[0][0],null);
assert.equal(M.snapshot(61).output[0][0],3672);
assert.equal(M.snapshot(629).totalLoads,486);
assert.equal(M.snapshot(629).totalStores,81);
console.log('PASS: all 630 states, 81 answers, partial sums, exact inputs, retained accumulators, stale shared slots, read/store counts and pinned source hash.');

// The compact tile view is the page's only browser controller.
if (!process.argv.includes('--math-only')) require('./validate_puzzle_16_tile_view.cjs');
