/* Numerical teaching model of Puzzle 16's manual kernel; no GPU execution. */
(function (root) {
  'use strict';
  const N = 9, T = 3;
  const matrix = (rows, cols, fn) => Array.from({length: rows}, (_, r) =>
    Array.from({length: cols}, (_, c) => fn(r, c)));
  const A = matrix(N, N, (r, c) => 9 * r + c);
  const B = matrix(N, N, (r, c) => 2 * A[r][c]);
  const dot = (r, c, begin = 0, end = N) => {
    let sum = 0;
    for (let k = begin; k < end; k++) sum += A[r][k] * B[k][c];
    return sum;
  };
  const C = matrix(N, N, (r, c) => dot(r, c));
  const events = [{phase: 'init', tile: 0}];
  for (let tile = 0; tile < 3; tile++) {
    for (let worker = 0; worker < 9; worker++) events.push({phase: 'load', tile, worker});
    events.push({phase: 'ready', tile});
    for (let k = 0; k < 3; k++) {
      for (const phase of ['read', 'multiply', 'add']) events.push({phase, tile, k});
    }
    events.push({phase: 'reuse', tile});
  }
  for (let worker = 0; worker < 9; worker++) events.push({phase: 'store', tile: 2, worker});
  const PER_BLOCK = events.length;
  const TOTAL = PER_BLOCK * 9;

  function snapshot(frame, localRow = 0, localCol = 0) {
    frame = Math.max(0, Math.min(TOTAL - 1, Math.trunc(frame)));
    localRow = Math.max(0, Math.min(2, Math.trunc(localRow)));
    localCol = Math.max(0, Math.min(2, Math.trunc(localCol)));
    const block = Math.floor(frame / PER_BLOCK);
    const blockRow = Math.floor(block / 3), blockCol = block % 3;
    const step = frame % PER_BLOCK;
    const event = events[step];
    const {phase, tile, worker = -1, k = -1} = event;
    const row0 = blockRow * T, col0 = blockCol * T;
    const row = row0 + localRow, col = col0 + localCol;
    let completedK = tile * T;
    if (['read', 'multiply', 'add'].includes(phase)) completedK += k + (phase === 'add' ? 1 : 0);
    if (phase === 'reuse') completedK += T;
    if (phase === 'store') completedK = N;
    if (phase === 'init') completedK = 0;
    const previousK = phase === 'add' ? completedK - 1 : completedK;
    const accumulators = matrix(T, T, (r, c) => dot(row0 + r, col0 + c, 0, completedK));
    const previous = matrix(T, T, (r, c) => dot(row0 + r, col0 + c, 0, previousK));
    const products = matrix(T, T, (r, c) => k < 0 ? null :
      A[row0 + r][tile * T + k] * B[tile * T + k][col0 + c]);
    const shared = (which) => matrix(T, T, (r, c) => {
      let loadedTile = tile;
      if (phase === 'init') loadedTile = -1;
      if (phase === 'load' && r * T + c > worker) loadedTile--;
      if (loadedTile < 0) return {value: null, state: 'empty', row: null, col: null};
      const globalRow = which === 'a' ? row0 + r : loadedTile * T + r;
      const globalCol = which === 'a' ? loadedTile * T + c : col0 + c;
      return {value: (which === 'a' ? A : B)[globalRow][globalCol],
        state: loadedTile === tile ? 'current' : 'old', row: globalRow, col: globalCol};
    });
    const partials = Array.from({length: 3}, (_, part) => matrix(T, T, (r, c) =>
      dot(row0 + r, col0 + c, part * T, Math.max(part * T, Math.min(completedK, (part + 1) * T)))));
    const finalPartials = Array.from({length: 3}, (_, part) => matrix(T, T, (r, c) =>
      dot(row0 + r, col0 + c, part * T, (part + 1) * T)));
    const stored = phase === 'store' ? worker + 1 : 0;
    const output = matrix(N, N, (r, c) => {
      const owner = Math.floor(r / T) * T + Math.floor(c / T);
      if (owner < block || (owner === block && (r % T) * T + c % T < stored)) return C[r][c];
      return null;
    });
    let loads = phase === 'init' ? 0 : (tile + 1) * 18;
    if (phase === 'load') loads = tile * 18 + (worker + 1) * 2;
    const terms = Array.from({length: N}, (_, index) => ({
      k: index, a: A[row][index], b: B[index][col], product: A[row][index] * B[index][col],
      done: index < completedK, active: k >= 0 && index === tile * T + k,
      running: dot(row, col, 0, index + 1)
    }));
    return {frame, block, blockRow, blockCol, row0, col0, row, col, localRow, localCol,
      step, phase, tile, k, worker, completedK, accumulators, previous, products,
      sharedA: shared('a'), sharedB: shared('b'), partials, finalPartials, output,
      loads, stored, totalLoads: block * 54 + loads, totalStores: block * 9 + stored,
      terms, answer: C[row][col], selectedAcc: accumulators[localRow][localCol]};
  }
  // Group the same arithmetic into cooperative tile steps. The detailed
  // timeline remains available for inspecting individual loads and products.
  const tileEvents = [{phase: 'init', tile: 0, stage: 0, detailStep: 0}];
  for (let tile = 0; tile < 3; tile++) {
    tileEvents.push({phase: 'load', tile, stage: 1, detailStep: tile * 20 + 9});
    tileEvents.push({phase: 'ready', tile, stage: 2, detailStep: tile * 20 + 10});
    for (let k = 0; k < 3; k++) {
      tileEvents.push({phase: 'compute', tile, k, stage: 3, detailStep: tile * 20 + 13 + k * 3});
    }
    tileEvents.push({phase: 'combine', tile, stage: 4, detailStep: tile * 20 + 20});
  }
  tileEvents.push({phase: 'store', tile: 2, stage: 4, detailStep: 69});

  function tileSnapshot(block, step, completedBlocks = [], localRow = 0, localCol = 0) {
    block = Math.max(0, Math.min(8, Math.trunc(block)));
    step = Math.max(0, Math.min(tileEvents.length - 1, Math.trunc(step)));
    const event = tileEvents[step];
    const s = snapshot(block * PER_BLOCK + event.detailStep, localRow, localCol);
    const complete = new Set(completedBlocks);
    // Selecting a block replays it; other regions are filled only after those
    // blocks have actually reached STORE in this teaching session.
    complete.delete(block);
    if (event.phase === 'store') complete.add(block);
    const output = matrix(N, N, (r, c) =>
      complete.has(Math.floor(r / T) * T + Math.floor(c / T)) ? C[r][c] : null);
    const carried = matrix(T, T, (r, c) => dot(s.row0 + r, s.col0 + c, 0, event.tile * T));
    return {...s, ...event, step, output, carried,
      totalStores: complete.size * 9, finishedBlocks: [...complete].sort((a, b) => a - b)};
  }
  const api = {N, T, A, B, C, PER_BLOCK, TOTAL, events, dot, snapshot, tileEvents, tileSnapshot};
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
  else root.Puzzle16Math = api;
})(globalThis);
