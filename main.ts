// Nonogram solver: exact line DP to a fixed point, probing, and DFS branching
// on a whole line's placements. Deterministic: limits are counted in line
// solves, never wall-clock time. Own code, written for this bounty.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const U = 0, F = 1, E = 2;

function parse(text) {
  const lines = text.trim().split('\n');
  const [W, H] = lines[0].split(' ').map(Number);
  const clue = (l) => (l.trim() === '0' ? [] : l.trim().split(/\s+/).map(Number));
  return { W, H, rows: lines.slice(1, 1 + H).map(clue), cols: lines.slice(1 + H, 1 + H + W).map(clue) };
}

const MAXL = 128, MAXK = 64;
const fwd = new Uint8Array((MAXK + 1) * (MAXL + 1));
const bwd = new Uint8Array((MAXK + 1) * (MAXL + 2));
const preE = new Int32Array(MAXL + 1);
const preF = new Int32Array(MAXL + 1);
const canE = new Uint8Array(MAXL);
const fillM = new Int32Array(MAXL + 1);
const cnt = new Float64Array((MAXK + 1) * (MAXL + 1));

let work = 0; // line solves spent; the only budget the search honours

function solveLine(line, clue, out) {
  const L = line.length, k = clue.length;
  work++;
  for (let i = 0; i < L; i++) {
    preE[i + 1] = preE[i] + (line[i] === E ? 1 : 0);
    preF[i + 1] = preF[i] + (line[i] === F ? 1 : 0);
  }
  const noE = (a, b) => preE[b] - preE[a] === 0;
  const noF = (a, b) => preF[b] - preF[a] === 0;
  const W1 = L + 1;
  fwd.fill(0, 0, (k + 1) * W1); // shared buffers: unwritten cells must read 0
  for (let i = 0; i <= L; i++) fwd[i] = noF(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const base = j * W1, prev = (j - 1) * W1;
    for (let i = 1; i <= L; i++) {
      let ok = fwd[base + i - 1] === 1 && line[i - 1] !== F;
      const s = i - len;
      if (!ok && s >= 0 && noE(s, i)) {
        if (j === 1) ok = fwd[s] === 1;
        else ok = s >= 1 && line[s - 1] !== F && fwd[prev + s - 1] === 1;
      }
      fwd[base + i] = ok ? 1 : 0;
    }
  }
  if (fwd[k * W1 + L] !== 1) return false;
  const W2 = L + 2;
  bwd.fill(0, 0, (k + 1) * W2);
  for (let i = 0; i <= L; i++) bwd[k * W2 + i] = noF(i, L) ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    const base = j * W2, nxt = (j + 1) * W2;
    for (let i = L - 1; i >= 0; i--) {
      let ok = line[i] !== F && bwd[base + i + 1] === 1;
      const e = i + len;
      if (!ok && e <= L && noE(i, e)) {
        if (j === k - 1) ok = bwd[k * W2 + e] === 1;
        else ok = e < L && line[e] !== F && bwd[nxt + e + 1] === 1;
      }
      bwd[base + i] = ok ? 1 : 0;
    }
  }
  for (let c = 0; c < L; c++) {
    canE[c] = 0;
    if (line[c] === F) continue;
    for (let j = 0; j <= k; j++) {
      if (fwd[j * W1 + c] === 1 && bwd[j * W2 + c + 1] === 1) { canE[c] = 1; break; }
    }
  }
  fillM.fill(0, 0, L + 1);
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    for (let s = 0; s + len <= L; s++) {
      if (!noE(s, s + len)) continue;
      const left = j === 0 ? fwd[s] === 1 : s >= 1 && line[s - 1] !== F && fwd[j * W1 + s - 1] === 1;
      if (!left) continue;
      const e = s + len;
      const right = j === k - 1 ? bwd[k * W2 + e] === 1 : e < L && line[e] !== F && bwd[(j + 1) * W2 + e + 1] === 1;
      if (!right) continue;
      fillM[s]++; fillM[e]--;
    }
  }
  let run = 0;
  for (let c = 0; c < L; c++) {
    run += fillM[c];
    const f = run > 0, e = canE[c] === 1;
    if (!f && !e) return false;
    out[c] = f && e ? U : f ? F : E;
  }
  return true;
}

function cntPl(line, clue, cap) {
  const L = line.length, k = clue.length;
  for (let i = 0; i < L; i++) {
    preE[i + 1] = preE[i] + (line[i] === E ? 1 : 0);
    preF[i + 1] = preF[i] + (line[i] === F ? 1 : 0);
  }
  const noE = (a, b) => preE[b] - preE[a] === 0;
  const noF = (a, b) => preF[b] - preF[a] === 0;
  const W1 = L + 1;
  for (let i = 0; i <= L; i++) cnt[i] = noF(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const base = j * W1, prev = (j - 1) * W1;
    for (let i = 0; i <= L; i++) {
      let v = (i > 0 && line[i - 1] !== F) ? cnt[base + i - 1] : 0;
      const s = i - len;
      if (s >= 0 && noE(s, i)) {
        if (j === 1) v += cnt[s];
        else if (s >= 1 && line[s - 1] !== F) v += cnt[prev + s - 1];
      }
      cnt[base + i] = v > cap ? cap : v;
    }
  }
  return cnt[k * W1 + L];
}

function enumPl(line, clue, fn) {
  const L = line.length, k = clue.length;
  const starts = new Int32Array(k);
  const suf = new Int32Array(k + 1);
  for (let j = k - 1; j >= 0; j--) suf[j] = suf[j + 1] + clue[j] + 1;
  const rec = (j, pos) => {
    if (j === k) {
      for (let i = pos; i < L; i++) if (line[i] === F) return;
      fn(starts);
      return;
    }
    const len = clue[j];
    const maxS = L - (suf[j] - 1);
    for (let s = pos; s <= maxS; s++) {
      let ok = true;
      for (let i = s; i < s + len; i++) if (line[i] === E) { ok = false; break; }
      if (!ok) continue;
      if (s > 0 && line[s - 1] === F) continue;
      for (let i = pos; i < s; i++) if (line[i] === F) { ok = false; break; }
      if (!ok) continue;
      starts[j] = s;
      rec(j + 1, s + len + 1);
    }
  };
  rec(0, 0);
}

function verify(p, grid) {
  const { W, H, rows, cols } = p;
  const clueOf = (cells) => {
    const out = []; let r = 0;
    for (const c of cells) { if (c === F) r++; else if (r) { out.push(r); r = 0; } }
    if (r) out.push(r);
    return out;
  };
  const same = (a, b) => a.length === b.length && a.every((v, i) => v === b[i]);
  for (let y = 0; y < H; y++) if (!same(clueOf(grid.subarray(y * W, (y + 1) * W)), rows[y])) return false;
  for (let x = 0; x < W; x++) {
    const col = new Int8Array(H);
    for (let y = 0; y < H; y++) col[y] = grid[y * W + x];
    if (!same(clueOf(col), cols[x])) return false;
  }
  return true;
}

function propagate(p, grid, r0 = -1, c0 = -1) {
  const { W, H, rows, cols } = p;
  const rowBuf = new Int8Array(W), rowOut = new Int8Array(W);
  const colBuf = new Int8Array(H), colOut = new Int8Array(H);
  const rowDirty = new Uint8Array(H), colDirty = new Uint8Array(W);
  if (r0 < 0 && c0 < 0) { rowDirty.fill(1); colDirty.fill(1); }
  else { if (r0 >= 0) rowDirty[r0] = 1; if (c0 >= 0) colDirty[c0] = 1; }
  for (let more = true; more;) {
    more = false;
    for (let y = 0; y < H; y++) {
      if (!rowDirty[y]) continue;
      rowDirty[y] = 0;
      let unk = 0;
      for (let x = 0; x < W; x++) { rowBuf[x] = grid[y * W + x]; if (rowBuf[x] === U) unk++; }
      if (!unk) continue;
      if (!solveLine(rowBuf, rows[y], rowOut)) return 'contradiction';
      for (let x = 0; x < W; x++) if (rowOut[x] !== rowBuf[x]) { grid[y * W + x] = rowOut[x]; colDirty[x] = 1; more = true; }
    }
    for (let x = 0; x < W; x++) {
      if (!colDirty[x]) continue;
      colDirty[x] = 0;
      let unk = 0;
      for (let y = 0; y < H; y++) { colBuf[y] = grid[y * W + x]; if (colBuf[y] === U) unk++; }
      if (!unk) continue;
      if (!solveLine(colBuf, cols[x], colOut)) return 'contradiction';
      for (let y = 0; y < H; y++) if (colOut[y] !== colBuf[y]) { grid[y * W + x] = colOut[y]; rowDirty[y] = 1; more = true; }
    }
  }
  for (let i = 0; i < grid.length; i++) if (grid[i] === U) return 'stuck';
  return verify(p, grid) ? 'solved' : 'contradiction';
}

function probe(p, grid, budget) {
  const r = propagate(p, grid);
  if (r !== 'stuck' || work > budget) return r;
  return probeLoop(p, grid, budget);
}
function probeS(p, grid, budget, r0, c0) {
  const r = propagate(p, grid, r0, c0);
  if (r !== 'stuck' || work > budget) return r;
  return probeLoop(p, grid, budget);
}
function probeLoop(p, grid, budget) {
  for (let moved = true; moved;) {
    moved = false;
    for (let cell = 0; cell < grid.length; cell++) {
      if (grid[cell] !== U) continue;
      if (work > budget) return 'stuck';
      const trial = (v) => {
        const g = grid.slice(); g[cell] = v;
        const st = propagate(p, g, (cell / p.W) | 0, cell % p.W);
        return { g, st };
      };
      const a = trial(F);
      if (a.st === 'solved') { grid.set(a.g); return 'solved'; }
      const b = trial(E);
      if (b.st === 'solved' && a.st === 'contradiction') { grid.set(b.g); return 'solved'; }
      if (a.st === 'contradiction' && b.st === 'contradiction') return 'contradiction';
      let changed = false;
      if (a.st === 'contradiction') { grid.set(b.g); changed = true; }
      else if (b.st === 'contradiction') { grid.set(a.g); changed = true; }
      else {
        for (let i = 0; i < grid.length; i++) {
          if (grid[i] === U && a.g[i] !== U && a.g[i] === b.g[i]) { grid[i] = a.g[i]; changed = true; }
        }
        if (changed) {
          const rr = propagate(p, grid);
          if (rr !== 'stuck') return rr;
        }
      }
      if (changed) moved = true;
    }
  }
  return 'stuck';
}

const CAP = 512;
function dfs(p, grid, budget, r0 = -1, c0 = -1) {
  if (work > budget) return null;
  const st = (r0 < 0 && c0 < 0) ? probe(p, grid, budget) : probeS(p, grid, budget, r0, c0);
  if (st === 'solved') return grid;
  if (st === 'contradiction') return null;
  if (work > budget) return null;
  const { W, H, rows, cols } = p;
  let best = null;
  const lineBuf = new Int8Array(Math.max(W, H));
  const consider = (isRow, idx, clue, get) => {
    const L = isRow ? W : H;
    let unk = 0;
    for (let i = 0; i < L; i++) { lineBuf[i] = get(i); if (lineBuf[i] === U) unk++; }
    if (!unk) return;
    const c = cntPl(lineBuf, clue, CAP);
    if (c <= 1) return;
    if (!best || c < best.count || (c === best.count && unk < best.unk))
      best = { isRow, idx, count: c, unk, line: lineBuf.slice(), clue };
  };
  for (let y = 0; y < H; y++) consider(true, y, rows[y], (x) => grid[y * W + x]);
  for (let x = 0; x < W; x++) consider(false, x, cols[x], (y) => grid[y * W + x]);
  if (!best) return null;
  if (best.count >= CAP) {
    const { isRow, idx } = best;
    let cell = -1;
    if (isRow) { for (let x = 0; x < W; x++) if (grid[idx * W + x] === U) { cell = idx * W + x; break; } }
    else { for (let y = 0; y < H; y++) if (grid[y * W + idx] === U) { cell = y * W + idx; break; } }
    for (const v of [F, E]) {
      const g = grid.slice(); g[cell] = v;
      const r = dfs(p, g, budget, (cell / W) | 0, cell % W);
      if (r) return r;
      if (work > budget) return null;
    }
    return null;
  }
  let result = null;
  enumPl(best.line, best.clue, (starts) => {
    if (result || work > budget) return;
    const g = grid.slice();
    const L = best.isRow ? W : H;
    const covered = new Uint8Array(L);
    for (let j = 0; j < best.clue.length; j++) for (let i = starts[j]; i < starts[j] + best.clue[j]; i++) covered[i] = 1;
    if (best.isRow) { for (let x = 0; x < W; x++) g[best.idx * W + x] = covered[x] ? F : E; }
    else { for (let y = 0; y < H; y++) g[y * W + best.idx] = covered[y] ? F : E; }
    result = best.isRow ? dfs(p, g, budget, best.idx, -1) : dfs(p, g, budget, -1, best.idx);
  });
  return result;
}

const GLOBAL_WORK = 400000;
function capFor(cells) {
  if (cells <= 900) return 100000;
  if (cells <= 2500) return 300000;
  return 100000; // the 60-70 puzzles need far more than any fair share; give each an equal shot
}

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
let remaining = GLOBAL_WORK;
for (const id of readdirSync(I).sort()) {
  const p = parse(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
  const grid = new Int8Array(p.W * p.H);
  const startWork = work;
  const cap = Math.min(remaining, capFor(p.W * p.H));
  const sol = cap > 0 ? dfs(p, grid, startWork + cap) : null;
  remaining -= (work - startWork);
  const out = sol ?? grid;
  const rows = [];
  for (let y = 0; y < p.H; y++) {
    let row = '';
    for (let x = 0; x < p.W; x++) row += out[y * p.W + x] === F ? '#' : '.';
    rows.push(row);
  }
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), rows.join('\n') + '\n');
}

