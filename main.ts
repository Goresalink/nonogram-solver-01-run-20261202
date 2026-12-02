// Nonogram solver — written from scratch in this build session.
// Strategy: exact line solving with a small automaton (forward/backward
// reachability over block placements), queue-based propagation to a fixed
// point, then depth-first search branching on whole-line placements of the
// most constrained line (fewest unknown cells), with a fixed node budget.
// Fully deterministic: no clock, no unseeded randomness — the same input
// always yields the same bytes. A grid that is not finished when the budget
// runs out is still written out in valid format (unknowns as '.').
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

// Deterministic work budgets (counts of search nodes, never wall time).
const NODE_LIMIT_PER_INSTANCE = 4000;
const PLACEMENT_ENUM_LIMIT = 64;
const COUNT_CAP = 65;
// Probing (single-cell look-ahead) is capped by count, never by wall time,
// so the result stays deterministic across executions.
const PROBE_LIMIT_PER_INSTANCE = 60000;
// Stop probing when a full round yields fewer deductions than this: the
// remaining single-cell deductions are not worth more rounds.
const PROBE_ROUND_MIN_DEDUCTIONS = 4;
// Global deterministic work budget for the whole run (reachability
// computations across all instances). When it is spent, the remaining
// instances are answered best-effort at once, so the run always finishes
// far inside the 60 s wall budget instead of timing out and scoring 0.
const GLOBAL_REACH_LIMIT = 700000;
// Per-instance share of the same budget: a hard puzzle cannot eat the
// whole run. Smaller instances get more (the 44x43 practice instance needs
// ~75k reach to solve); the 60-70 ones do not come close to solving even
// with 400k reach, so they get a small share each.
const REACH_LIMIT_SMALL = 150000;
const REACH_LIMIT_BIG = 60000;
const REACH_BIG_CELLS = 2500;
// Only lines this constrained get their placement count computed when
// choosing a branch; wider lines are assumed to have far too many.
const COUNT_UNKNOWN_LIMIT = 16;

// Deterministic work counter: every reachability DP pass (line solves,
// placement counts, enumerations) increments it. It is the run's clock:
// budgets are counts, never wall time, so the output is identical on every
// execution.
let lineSolveCount = 0;

type Puzzle = {
  width: number;
  height: number;
  rows: number[][];
  cols: number[][];
};

function parsePuzzle(text: string): Puzzle {
  const lines = text.split('\n');
  const [width, height] = lines[0]!.trim().split(/\s+/).map(Number);
  const clue = (l: string | undefined): number[] => {
    const t = (l ?? '').trim();
    if (t === '' || t === '0') return [];
    return t.split(/\s+/).map(Number);
  };
  const rows: number[][] = [];
  for (let y = 0; y < height!; y++) rows.push(clue(lines[1 + y]));
  const cols: number[][] = [];
  for (let x = 0; x < width!; x++) cols.push(clue(lines[1 + height! + x]));
  return { width: width!, height: height!, rows, cols };
}

const INPUT_DIR = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

function main(): void {
  for (const id of readdirSync(INPUT_DIR).sort()) {
    const puzzle = parsePuzzle(readFileSync(join(INPUT_DIR, id, 'puzzle.txt'), 'utf8'));
    const grid = solvePuzzle(puzzle);
    const out: string[] = [];
    for (let y = 0; y < puzzle.height; y++) {
      let row = '';
      for (let x = 0; x < puzzle.width; x++) row += grid[y * puzzle.width + x] === 1 ? '#' : '.';
      out.push(row);
    }
    mkdirSync(join(OUTPUT_DIR, id), { recursive: true });
    writeFileSync(join(OUTPUT_DIR, id, 'solution.txt'), out.join('\n') + '\n');
  }
}

// ---- Line machine: automaton over block placements for one clue. ----
// A state is (block index i, run r): r = 0 means "between blocks, i blocks
// done"; 1 <= r <= clue[i] means "inside block i, run length r". One extra
// state (k, 0) is the finished state. Transitions on cell value 0 / 1:
//   (i,0) --0--> (i,0);            (i,0) --1--> (i,1)   (i < k)
//   (i,r) --1--> (i,r+1)           (1 <= r < clue[i])
//   (i,clue[i]) --0--> (i+1,0)
// Accepting at the end of the line: (k,0), or (k-1, clue[k-1]) when the
// last block ends exactly on the last cell.
class LineMachine {
  n: number;
  clue: number[];
  states: number;
  trans0: Int32Array;
  trans1: Int32Array;
  accept: number[];
  fwd: Uint8Array;
  bwd: Uint8Array;
  cnt: Int32Array;
  line: Int8Array;
  // Reachable states per position (active lists): most states are never
  // reachable at a given position, so iterating only these makes the DP
  // passes several times faster than scanning every state.
  act: Int32Array;
  actCnt: Int32Array;
  // True when fwd/bwd hold the reachability of the line's current cells
  // (set by solveLine; any grid change to the line re-queues it, so at a
  // propagation fixed point this is true for every line).
  reachValid: boolean;
  // Exact copy of the cells the reachability above was computed from.
  // Machines are shared across search branches, so reuse is only trusted
  // when these still match the cells being asked about.
  reachCells: Int8Array;

  constructor(n: number, clue: number[]) {
    this.n = n;
    this.clue = clue;
    const k = clue.length;
    const base: number[] = new Array(k + 1);
    let s = 0;
    for (let i = 0; i < k; i++) {
      base[i] = s;
      s += clue[i]! + 1;
    }
    base[k] = s;
    this.states = s + 1;
    this.trans0 = new Int32Array(this.states).fill(-1);
    this.trans1 = new Int32Array(this.states).fill(-1);
    for (let i = 0; i < k; i++) {
      const b = base[i]!;
      this.trans0[b] = b; // (i,0) --0--> (i,0)
      this.trans1[b] = b + 1; // (i,0) --1--> (i,1)
      for (let r = 1; r < clue[i]!; r++) this.trans1[b + r] = b + r + 1;
      this.trans0[b + clue[i]!] = base[i + 1]!; // block done --0--> next gap
    }
    this.trans0[this.states - 1] = this.states - 1; // (k,0) --0--> (k,0)
    this.accept = [this.states - 1];
    if (k > 0) this.accept.push(base[k - 1]! + clue[k - 1]!);
    this.fwd = new Uint8Array((n + 1) * this.states);
    this.bwd = new Uint8Array((n + 1) * this.states);
    this.cnt = new Int32Array((n + 1) * this.states);
    this.line = new Int8Array(n);
    this.act = new Int32Array((n + 1) * this.states);
    this.actCnt = new Int32Array(n + 1);
    this.reachValid = false;
    this.reachCells = new Int8Array(n);
  }

  // True when fwd/bwd are current for `cells` (exact cell comparison).
  reachCurrent(cells: Int8Array): boolean {
    if (!this.reachValid) return false;
    for (let i = 0; i < this.n; i++) if (this.reachCells[i] !== cells[i]) return false;
    return true;
  }

  // Fill fwd/bwd reachability for `cells` (shared by solve/count/enumerate).
  // Returns false when no placement is consistent with the known cells.
  computeReach(cells: Int8Array): boolean {
    lineSolveCount++;
    const n = this.n;
    const S = this.states;
    const fwd = this.fwd;
    const bwd = this.bwd;
    const act = this.act;
    const actCnt = this.actCnt;
    fwd.fill(0);
    bwd.fill(0);
    actCnt.fill(0);
    fwd[0] = 1;
    act[0] = 0;
    actCnt[0] = 1;
    for (let pos = 0; pos < n; pos++) {
      const v = cells[pos]!;
      const row = pos * S;
      const nxt = (pos + 1) * S;
      const cntA = actCnt[pos]!;
      let nextCnt = 0;
      for (let ai = 0; ai < cntA; ai++) {
        const st = act[row + ai]!;
        if (v !== 1) {
          const t = this.trans0[st]!;
          if (t >= 0 && !fwd[nxt + t]) {
            fwd[nxt + t] = 1;
            act[nxt + nextCnt++] = t;
          }
        }
        if (v !== 0) {
          const t = this.trans1[st]!;
          if (t >= 0 && !fwd[nxt + t]) {
            fwd[nxt + t] = 1;
            act[nxt + nextCnt++] = t;
          }
        }
      }
      actCnt[pos + 1] = nextCnt;
    }
    let ok = false;
    for (const a of this.accept) if (fwd[n * S + a]) ok = true;
    if (!ok) {
      this.reachValid = false;
      return false;
    }
    for (const a of this.accept) bwd[n * S + a] = 1;
    for (let pos = n - 1; pos >= 0; pos--) {
      const v = cells[pos]!;
      const row = pos * S;
      const nxt = (pos + 1) * S;
      const cntA = actCnt[pos]!;
      for (let ai = 0; ai < cntA; ai++) {
        const st = act[row + ai]!;
        let good = false;
        if (v !== 1) {
          const t = this.trans0[st]!;
          if (t >= 0 && bwd[nxt + t]) good = true;
        }
        if (!good && v !== 0) {
          const t = this.trans1[st]!;
          if (t >= 0 && bwd[nxt + t]) good = true;
        }
        bwd[row + st] = good ? 1 : 0;
      }
    }
    this.reachValid = true;
    this.reachCells.set(cells);
    return true;
  }
}

// Solve one line in place: `cells` holds -1 unknown / 0 empty / 1 filled.
// Returns -1 on contradiction, 0 if nothing changed, 1 if cells were set.
// `changed` (if given) receives the positions that changed.
function solveLine(m: LineMachine, cells: Int8Array, changed: number[] | null): number {
  const n = m.n;
  const S = m.states;
  const fwd = m.fwd;
  const bwd = m.bwd;
  if (!m.computeReach(cells)) return -1;
  let result = 0;
  for (let pos = 0; pos < n; pos++) {
    if (cells[pos]! !== -1) continue;
    const row = pos * S;
    const nxt = (pos + 1) * S;
    let can0 = false;
    let can1 = false;
    const cntA = m.actCnt[pos]!;
    for (let ai = 0; ai < cntA; ai++) {
      const st = m.act[row + ai]!;
      if (!fwd[row + st]) continue;
      const t0 = m.trans0[st]!;
      if (t0 >= 0 && bwd[nxt + t0]) can0 = true;
      const t1 = m.trans1[st]!;
      if (t1 >= 0 && bwd[nxt + t1]) can1 = true;
      if (can0 && can1) break;
    }
    if (!can0 && !can1) return -1;
    if (can0 !== can1) {
      cells[pos] = can1 ? 1 : 0;
      if (changed) changed.push(pos);
      result = 1;
    }
  }
  return result;
}

// Count consistent placements of a line, capped at COUNT_CAP + 1.
// Reuses the reachability computed by the last solveLine of this line
// (valid at a propagation fixed point); recomputes it when stale.
function countPlacements(m: LineMachine, cells: Int8Array): number {
  const n = m.n;
  const S = m.states;
  if (!m.reachCurrent(cells) && !m.computeReach(cells)) return 0;
  const fwd = m.fwd;
  const bwd = m.bwd;
  const cnt = m.cnt;
  cnt.fill(0);
  cnt[0] = 1;
  for (let pos = 0; pos < n; pos++) {
    const v = cells[pos]!;
    const row = pos * S;
    const nxt = (pos + 1) * S;
    const cntA = m.actCnt[pos]!;
    for (let ai = 0; ai < cntA; ai++) {
      const st = m.act[row + ai]!;
      const c = cnt[row + st];
      if (!c || !fwd[row + st] || !bwd[row + st]) continue;
      if (v !== 1) {
        const t = m.trans0[st]!;
        if (t >= 0 && bwd[nxt + t]) {
          const nv = cnt[nxt + t] + c;
          cnt[nxt + t] = nv > COUNT_CAP ? COUNT_CAP + 1 : nv;
        }
      }
      if (v !== 0) {
        const t = m.trans1[st]!;
        if (t >= 0 && bwd[nxt + t]) {
          const nv = cnt[nxt + t] + c;
          cnt[nxt + t] = nv > COUNT_CAP ? COUNT_CAP + 1 : nv;
        }
      }
    }
  }
  let total = 0;
  for (const a of m.accept) {
    total += cnt[n * S + a];
    if (total > COUNT_CAP) return COUNT_CAP + 1;
  }
  return total;
}

// Enumerate up to `limit` consistent placements (each an Int8Array of 0/1).
// Uses fwd/bwd reachability to prune; deterministic order (0 before 1).
function enumeratePlacements(m: LineMachine, cells: Int8Array, limit: number): Int8Array[] {
  const out: Int8Array[] = [];
  const n = m.n;
  const S = m.states;
  if (!m.reachCurrent(cells) && !m.computeReach(cells)) return out;
  const bwd = m.bwd;
  const cur = new Int8Array(n);
  const walk = (pos: number, st: number): void => {
    if (out.length >= limit) return;
    if (pos === n) {
      if (m.accept.includes(st)) out.push(Int8Array.from(cur));
      return;
    }
    const v = cells[pos]!;
    const nxt = (pos + 1) * S;
    if (v !== 1) {
      const t = m.trans0[st]!;
      if (t >= 0 && bwd[nxt + t]) {
        cur[pos] = 0;
        walk(pos + 1, t);
      }
    }
    if (out.length >= limit) return;
    if (v !== 0) {
      const t = m.trans1[st]!;
      if (t >= 0 && bwd[nxt + t]) {
        cur[pos] = 1;
        walk(pos + 1, t);
      }
    }
  };
  walk(0, 0);
  return out;
}

// ---- Search state. `grid` is -1 unknown / 0 / 1; machines are shared and
// their scratch buffers are only used sequentially, so cloning a context
// for a search branch is just copying the small grid and counters. ----
type Ctx = {
  puzzle: Puzzle;
  grid: Int8Array;
  rowU: Int32Array;
  colU: Int32Array;
  unknown: number;
  rowM: LineMachine[];
  colM: LineMachine[];
};

type Search = { nodes: number; aborted: boolean; bestUnknown: number; probes: number; reachStart: number; reachLimit: number };

function newCtx(puzzle: Puzzle): Ctx {
  const grid = new Int8Array(puzzle.width * puzzle.height).fill(-1);
  return {
    puzzle,
    grid,
    rowU: new Int32Array(puzzle.height).fill(puzzle.width),
    colU: new Int32Array(puzzle.width).fill(puzzle.height),
    unknown: puzzle.width * puzzle.height,
    rowM: puzzle.rows.map((c) => new LineMachine(puzzle.width, c)),
    colM: puzzle.cols.map((c) => new LineMachine(puzzle.height, c)),
  };
}

function cloneCtx(ctx: Ctx): Ctx {
  return {
    puzzle: ctx.puzzle,
    grid: ctx.grid.slice(),
    rowU: ctx.rowU.slice(),
    colU: ctx.colU.slice(),
    unknown: ctx.unknown,
    rowM: ctx.rowM,
    colM: ctx.colM,
  };
}

function setCell(ctx: Ctx, x: number, y: number, v: number): void {
  const w = ctx.puzzle.width;
  const idx = y * w + x;
  if (ctx.grid[idx] === -1) {
    ctx.grid[idx] = v;
    ctx.rowU[y]--;
    ctx.colU[x]--;
    ctx.unknown--;
  }
}

// Propagate line solving to a fixed point. `seeds` are the lines to start
// from (null = all lines, used only at the root); a branch only dirties the
// lines crossing its newly set cells, so deeper nodes re-solve just those.
// Returns false on contradiction.
function propagate(ctx: Ctx, seeds: number[] | null): boolean {
  const { puzzle, grid } = ctx;
  const w = puzzle.width;
  const h = puzzle.height;
  const total = h + w;
  const queue: number[] = [];
  const inQ = new Uint8Array(total);
  const seedList = seeds ?? Array.from({ length: total }, (_, i) => i);
  for (const i of seedList) {
    if (!inQ[i]) {
      queue.push(i);
      inQ[i] = 1;
    }
  }
  let head = 0;
  const changed: number[] = [];
  while (head < queue.length) {
    const id = queue[head++]!;
    inQ[id] = 0;
    changed.length = 0;
    if (id < h) {
      // Row id.
      const m = ctx.rowM[id]!;
      m.line.set(grid.subarray(id * w, id * w + w));
      const r = solveLine(m, m.line, changed);
      if (r < 0) return false;
      if (r === 1) {
        for (const pos of changed) {
          setCell(ctx, pos, id, m.line[pos]!);
          const cid = h + pos;
          if (!inQ[cid]) {
            queue.push(cid);
            inQ[cid] = 1;
          }
        }
      }
    } else {
      // Column id - h.
      const x = id - h;
      const m = ctx.colM[x]!;
      for (let y = 0; y < h; y++) m.line[y] = grid[y * w + x]!;
      const r = solveLine(m, m.line, changed);
      if (r < 0) return false;
      if (r === 1) {
        for (const pos of changed) {
          setCell(ctx, x, pos, m.line[pos]!);
          if (!inQ[pos]) {
            queue.push(pos);
            inQ[pos] = 1;
          }
        }
      }
    }
  }
  return true;
}

// Apply a full placement (0/1 values) to one line of a cloned context.
// Returns the cells that were newly set, so the caller can seed the
// incremental propagation with just the lines crossing them.
function applyPlacement(ctx: Ctx, isRow: boolean, idx: number, values: Int8Array): [number, number][] {
  const set: [number, number][] = [];
  const put = (x: number, y: number, v: number): void => {
    const w = ctx.puzzle.width;
    if (ctx.grid[y * w + x] === -1) set.push([x, y]);
    setCell(ctx, x, y, v);
  };
  if (isRow) {
    for (let x = 0; x < ctx.puzzle.width; x++) put(x, idx, values[x]!);
  } else {
    for (let y = 0; y < ctx.puzzle.height; y++) put(idx, y, values[y]!);
  }
  return set;
}

// Seed lines for incremental propagation after setting `cells`: every line
// crossing a newly set cell, except `skipLine` (the line a placement just
// fixed — it needs no re-solving).
function seedsFor(ctx: Ctx, cells: [number, number][], skipLine: number | null): number[] {
  const h = ctx.puzzle.height;
  const seeds: number[] = [];
  const seen = new Set<number>();
  for (const [x, y] of cells) {
    if (y !== skipLine && !seen.has(y)) {
      seen.add(y);
      seeds.push(y);
    }
    const c = h + x;
    if (c !== skipLine && !seen.has(c)) {
      seen.add(c);
      seeds.push(c);
    }
  }
  return seeds;
}

// Single-cell look-ahead (probing): try each unknown cell both ways on a
// clone; when one way contradicts, the cell must take the other value.
// Repeats rounds until a full round finds nothing new. Deterministic order
// (row-major, 1 before 0) and a fixed probe budget keep the result stable.
// Returns false only when the main grid itself contradicts.
function probe(ctx: Ctx, search: Search): boolean {
  const w = ctx.puzzle.width;
  const h = ctx.puzzle.height;
  for (;;) {
    let deduced = 0;
    for (let y = 0; y < h && ctx.unknown > 0; y++) {
      for (let x = 0; x < w && ctx.unknown > 0; x++) {
        if (ctx.grid[y * w + x] !== -1) continue;
        if (search.probes >= PROBE_LIMIT_PER_INSTANCE) return true;
        if (
          lineSolveCount - search.reachStart >= search.reachLimit ||
          lineSolveCount >= GLOBAL_REACH_LIMIT
        )
          return true;
        let bad1 = false;
        let bad0 = false;
        for (const v of [1, 0]) {
          search.probes++;
          const trial = cloneCtx(ctx);
          setCell(trial, x, y, v);
          if (!propagate(trial, [y, h + x])) {
            if (v === 1) bad1 = true;
            else bad0 = true;
          }
        }
        if (bad1 && bad0) return false;
        if (bad1 || bad0) {
          const v = bad1 ? 0 : 1;
          setCell(ctx, x, y, v);
          if (!propagate(ctx, [y, h + x])) return false;
          deduced++;
        }
      }
    }
    if (deduced < PROBE_ROUND_MIN_DEDUCTIONS || ctx.unknown === 0) return true;
  }
}

function dfs(ctx: Ctx, search: Search, seeds: number[] | null, depth: number): boolean {
  if (!propagate(ctx, seeds)) return false;
  if (ctx.unknown === 0) return true;
  if (
    lineSolveCount - search.reachStart >= search.reachLimit ||
    lineSolveCount >= GLOBAL_REACH_LIMIT
  ) {
    search.aborted = true;
    return false;
  }
  if (depth === 0) {
    // Root probing: single-cell look-ahead until no more deductions.
    if (!probe(ctx, search)) return false;
    if (ctx.unknown === 0) return true;
  }
  if (ctx.unknown < search.bestUnknown) search.bestUnknown = ctx.unknown;
  if (++search.nodes > NODE_LIMIT_PER_INSTANCE) {
    search.aborted = true;
    return false;
  }
  // Branch on the line with the fewest consistent placements (deterministic
  // order: rows first, then columns, lowest index wins ties; a line with
  // fewer unknowns wins a placement-count tie). Counts are only computed
  // for lines with at most COUNT_UNKNOWN_LIMIT unknowns; when no counted
  // line is branchable, fall back to a single cell of the most constrained
  // line.
  const w = ctx.puzzle.width;
  const h = ctx.puzzle.height;
  let bestIsRow = true;
  let bestIdx = -1;
  let bestCount = Infinity;
  let bestU = Infinity;
  // Fallback: the line with the fewest unknown cells.
  let fbIsRow = true;
  let fbIdx = 0;
  let fbU = Infinity;
  for (let y = 0; y < h; y++) {
    if (ctx.rowU[y]! > 0 && ctx.rowU[y]! < fbU) {
      fbU = ctx.rowU[y]!;
      fbIsRow = true;
      fbIdx = y;
    }
    if (ctx.rowU[y]! === 0 || ctx.rowU[y]! > COUNT_UNKNOWN_LIMIT) continue;
    const m = ctx.rowM[y]!;
    m.line.set(ctx.grid.subarray(y * w, y * w + w));
    const c = countPlacements(m, m.line);
    if (c > 0 && (c < bestCount || (c === bestCount && ctx.rowU[y]! < bestU))) {
      bestCount = c;
      bestU = ctx.rowU[y]!;
      bestIsRow = true;
      bestIdx = y;
    }
  }
  for (let x = 0; x < w; x++) {
    if (ctx.colU[x]! > 0 && ctx.colU[x]! < fbU) {
      fbU = ctx.colU[x]!;
      fbIsRow = false;
      fbIdx = x;
    }
    if (ctx.colU[x]! === 0 || ctx.colU[x]! > COUNT_UNKNOWN_LIMIT) continue;
    const m = ctx.colM[x]!;
    for (let y = 0; y < h; y++) m.line[y] = ctx.grid[y * w + x]!;
    const c = countPlacements(m, m.line);
    if (c > 0 && (c < bestCount || (c === bestCount && ctx.colU[x]! < bestU))) {
      bestCount = c;
      bestU = ctx.colU[x]!;
      bestIsRow = false;
      bestIdx = x;
    }
  }
  if (bestIdx >= 0 && bestCount <= PLACEMENT_ENUM_LIMIT) {
    const m = bestIsRow ? ctx.rowM[bestIdx]! : ctx.colM[bestIdx]!;
    if (bestIsRow) {
      m.line.set(ctx.grid.subarray(bestIdx * w, bestIdx * w + w));
    } else {
      for (let y = 0; y < h; y++) m.line[y] = ctx.grid[y * w + bestIdx]!;
    }
    const placements = enumeratePlacements(m, m.line, PLACEMENT_ENUM_LIMIT);
    for (const p of placements) {
      const child = cloneCtx(ctx);
      const set = applyPlacement(child, bestIsRow, bestIdx, p);
      const skip = bestIsRow ? bestIdx : ctx.puzzle.height + bestIdx;
      if (dfs(child, search, seedsFor(child, set, skip), depth + 1)) {
        ctx.grid.set(child.grid);
        ctx.unknown = child.unknown;
        return true;
      }
      if (search.aborted) return false;
    }
    return false;
  }
  // Single-cell branch on the first unknown cell of the fallback line.
  bestIsRow = fbIsRow;
  bestIdx = fbIdx;
  let bx = -1;
  let by = -1;
  if (bestIsRow) {
    for (let x = 0; x < w; x++) {
      if (ctx.grid[bestIdx * w + x] === -1) {
        bx = x;
        by = bestIdx;
        break;
      }
    }
  } else {
    for (let y = 0; y < h; y++) {
      if (ctx.grid[y * w + bestIdx] === -1) {
        bx = bestIdx;
        by = y;
        break;
      }
    }
  }
  for (const v of [1, 0]) {
    const child = cloneCtx(ctx);
    setCell(child, bx, by, v);
    if (dfs(child, search, seedsFor(child, [[bx, by]], null), depth + 1)) {
      ctx.grid.set(child.grid);
      ctx.unknown = child.unknown;
      return true;
    }
    if (search.aborted) return false;
  }
  return false;
}

function solvePuzzle(puzzle: Puzzle): Int8Array {
  const ctx = newCtx(puzzle);
  // The global work budget is already spent: answer best-effort at once
  // (all cells unknown, rendered as '.') instead of starting new work.
  if (lineSolveCount >= GLOBAL_REACH_LIMIT) return ctx.grid;
  const cells = puzzle.width * puzzle.height;
  const search: Search = {
    nodes: 0,
    aborted: false,
    bestUnknown: cells,
    probes: 0,
    reachStart: lineSolveCount,
    reachLimit: cells <= REACH_BIG_CELLS ? REACH_LIMIT_SMALL : REACH_LIMIT_BIG,
  };
  const solvesBefore = lineSolveCount;
  dfs(ctx, search, null, 0);
  if (process.env.MAKEFUN_DEBUG) {
    console.error(
      `solved=${ctx.unknown === 0} nodes=${search.nodes} probes=${search.probes} aborted=${search.aborted} unknownLeft=${ctx.unknown} bestUnknown=${search.bestUnknown} reach=${lineSolveCount - solvesBefore} totalReach=${lineSolveCount}`,
    );
  }
  return ctx.grid;
}

main();
