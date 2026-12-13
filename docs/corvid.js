"use strict";

// Corvid in the browser: the RackZero network (exported by scripts/export_corvid_web.py)
// plus the same input encoding, 32-move shortlist and move choice as the Python agent
// (rackzero.features, rackzero.models.networks, rackzero.search). Moves are chosen by the
// network's predicted spread (Q head). With the bag empty, every shortlisted move is
// played out to the end of the game by the network for both sides (the opponent's rack
// is then known), as in Python's endgame playout. The opponent rack belief is the
// uniform prior over unseen tiles; the Python agent also tracks a particle filter.

import { createCandidateGenerator } from "./agents.js";
import { createTile } from "./engine.js";

const ALPHABET = "ABCDEFGHIJKLMNOPQRSTUVWXYZ?";
const DISTRIBUTION = [9, 2, 2, 4, 12, 2, 3, 2, 9, 1, 1, 4, 2, 6, 8, 2, 1, 6, 4, 6, 4, 2, 2, 1, 2, 1, 2];
const POINTS = [1, 3, 3, 2, 1, 4, 2, 4, 1, 8, 5, 1, 3, 1, 1, 3, 10, 1, 1, 1, 1, 4, 4, 8, 4, 10, 0];
const VOWELS = [0, 4, 8, 14, 20];
const KINDS = ["place", "exchange", "pass"];
const CANDIDATES = 32;
const ENDGAME_REPLIES = 2;
const ENDGAME_PLIES = 40;

// ------------------------------------------------------------------ model ------------ //

export function loadCorvidModel(manifest, buffer) {
  if (manifest?.format !== "corvid-web-1") throw new Error("Unsupported Corvid model format.");
  const data = new Float32Array(buffer);
  const tensors = {};
  let total = 0;
  for (const { name, shape, offset } of manifest.tensors) {
    const size = shape.reduce((a, b) => a * b, 1);
    if (offset + size > data.length) throw new Error("Corvid weights are truncated.");
    tensors[name] = { shape, data: data.subarray(offset, offset + size) };
    total += size;
  }
  if (total !== data.length) throw new Error("Corvid weights do not match the manifest.");
  return { config: manifest.config, tensors, manifest };
}

function linear(model, name, input, relu) {
  const w = model.tensors[`${name}.w`], b = model.tensors[`${name}.b`].data;
  const [out, inp] = w.shape;
  const result = new Float32Array(out);
  for (let i = 0; i < out; i += 1) {
    let s = b[i];
    const row = i * inp;
    for (let j = 0; j < inp; j += 1) s += w.data[row + j] * input[j];
    result[i] = relu && s < 0 ? 0 : s;
  }
  return result;
}

function mlp(model, prefix, input, finalRelu = true) {
  let x = input;
  for (let i = 0; model.tensors[`${prefix}.${i}.w`]; i += 1) {
    const last = !model.tensors[`${prefix}.${i + 1}.w`];
    x = linear(model, `${prefix}.${i}`, x, !last || finalRelu);
  }
  return x;
}

// 3x3 convolution, padding 1, on [C, 15, 15] planes; bias per output channel (or null).
function conv3(input, inC, weight, outC, bias) {
  const out = new Float32Array(outC * 225);
  for (let o = 0; o < outC; o += 1) {
    const plane = out.subarray(o * 225, o * 225 + 225);
    if (bias) plane.fill(bias[o]);
    for (let i = 0; i < inC; i += 1) {
      const src = input.subarray(i * 225, i * 225 + 225);
      const k = (o * inC + i) * 9;
      for (let ky = 0; ky < 3; ky += 1) {
        const dy = ky - 1;
        const r0 = Math.max(0, -dy), r1 = Math.min(15, 15 - dy);
        for (let kx = 0; kx < 3; kx += 1) {
          const wv = weight[k + ky * 3 + kx];
          if (wv === 0) continue;
          const dx = kx - 1;
          const c0 = Math.max(0, -dx), c1 = Math.min(15, 15 - dx);
          for (let r = r0; r < r1; r += 1) {
            const dst = r * 15, from = (r + dy) * 15 + dx;
            for (let c = c0; c < c1; c += 1) plane[dst + c] += wv * src[from + c];
          }
        }
      }
    }
  }
  return out;
}

function normalizedScalars(s) {
  const [own, opp, bag, oppRack, scoreless, turn, lastScore, lastExchange, lastPlayed] = s;
  return [own / 100, opp / 100, (own - opp) / 100, bag / 100, oppRack / 7, scoreless / 6,
    turn / 100, Number(bag === 0), Number(bag < 7), lastScore / 50, lastExchange / 7, lastPlayed / 7];
}

/** Forward pass for one record (rackzero.features.encode_record layout). */
export function corvidForward(model, record) {
  const C = model.config.channels;
  const planes = new Float32Array(32 * 225);
  for (let p = 0; p < 225; p += 1) {
    const v = record.board[p];
    if (v > 0) {
      planes[(v - 1) * 225 + p] = 1;
      planes[27 * 225 + p] = 1;
    }
    if (record.blanks[p]) planes[26 * 225 + p] = 1;
  }
  planes.set(model.tensors.premiums.data, 28 * 225);
  const rackSum = record.rack.reduce((a, b) => a + b, 0);
  const rackIn = [...record.rack.map(n => n / 7), rackSum / 7];
  const beliefIn = [...record.unseen.map(n => n / 12), ...record.belief.slice(0, 27).map(n => n / 7),
    ...record.belief.slice(27)];
  const context = Float32Array.from([
    ...mlp(model, "rack", rackIn), ...mlp(model, "belief", beliefIn),
    ...mlp(model, "global", normalizedScalars(record.scalars))
  ]);
  let x = conv3(planes, 32, model.tensors["stem.w"].data, C, null);
  const ctx = linear(model, "stem_ctx", context, false);
  for (let o = 0; o < C; o += 1) {
    for (let p = o * 225; p < o * 225 + 225; p += 1) x[p] = Math.max(0, x[p] + ctx[o]);
  }
  for (let b = 0; model.tensors[`block${b}.conv1.w`]; b += 1) {
    const y = conv3(x, C, model.tensors[`block${b}.conv1.w`].data, C, model.tensors[`block${b}.conv1.b`].data);
    for (let i = 0; i < y.length; i += 1) if (y[i] < 0) y[i] = 0;
    const z = conv3(y, C, model.tensors[`block${b}.conv2.w`].data, C, model.tensors[`block${b}.conv2.b`].data);
    for (let i = 0; i < z.length; i += 1) z[i] = Math.max(0, x[i] + z[i]);
    x = z;
  }
  const pooled = new Float32Array(2 * C + context.length);
  for (let o = 0; o < C; o += 1) {
    let sum = 0, max = -Infinity;
    for (let p = o * 225; p < o * 225 + 225; p += 1) {
      sum += x[p];
      if (x[p] > max) max = x[p];
    }
    pooled[o] = sum / 225;
    pooled[C + o] = max;
  }
  pooled.set(context, 2 * C);
  const latent = mlp(model, "latent", pooled);
  const hidden = mlp(model, "value_trunk", latent);
  const value = Math.tanh(linear(model, "value", hidden, false)[0]);
  const margin = linear(model, "margin", hidden, false)[0];
  const toMove = linear(model, "latent_to_move", latent, false);

  const K = record.cand_kind.length;
  const q = new Float64Array(K), qwin = new Float64Array(K);
  const hasWin = Boolean(model.tensors["qwin.0.w"]);
  for (let k = 0; k < K; k += 1) {
    const cells = record.cand_cells[k], letters = record.cand_letters[k], blanks = record.cand_blanks[k];
    const placedPool = new Float32Array(C), wordPool = new Float32Array(C);
    let placed = 0;
    for (const cell of cells) {
      if (cell < 0) continue;
      placed += 1;
      for (let o = 0; o < C; o += 1) placedPool[o] += x[o * 225 + cell];
    }
    if (placed) for (let o = 0; o < C; o += 1) placedPool[o] /= placed;
    const length = record.cand_len[k], stride = record.cand_dir[k] === 1 ? 15 : 1;
    let wordCells = 0;
    for (let i = 0; i < Math.min(length, 15); i += 1) {
      const cell = record.cand_start[k] + i * stride;
      if (cell < 0 || cell >= 225) continue;
      wordCells += 1;
      for (let o = 0; o < C; o += 1) wordPool[o] += x[o * 225 + cell];
    }
    if (wordCells) for (let o = 0; o < C; o += 1) wordPool[o] /= wordCells;
    const spatial = linear(model, "spatial", Float32Array.from([...placedPool, ...wordPool]), false);

    const spent = Array(27).fill(0);
    letters.forEach((letter, i) => { if (letter > 0) spent[blanks[i] > 0 ? 26 : letter - 1] += 1; });
    const leave = record.rack.map((n, i) => Math.max(0, n - spent[i]));
    const vowels = VOWELS.reduce((s, i) => s + leave[i], 0);
    const consonants = leave.slice(0, 26).reduce((a, b) => a + b, 0) - vowels;
    const start = record.cand_start[k];
    const kind = record.cand_kind[k];
    const features = [
      Number(kind === 0), Number(kind === 1), Number(kind === 2), record.cand_score[k] / 50,
      placed / 7, Number(placed === 7), blanks.reduce((a, b) => a + b, 0) / 2,
      ...spent.map(n => n / 7), ...leave.map(n => n / 7), vowels / 7, consonants / 7,
      leave[26], record.cand_dir[k], Math.floor(start / 15) / 14, (start % 15) / 14,
      length / 15, Math.max(0, length - placed) / 15
    ];
    const moves = mlp(model, "move", features);
    const joint = Float32Array.from([...spatial, ...moves, ...toMove]);
    q[k] = mlp(model, "q", joint, false)[0];
    if (hasWin) qwin[k] = 1 / (1 + Math.exp(-mlp(model, "qwin", joint, false)[0]));
  }
  return { q, qwin: hasWin ? qwin : null, value, margin };
}

// ------------------------------------------------------------------ encoding --------- //

const tileIndex = tile => (tile.letter === "?" ? 26 : ALPHABET.indexOf(tile.letter));

export function rackCounts(rack) {
  const counts = Array(27).fill(0);
  for (const tile of rack) counts[tileIndex(tile)] += 1;
  return counts;
}

function unseenCounts(board, rack) {
  const unseen = DISTRIBUTION.slice();
  for (const row of board) {
    for (const tile of row) if (tile) unseen[tile.blank ? 26 : ALPHABET.indexOf(tile.letter)] -= 1;
  }
  rackCounts(rack).forEach((n, i) => { unseen[i] -= n; });
  return unseen;
}

/** Uniform opponent-rack belief: mean and P(holds >= 1) (rackzero.features.belief_summary). */
export function uniformBelief(unseen, held) {
  const size = unseen.reduce((a, b) => a + b, 0);
  const total = Math.max(1, size);
  const mean = unseen.map(n => n * held / total);
  const pAny = unseen.map(n => {
    let none = 1;
    for (let i = 0; i < held; i += 1) none *= Math.max(size - n - i, 0) / Math.max(1, size - i);
    return 1 - none;
  });
  return [...mean, ...pAny];
}

/** Used tiles of an action: counts by tile (blank = 26). */
function usedCounts(position, action) {
  const used = Array(27).fill(0);
  if (action.kind === "place") for (const p of action.placements) used[p.tile.blank ? 26 : ALPHABET.indexOf(p.tile.letter)] += 1;
  else if (action.kind === "exchange") for (const i of action.rackIndexes) used[tileIndex(position.rack[i])] += 1;
  return used;
}

/** Main word geometry of a placement (start cell, direction 0 = across / 1 = down, length). */
function mainWord(board, placements) {
  const occupied = (r, c) => r >= 0 && c >= 0 && r < 15 && c < 15
    && (board[r][c] || placements.some(p => p.row === r && p.col === c));
  let dir;
  if (placements.length > 1) dir = placements[0].row === placements[1].row ? 0 : 1;
  else {
    const { row, col } = placements[0];
    dir = occupied(row, col - 1) || occupied(row, col + 1) ? 0 : 1;
  }
  const [dr, dc] = dir === 0 ? [0, 1] : [1, 0];
  const first = placements.reduce((a, p) => (dir === 0 ? (p.col < a.col ? p : a) : (p.row < a.row ? p : a)));
  let r = first.row, c = first.col;
  while (occupied(r - dr, c - dc)) { r -= dr; c -= dc; }
  const start = r * 15 + c;
  let length = 0;
  while (occupied(r, c)) { length += 1; r += dr; c += dc; }
  return { start, dir, length };
}

/**
 * The network record for a position and candidate actions.
 * position: { board, rack, scores: [own, opp], bagSize, opponentRackSize, scorelessTurns,
 *             turn, lastOpponent: { score, exchangeCount, played } | null }
 */
export function encodeRecord(position, actions) {
  const board = new Array(225).fill(0), blanks = new Array(225).fill(0);
  position.board.forEach((row, r) => row.forEach((tile, c) => {
    if (!tile) return;
    board[r * 15 + c] = ALPHABET.indexOf(tile.letter) + 1;
    blanks[r * 15 + c] = Number(Boolean(tile.blank));
  }));
  const unseen = unseenCounts(position.board, position.rack);
  const last = position.lastOpponent;
  const record = {
    board, blanks, rack: rackCounts(position.rack), unseen,
    belief: uniformBelief(unseen, position.opponentRackSize),
    scalars: [position.scores[0], position.scores[1], position.bagSize, position.opponentRackSize,
      position.scorelessTurns, position.turn, last ? last.score : 0, last ? last.exchangeCount : 0,
      last ? last.played : 0],
    cand_cells: [], cand_letters: [], cand_blanks: [], cand_start: [], cand_dir: [], cand_len: [],
    cand_kind: [], cand_score: []
  };
  for (const action of actions) {
    const cells = Array(7).fill(-1), letters = Array(7).fill(0), blank = Array(7).fill(0);
    let start = 0, dir = 0, length = 0;
    if (action.kind === "place") {
      ({ start, dir, length } = mainWord(position.board, action.placements));
      const ordered = action.placements.slice().sort((a, b) => (a.row - b.row) || (a.col - b.col));
      ordered.forEach((p, slot) => {
        cells[slot] = p.row * 15 + p.col;
        letters[slot] = ALPHABET.indexOf(p.tile.letter) + 1;
        blank[slot] = Number(Boolean(p.tile.blank));
      });
    } else if (action.kind === "exchange") {
      action.rackIndexes.map(i => tileIndex(position.rack[i])).sort((a, b) => a - b)
        .forEach((t, slot) => { letters[slot] = t + 1; });
    }
    record.cand_cells.push(cells);
    record.cand_letters.push(letters);
    record.cand_blanks.push(blank);
    record.cand_start.push(start);
    record.cand_dir.push(dir);
    record.cand_len.push(length);
    record.cand_kind.push(KINDS.indexOf(action.kind));
    record.cand_score.push(action.kind === "place" ? action.score : 0);
  }
  return record;
}

// ------------------------------------------------------------------ shortlist -------- //

function leaveValue(leave) {
  let vowels = 0, consonants = 0, points = 0, duplicates = 0;
  for (let i = 0; i < 27; i += 1) {
    points += leave[i] * POINTS[i];
    if (i < 26) {
      if (VOWELS.includes(i)) vowels += leave[i]; else consonants += leave[i];
      duplicates += Math.max(leave[i] - 1, 0);
    }
  }
  return 5 * leave[26] + 2 * leave[18] - 0.5 * points - Math.abs(vowels - consonants) - duplicates;
}

/** rackzero.search.shortlist(mode="mixed"): 16 best by score, then best by score + leave. */
export function shortlist(position, actions, limit = CANDIDATES) {
  if (actions.length <= limit) return actions;
  const score = a => (a.kind === "place" ? a.score : 0);
  const order = actions.map((_, i) => i);
  const keep = order.slice().sort((a, b) => score(actions[b]) - score(actions[a]) || a - b).slice(0, limit >> 1);
  const rack = rackCounts(position.rack);
  const equity = actions.map(a => {
    const used = usedCounts(position, a);
    return score(a) + leaveValue(rack.map((n, i) => n - used[i]));
  });
  const chosen = new Set(keep);
  for (const i of order.slice().sort((a, b) => equity[b] - equity[a] || a - b)) {
    if (keep.length >= limit) break;
    if (!chosen.has(i)) { keep.push(i); chosen.add(i); }
  }
  const mandatory = actions.map((a, i) => (a.kind === "pass" ? i : -1)).filter(i => i >= 0);
  let biggest = -1;
  actions.forEach((a, i) => {
    if (a.kind === "exchange" && (biggest < 0 || a.rackIndexes.length > actions[biggest].rackIndexes.length)) biggest = i;
  });
  if (biggest >= 0) mandatory.push(biggest);
  for (const index of mandatory) {
    if (keep.includes(index)) continue;
    for (let j = keep.length - 1; j >= 0; j -= 1) {
      if (!mandatory.includes(keep[j])) { keep[j] = index; break; }
    }
  }
  return keep.sort((a, b) => a - b).map(i => actions[i]);
}

// ------------------------------------------------------------------ endgame ---------- //

// Bag empty: both racks are known. A small exact simulator of the site's rules.
function applyAction(world, action) {
  const mover = world.toMove, other = 1 - mover;
  const next = {
    board: world.board.map(row => row.slice()), racks: world.racks.map(r => r.slice()),
    scores: world.scores.slice(), scoreless: world.scoreless, turn: world.turn + 1,
    toMove: other, last: world.last.slice(), over: false
  };
  if (action.kind === "place") {
    for (const p of action.placements) next.board[p.row][p.col] = { ...p.tile };
    const used = new Set(action.placements.map(p => p.rackIndex));
    next.racks[mover] = next.racks[mover].filter((_, i) => !used.has(i));
    next.scores[mover] += action.score;
    next.scoreless = action.score === 0 ? next.scoreless + 1 : 0;
    next.last[mover] = { score: action.score, exchangeCount: 0, played: action.placements.length };
    if (next.racks[mover].length === 0) {
      const left = next.racks[other].reduce((s, t) => s + (t.points ?? POINTS[tileIndex(t)]), 0);
      next.scores[other] -= left;
      next.scores[mover] += left;
      next.over = true;
      return next;
    }
  } else {
    next.scoreless += 1;
    next.last[mover] = { score: 0, exchangeCount: 0, played: 0 };
  }
  if (next.scoreless >= 6) {
    next.racks.forEach((rack, i) => { next.scores[i] -= rack.reduce((s, t) => s + (t.points ?? POINTS[tileIndex(t)]), 0); });
    next.over = true;
  }
  return next;
}

function worldPosition(world) {
  const p = world.toMove;
  return {
    board: world.board, rack: world.racks[p], bagSize: 0,
    scores: [world.scores[p], world.scores[1 - p]], opponentRackSize: world.racks[1 - p].length,
    scorelessTurns: world.scoreless, turn: world.turn, lastOpponent: world.last[1 - p]
  };
}

// ------------------------------------------------------------------ agent ------------ //

export function createCorvidAgent(dictionary, model, { endgame = true } = {}) {
  const generate = createCandidateGenerator(dictionary);
  let evaluations = 0;

  function ranked(position) {
    const actions = shortlist(position, generate(position));
    const out = corvidForward(model, encodeRecord(position, actions));
    evaluations += 1;
    return { actions, q: out.q, qwin: out.qwin };
  }
  const argmax = values => values.reduce((best, v, i) => (v > values[best] ? i : best), 0);

  function playout(world, root) {
    for (let ply = 0; ply < ENDGAME_PLIES && !world.over; ply += 1) {
      const { actions, q } = ranked(worldPosition(world));
      world = applyAction(world, actions[argmax(q)]);
    }
    return world.scores[root] - world.scores[1 - root];
  }

  function endgameChoice(position, actions) {
    // Opponent rack = every unseen tile (the bag is empty).
    const unseen = unseenCounts(position.board, position.rack);
    const theirs = [];
    unseen.forEach((n, i) => { for (let j = 0; j < n; j += 1) theirs.push(createTile(ALPHABET[i])); });
    const root = {
      board: position.board, racks: [position.rack, theirs], scores: position.scores.slice(),
      scoreless: position.scorelessTurns, turn: position.turn, toMove: 0,
      last: [null, position.lastOpponent], over: false
    };
    const finals = actions.map(action => {
      const after = applyAction(root, action);
      if (after.over) return after.scores[0] - after.scores[1];
      const replies = ranked(worldPosition(after));
      const top = Array.from(replies.q, (v, i) => i).sort((a, b) => replies.q[b] - replies.q[a] || a - b)
        .slice(0, ENDGAME_REPLIES);
      return Math.min(...top.map(j => playout(applyAction(after, replies.actions[j]), 0)));
    });
    return argmax(finals);
  }

  const agent = position => {
    evaluations = 0;
    const { actions, q } = ranked(position);
    let index = argmax(q);
    if (endgame && position.bagSize === 0 && actions.length > 1) index = endgameChoice(position, actions);
    return actions[index];
  };
  agent.stats = () => ({ evaluations });
  return agent;
}
