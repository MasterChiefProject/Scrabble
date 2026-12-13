// Parity of the browser Corvid port (docs/corvid.js) with the Python agent.
// Cases come from: python scripts/export_corvid_web.py ... --cases tests/web/fixtures/corvid_cases.json
import test from "node:test";
import assert from "node:assert/strict";
import { existsSync, readFileSync } from "node:fs";
import {
  corvidForward, encodeRecord, loadCorvidModel, shortlist
} from "../../docs/corvid.js";
import { createAssignedBlank, createTile } from "../../docs/engine.js";

const ALPHABET = "ABCDEFGHIJKLMNOPQRSTUVWXYZ?";
const ROOT = new URL("../../", import.meta.url);
const CASES = process.env.CORVID_CASES || new URL("tests/web/fixtures/corvid_cases.json", ROOT).pathname;
const MODEL = new URL("docs/models/corvid-it50", ROOT).pathname;

function position(c) {
  const board = Array.from({ length: 15 }, (_, r) => Array.from({ length: 15 }, (_, col) => {
    const v = c.board[r * 15 + col];
    if (!v) return null;
    return c.blanks[r * 15 + col] ? createAssignedBlank(ALPHABET[v - 1]) : createTile(ALPHABET[v - 1]);
  }));
  const rack = [];
  c.rack.forEach((n, i) => { for (let j = 0; j < n; j += 1) rack.push(createTile(ALPHABET[i])); });
  const s = c.scalars;
  return {
    board, rack, scores: [s[0], s[1]], bagSize: s[2], opponentRackSize: s[3], scorelessTurns: s[4],
    turn: s[5], lastOpponent: s[6] || s[7] || s[8] ? { score: s[6], exchangeCount: s[7], played: s[8] } : null
  };
}

function action(pos, m) {
  const free = pos.rack.map((t, i) => i);
  const take = letter => {
    const k = free.findIndex(i => pos.rack[i].letter === letter);
    assert.ok(k >= 0, `rack lacks ${letter}`);
    return free.splice(k, 1)[0];
  };
  if (m.kind === "pass") return { kind: "pass" };
  if (m.kind === "exchange") return { kind: "exchange", rackIndexes: [...m.exchange].map(take) };
  const [dr, dc] = m.dir === 0 ? [0, 1] : [1, 0];
  const placements = [];
  [...m.word].forEach((letter, i) => {
    const row = m.row + dr * i, col = m.col + dc * i;
    if (pos.board[row][col]) return;
    const blank = m.blanks.includes(i);
    const rackIndex = take(blank ? "?" : letter);
    placements.push({ row, col, rackIndex, tile: blank ? createAssignedBlank(letter) : { ...pos.rack[rackIndex] } });
  });
  return { kind: "place", placements, score: m.score };
}

const key = m => JSON.stringify([m.kind, m.row, m.col, m.dir, m.word, m.blanks, [...m.exchange].sort().join("")]);

test("Corvid port matches the Python encoding, shortlist and network", { skip: !existsSync(CASES) }, () => {
  const manifest = JSON.parse(readFileSync(`${MODEL}.json`, "utf8"));
  const buffer = readFileSync(`${MODEL}.bin`);
  const model = loadCorvidModel(manifest, buffer.buffer.slice(buffer.byteOffset, buffer.byteOffset + buffer.byteLength));
  const cases = JSON.parse(readFileSync(CASES, "utf8"));
  let maxErr = 0;
  for (const c of cases) {
    const pos = position(c);
    const legal = c.legal.map(m => ({ ...action(pos, m), source: m }));
    const short = shortlist(pos, legal);
    assert.deepEqual(short.map(a => key(a.source)).sort(), c.shortlist.map(key).sort(), "shortlist differs");
    // Encode in Python's shortlist order so outputs line up.
    const ordered = c.shortlist.map(m => legal.find(a => key(a.source) === key(m)));
    const record = encodeRecord(pos, ordered);
    for (const field of ["board", "blanks", "rack", "unseen", "scalars", "cand_kind", "cand_score",
      "cand_start", "cand_dir", "cand_len", "cand_cells", "cand_blanks"]) {
      assert.deepEqual(record[field], c.record[field].map(v => (Array.isArray(v) ? v.map(Number) : Number(v))), field);
    }
    record.belief.forEach((v, i) => assert.ok(Math.abs(v - c.record.belief[i]) < 1e-5, "belief"));
    const out = corvidForward(model, record);
    out.q.forEach((v, i) => { maxErr = Math.max(maxErr, Math.abs(v - c.out.q[i])); });
    assert.ok(Math.abs(out.value - c.out.value) < 1e-3, "value");
    const best = a => a.reduce((b, v, i) => (v > a[b] ? i : b), 0);
    assert.equal(best(Array.from(out.q)), best(c.out.q), "chosen move");
  }
  assert.ok(maxErr < 1e-3, `max |dQ| ${maxErr}`);
  console.log(`${cases.length} positions, max |dQ| = ${maxErr.toExponential(2)}`);
});
