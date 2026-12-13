"use strict";

import { BOARD_SIZE, PREMIUMS, TILE_DEFINITIONS } from "./engine.js";

const THEME_KEY = "masterchief-scrabble-theme";
const $ = id => document.getElementById(id);

let record = null;
let view = 0;           // 0 = start position, k = after the k-th ply
let names = ["", ""];

function escapeHtml(value) {
  return String(value).replace(/[&<>"']/g, ch => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[ch]));
}

function premiumClass(type) {
  return { DL: "premium-dl", TL: "premium-tl", DW: "premium-dw", TW: "premium-tw", CENTER: "premium-center" }[type] || "";
}
function premiumLabel(type) {
  return { DL: "DL", TL: "TL", DW: "DW", TW: "TW", CENTER: "★" }[type] || "";
}
function points(letter) {
  return TILE_DEFINITIONS[letter]?.points ?? 0;
}

function snapshot(v) {
  return v === 0 ? record.start : record.plies[v - 1].after;
}

function tileFace(ch) {
  const blank = ch === "?" || ch === ch.toLowerCase();
  const letter = ch === "?" ? "_" : ch.toUpperCase();
  const pts = blank ? 0 : points(letter);
  return `<span>${escapeHtml(letter)}</span><span class="tile-points">${pts}</span>${blank ? '<span class="blank-mark">BLANK</span>' : ""}`;
}

function renderBoard() {
  const board = snapshot(view).board;
  const prev = view > 0 ? snapshot(view - 1).board : null;
  const el = $("board");
  el.innerHTML = "";
  for (let r = 0; r < BOARD_SIZE; r += 1) {
    for (let c = 0; c < BOARD_SIZE; c += 1) {
      const cell = document.createElement("div");
      const premium = PREMIUMS[r][c];
      cell.className = `cell ${premiumClass(premium)}`.trim();
      cell.setAttribute("role", "gridcell");
      const ch = board[r][c];
      if (ch !== ".") {
        const fresh = prev && prev[r][c] === ".";
        cell.innerHTML = `<span class="board-tile${fresh ? " new" : ""}">${tileFace(ch)}</span>`;
        cell.setAttribute("aria-label", `${ch.toUpperCase()} at row ${r + 1}, column ${c + 1}${fresh ? ", just played" : ""}`);
      } else {
        cell.innerHTML = premium ? `<span class="premium-label">${premiumLabel(premium)}</span>` : "";
      }
      el.appendChild(cell);
    }
  }
}

function rackHtml(letters, marks = null) {
  const tiles = letters.split("");
  let html = "";
  for (let i = 0; i < 7; i += 1) {
    const ch = tiles[i];
    if (!ch) { html += '<span class="rack-tile empty"></span>'; continue; }
    const cls = marks ? (marks[i] ? " kept" : " gone") : "";
    html += `<span class="rack-tile${cls}">${tileFace(ch)}</span>`;
  }
  return `<div class="rack">${html}</div>`;
}

/** Marks which tiles of `rack` survive into `kept` (multiset match). */
function keptMarks(rack, kept) {
  const pool = kept.split("");
  return rack.split("").map(ch => {
    const i = pool.indexOf(ch);
    if (i < 0) return false;
    pool.splice(i, 1);
    return true;
  });
}

function minus(rack, removed) {
  const pool = rack.split("");
  removed.split("").forEach(ch => { const i = pool.indexOf(ch); if (i >= 0) pool.splice(i, 1); });
  return pool.join("");
}

function signed(x) {
  return `${x > 0 ? "+" : x < 0 ? "−" : ""}${Math.abs(x)}`;
}

/** Move text without the trailing score ("H7 KAVA 22" -> "H7 KAVA"). */
function moveText(ply) {
  return ply.kind === "place" ? ply.move.replace(/ \d+$/, "") : ply.move;
}

function whoLabel(ply) {
  if (ply.who === "ours") return names[record.ours];
  if (ply.who === "quackle") return names[1 - record.ours];
  return `${names[ply.player]} (self-play setup)`;
}

function renderScores() {
  const s = snapshot(view);
  const el = $("scoreboard");
  el.innerHTML = "";
  [0, 1].forEach(p => {
    const row = document.createElement("div");
    const over = view === record.plies.length;
    row.className = `player-score${!over && s.to_move === p ? " current" : ""}`;
    row.innerHTML = `<span>${escapeHtml(names[p])}</span><strong>${s.scores[p]}</strong>`;
    el.appendChild(row);
  });
  $("bag-count").textContent = s.bag;
}

function renderRacks() {
  const s = snapshot(view);
  const over = view === record.plies.length;
  $("rack-player").textContent = over ? "Game over" : `${names[s.to_move]} to move`;
  $("racks").innerHTML = [record.ours, 1 - record.ours].map(p => `
    <div class="rack-row">
      <div class="rack-row-label"><strong>${escapeHtml(names[p])}</strong><span>${s.racks[p].length} tiles</span></div>
      ${rackHtml(s.racks[p])}
    </div>`).join("");
}

function renderDecision() {
  const key = record.key;
  const panel = $("decision-panel");
  const show = view === key.ply || view === key.ply + 1;
  panel.hidden = !show;
  if (!show) return;
  const played = record.plies[key.ply];
  const theirs = key.quackle[0].move;
  const theirKeep = theirs.startsWith("exchange ") ? minus(key.rack, theirs.slice(9)) : "";
  const alt = key.ours_alt;
  const ourAlts = alt ? `<p class="help">Corvid's rating of ${escapeHtml(alt.label)}: ${signed(alt.q)} pts${alt.win != null ? ` · ${(100 * alt.win).toFixed(0)}% to win` : ""} (#${alt.rank} of its candidates).</p>` : "";
  const ourWin = key.ours[0].win != null ? ` · ${(100 * key.ours[0].win).toFixed(0)}% to win` : "";
  $("decision").innerHTML = `
    <div class="choice ours">
      <div class="choice-head"><strong>${escapeHtml(names[record.ours])}</strong><span>played</span></div>
      <div class="choice-move">${escapeHtml(moveText(played))} <small>${played.score} pts</small></div>
      <div class="choice-head"><span>keeps <strong>${escapeHtml(played.leave.split("").join(" ") || "nothing")}</strong></span><span>value ${signed(key.ours[0].q)} pts${ourWin}</span></div>
      ${rackHtml(key.rack, keptMarks(key.rack, played.leave))}
      ${ourAlts}
    </div>
    <div class="choice theirs">
      <div class="choice-head"><strong>Quackle championship (${record.quackle_seconds} s)</strong><span>would play</span></div>
      <div class="choice-move">${escapeHtml(theirs)}</div>
      <div class="choice-head"><span>keeps <strong>${escapeHtml(theirKeep.split("").join(" ") || "—")}</strong></span><span>equity ${key.quackle[0].equity}</span></div>
      ${theirKeep ? rackHtml(key.rack, keptMarks(key.rack, theirKeep)) : ""}
    </div>
    <p class="help">Outlined tiles stay on the rack; faded tiles are played or thrown back.</p>`;
}

function renderNote() {
  const story = record.story || {};
  const notes = story.notes || {};
  let text = notes[String(view)];
  if (!text) {
    if (view === 0) text = story.intro || "Start of the game.";
    else if (view === record.plies.length) text = story.ending || "Game over.";
    else {
      const ply = record.plies[view - 1];
      text = `<p>${escapeHtml(whoLabel(ply))} played <strong>${escapeHtml(moveText(ply))}</strong>${ply.kind === "place" ? ` for ${ply.score}` : ""}.</p>`;
    }
  }
  $("note").innerHTML = text;
  $("note-label").textContent = view === record.key.ply ? "THE DECISION" : "WHAT'S HAPPENING";
}

function renderHistory() {
  const el = $("history");
  el.innerHTML = "";
  record.plies.forEach((ply, i) => {
    const li = document.createElement("li");
    const cls = ply.who === "ours" ? "who-ours" : ply.who === "quackle" ? "who-theirs" : "";
    li.innerHTML = `<strong class="${cls}">${escapeHtml(whoLabel(ply))}</strong> ${escapeHtml(moveText(ply))} <span class="score">${ply.kind === "place" ? "+" + ply.score : ""}</span> <span>${ply.after.scores[0]}–${ply.after.scores[1]}</span>`;
    if (i + 1 === view) li.classList.add("current");
    if (i === record.key.ply) li.classList.add("key");
    li.addEventListener("click", () => go(i + 1));
    el.appendChild(li);
  });
  el.querySelector(".current")?.scrollIntoView({ block: "nearest" });
}

function render() {
  const n = record.plies.length;
  $("step-label").textContent = `MOVE ${view} OF ${n}`;
  if (view === 0) $("turn-title").textContent = "Start";
  else {
    const ply = record.plies[view - 1];
    $("turn-title").textContent = `${whoLabel(ply)}: ${moveText(ply)}${ply.kind === "place" ? ` (${ply.score})` : ""}`;
  }
  $("first").disabled = $("prev").disabled = view === 0;
  $("next").disabled = $("last").disabled = view === n;
  renderBoard();
  renderScores();
  renderNote();
  renderDecision();
  renderRacks();
  renderHistory();
}

function go(v) {
  view = Math.max(0, Math.min(record.plies.length, v));
  render();
}

async function load(file) {
  const res = await fetch(`examples/${file}`);
  if (!res.ok) throw new Error(`${file}: HTTP ${res.status}`);
  record = await res.json();
  names = record.names || ["Player 1", "Player 2"];
  const story = record.story || {};
  $("replay-title").textContent = story.title || "Game replay";
  $("replay-subtitle").textContent = story.subtitle || "";
  document.title = `${story.title || "Game replay"} | Corvid`;
  go(record.key.ply);
}

async function init() {
  const theme = (() => { try { return localStorage.getItem(THEME_KEY); } catch { return null; } })() || "dark";
  const apply = t => {
    document.documentElement.dataset.theme = t;
    try { localStorage.setItem(THEME_KEY, t); } catch { /* ignore */ }
    $("theme-toggle").textContent = t === "dark" ? "Light mode" : "Dark mode";
  };
  apply(theme);
  $("theme-toggle").addEventListener("click", () => apply(document.documentElement.dataset.theme === "dark" ? "light" : "dark"));

  $("first").addEventListener("click", () => go(0));
  $("prev").addEventListener("click", () => go(view - 1));
  $("next").addEventListener("click", () => go(view + 1));
  $("last").addEventListener("click", () => go(record.plies.length));
  $("jump-key").addEventListener("click", () => go(record.key.ply));
  document.addEventListener("keydown", e => {
    if (!record || e.target.closest("select")) return;
    if (e.key === "ArrowRight") go(view + 1);
    if (e.key === "ArrowLeft") go(view - 1);
  });

  const list = await (await fetch("examples/index.json")).json();
  const select = $("example-select");
  select.innerHTML = list.map(x => `<option value="${escapeHtml(x.file)}">${escapeHtml(x.label)}</option>`).join("");
  const wanted = new URLSearchParams(location.search).get("game");
  const first = list.find(x => x.file === wanted) || list[0];
  select.value = first.file;
  select.addEventListener("change", () => {
    history.replaceState(null, "", `?game=${encodeURIComponent(select.value)}`);
    load(select.value).catch(err => { $("replay-subtitle").textContent = err.message; });
  });
  if (list.length < 2) select.hidden = true;
  await load(first.file);
}

init().catch(err => { $("replay-subtitle").textContent = `Could not load replay: ${err.message}`; });
