"use strict";

const $ = (s, r = document) => r.querySelector(s);

function el(tag, attrs = {}, ...kids) {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (v == null || v === false) continue;
    if (k === "class") e.className = v;
    else if (k.startsWith("on")) e.addEventListener(k.slice(2), v);
    else if (k === "html") e.innerHTML = v;
    else e.setAttribute(k, v === true ? "" : v);
  }
  for (const k of kids.flat()) if (k != null && k !== false) e.append(k.nodeType ? k : document.createTextNode(k));
  return e;
}

const fmtT = (t) => {
  if (t == null) return "";
  const m = Math.floor(t / 60), s = t - m * 60;
  return `${m}:${s.toFixed(1).padStart(4, "0")}`;
};
const slotName = (s) => (s >= 0 ? `slot ${s + 1}` : "a refilled slot");
const pct = (x) => `${Math.round(x * 100)}%`;

// ---------------------------------------------------------------- board

function renderBoard(grid, opt = {}) {
  const placed = new Set((opt.placed || []).map(([r, c]) => `${r},${c}`));
  const rows = new Set(opt.clearedRows || []), cols = new Set(opt.clearedCols || []);
  const b = el("div", { class: "board" + (opt.editable ? " editable" : "") });
  b.append(el("span", { class: "lbl" }));
  for (let c = 0; c < 8; c++) b.append(el("span", { class: "lbl" }, String(c + 1)));
  for (let r = 0; r < 8; r++) {
    b.append(el("span", { class: "lbl" }, String(r + 1)));
    for (let c = 0; c < 8; c++) {
      const v = grid[r][c];
      let cls = "cell";
      if (placed.has(`${r},${c}`)) cls += " p";
      else if (v === 1) cls += " f";
      else if (v < 0) cls += " u";
      if (rows.has(r) || cols.has(c)) cls += " c";
      const cell = el("span", { class: cls });
      if (opt.editable) cell.addEventListener("click", () => opt.onToggle(r, c));
      b.append(cell);
    }
  }
  return el("div", { class: "board-frame" }, b);
}

function renderPiece(rows) {
  const w = Math.max(...rows.map((r) => r.length));
  const p = el("div", { class: "piece", style: `grid-template-columns: repeat(${w}, 12px)` });
  for (const r of rows) for (let c = 0; c < w; c++) p.append(el("i", { class: r[c] === "#" ? "f" : "" }));
  return p;
}

function renderTray(tray, opt = {}) {
  const used = new Set(opt.used || []);
  const t = el("div", { class: "tray" });
  tray.forEach((rows, i) => {
    const cls = "slot" + (used.has(i) ? " used" : "") + (opt.hl === i ? " hl" : "") +
      (opt.disabled && opt.disabled[i] ? " dis" : "");
    t.append(el("div", { class: cls }, el("span", { class: "sn" }, String(i + 1)), rows ? renderPiece(rows) : ""));
  });
  return t;
}

function lineText(step) {
  const [r, c] = step.anchor;
  const clears = [];
  if (step.cleared_rows.length) clears.push(`row${step.cleared_rows.length > 1 ? "s" : ""} ${step.cleared_rows.map((x) => x + 1).join(", ")}`);
  if (step.cleared_cols.length) clears.push(`column${step.cleared_cols.length > 1 ? "s" : ""} ${step.cleared_cols.map((x) => x + 1).join(", ")}`);
  return `${slotName(step.slot)} at row ${r + 1}, column ${c + 1}` + (clears.length ? ` — clears ${clears.join(" and ")}` : "");
}

// Step through a line: start, each placement (footprint + cleared lines), result.
function stepper(startBoard, tray, steps, opts = {}) {
  const node = $("#tpl-stepper").content.firstElementChild.cloneNode(true);
  const frames = [{ grid: startBoard, caption: opts.startCaption || "Starting position", used: [], hl: null }];
  const used = [];
  steps.forEach((s, k) => {
    const g = s.board_before.map((row) => row.slice());
    frames.push({
      grid: g, placed: s.placed, rows: s.cleared_rows, cols: s.cleared_cols,
      caption: `Move ${k + 1}: ${lineText(s)}`, used: used.slice(), hl: s.slot,
    });
    used.push(s.slot);
  });
  if (steps.length) {
    frames.push({ grid: steps[steps.length - 1].board_after, caption: opts.endCaption || "Result", used: used.slice(), hl: null });
  }
  let i = opts.startAt ?? (steps.length ? 1 : 0);
  const wrap = $(".board-wrap", node), cap = $(".caption", node), cnt = $(".count", node);
  const prev = $(".prev", node), next = $(".next", node);
  function draw() {
    const f = frames[i];
    wrap.replaceChildren(
      renderBoard(f.grid, { placed: f.placed, clearedRows: f.rows, clearedCols: f.cols }),
      renderTray(tray, { used: f.used, hl: f.hl, disabled: opts.disabled }),
    );
    cap.textContent = f.caption;
    cnt.textContent = `${i + 1} / ${frames.length}`;
    prev.disabled = i === 0;
    next.disabled = i === frames.length - 1;
  }
  const go = (d) => { i = Math.min(frames.length - 1, Math.max(0, i + d)); draw(); };
  prev.onclick = () => go(-1);
  next.onclick = () => go(1);
  // Swipe left/right over the board to step, like flicking through photos.
  let touch = null;
  node.addEventListener("touchstart", (e) => {
    touch = e.touches.length === 1 ? { x: e.touches[0].clientX, y: e.touches[0].clientY } : null;
  }, { passive: true });
  node.addEventListener("touchend", (e) => {
    if (!touch) return;
    const dx = e.changedTouches[0].clientX - touch.x, dy = e.changedTouches[0].clientY - touch.y;
    touch = null;
    if (Math.abs(dx) > 40 && Math.abs(dx) > 1.5 * Math.abs(dy)) go(dx < 0 ? 1 : -1);
  });
  draw();
  return node;
}

// ---------------------------------------------------------------- advice

function renderAdvice(adv, title = "Best move") {
  const box = el("div", { class: "advice" });
  if (adv.status === "ok") {
    const alts = adv.alternatives || [];
    // The line on show: -1 is the recommended one, otherwise an index into alts.
    const shown = el("div", {});
    const items = [];
    function show(k, scroll = true) {
      const line = k < 0 ? adv.recommended : alts[k].line;
      const e = k < 0 ? adv.estimate : alts[k].estimate;
      const head = el("div", { class: "adv-head" }, el("h2", {}, k < 0 ? title : `Other good line ${k + 1}`),
        k < 0 ? null : el("button", { type: "button", onclick: () => show(-1) }, "Back to best move"));
      shown.replaceChildren(
        head,
        k < 0 ? el("p", { class: "verdict good" }, adv.message)
          : el("p", { class: "verdict" }, "This also gets the whole tray placed. Compare the odds below with the best move's."),
        stepper(adv.board, adv.tray, line.steps, { endCaption: "After the whole tray" }),
        el("h3", {}, "How likely you survive"),
        el("p", {},
          el("span", { class: "stat" }, `Complete this tray: yes`),
          el("span", { class: "stat" }, `Next ${adv.horizon} trays (simple strategy): ${pct(e.survive)} (${pct(e.low)}–${pct(e.high)})`),
          el("span", { class: "stat" }, `avg ${e.mean_trays.toFixed(1)} of ${adv.horizon} trays`),
        ),
        el("p", { class: "muted small" }, adv.estimate_note),
      );
      items.forEach((it, j) => it.classList.toggle("on", j === k));
      if (scroll) head.scrollIntoView({ block: "nearest", behavior: "smooth" });
    }
    box.append(shown);
    if (alts.length) {
      const d = el("details", {}, el("summary", {}, `${alts.length} other good line${alts.length > 1 ? "s" : ""}`),
        el("p", { class: "muted small" }, "Tap one to step through it."));
      alts.forEach((a, k) => {
        const it = el("button", { type: "button", class: "alt", onclick: () => show(k) },
          el("strong", {}, `${k + 1}. `), a.line.steps.map(lineText).join(" → "),
          el("br"), el("span", { class: "muted" }, `survives next ${adv.horizon}: ${pct(a.estimate.survive)}, avg ${a.estimate.mean_trays.toFixed(1)} trays`));
        items.push(it);
        d.append(it);
      });
      box.append(d);
    }
    show(-1, false);
  } else if (adv.status === "tray_impossible") {
    box.append(
      el("h2", {}, title),
      el("p", { class: "verdict bad" }, adv.message),
      stepper(adv.board, adv.tray, adv.recommended.steps, { endCaption: "Best you can do" }),
    );
    for (const l of adv.limits || []) {
      box.append(el("p", { class: "small muted" }, `The piece in slot ${l.slot + 1} then has ${l.legal_placements} legal places.`));
    }
  } else {
    box.append(el("h2", {}, title), el("p", { class: "verdict bad" }, adv.message || "No advice."));
  }
  if (adv.search) box.append(el("p", { class: "muted small" },
    `Searched ${adv.search.nodes.toLocaleString()} placements in ${adv.search.seconds}s${adv.search.exhaustive ? " (all of them)" : " (time limit hit)"}.`));
  return box;
}

// ---------------------------------------------------------------- image review

function trimPiece(g) {
  const cells = [];
  g.forEach((row, r) => row.forEach((v, c) => v && cells.push([r, c])));
  if (!cells.length) return null;
  const r0 = Math.min(...cells.map((x) => x[0])), r1 = Math.max(...cells.map((x) => x[0]));
  const c0 = Math.min(...cells.map((x) => x[1])), c1 = Math.max(...cells.map((x) => x[1]));
  const out = [];
  for (let r = r0; r <= r1; r++) {
    let s = "";
    for (let c = c0; c <= c1; c++) s += g[r][c] ? "#" : ".";
    out.push(s);
  }
  return out;
}

function pieceGrid(rows) {
  const g = Array.from({ length: 5 }, () => Array(5).fill(0));
  (rows || []).forEach((row, r) => [...row].forEach((ch, c) => { if (ch === "#" && r < 5 && c < 5) g[r][c] = 1; }));
  return g;
}

function showImage(res, root, opts = {}) {
  const obs = res.observation;
  const state = {
    board: obs.board.map((r) => r.slice()),
    tray: obs.slots.map((s) => pieceGrid(s.piece)),
    editing: !!res.needs_correction,
    // When the screenshot was read cleanly the advice is what matters; the position stays
    // folded away behind a button for the rare case it needs checking or fixing.
    shown: !res.advice || !!res.needs_correction,
  };
  const card = el("div", { class: "card" });
  const adviceBox = el("div", {});
  const positionBox = el("div", {});
  card.append(adviceBox, positionBox);
  root.append(card);

  function drawEditor() {
    if (!state.shown) {
      positionBox.replaceChildren(el("div", { class: "row" }, el("button", {
        type: "button", onclick: () => { state.shown = true; state.editing = true; drawEditor(); },
      }, "Fix recognized position")));
      return;
    }
    const editBtn = el("button", { type: "button", onclick: () => { state.editing = !state.editing; drawEditor(); } },
      state.editing ? "Done editing" : "Fix recognition");
    const parts = [el("h2", {}, opts.title || "Recognized position"),
      el("p", { class: "muted small" }, state.editing
        ? "Tap cells to toggle them. Grey striped cells could not be read."
        : (opts.intro || "Check that this matches your screen."))];
    parts.push(renderBoard(state.board, {
      editable: state.editing,
      onToggle: (r, c) => { state.board[r][c] = state.board[r][c] === 1 ? 0 : 1; drawEditor(); },
    }));
    if (state.editing) {
      const t = el("div", { class: "tray" });
      state.tray.forEach((g, i) => {
        const e = el("div", { class: "slot-edit" });
        g.forEach((row, r) => row.forEach((v, c) => e.append(el("i", {
          class: v ? "f" : "", onclick: () => { g[r][c] ^= 1; drawEditor(); },
        }))));
        t.append(el("div", { class: "slot" }, el("span", { class: "sn" }, String(i + 1)), e));
      });
      parts.push(t);
    } else {
      parts.push(renderTray(state.tray.map(trimPiece)));
    }
    const hideBtn = res.advice
      ? el("button", { type: "button", onclick: () => { state.shown = false; state.editing = false; drawEditor(); } }, "Hide")
      : null;
    parts.push(el("div", { class: "row" }, editBtn,
      el("button", { type: "button", class: "primary", onclick: ask }, "Get advice"), hideBtn));
    positionBox.replaceChildren(...parts);
  }

  async function ask() {
    if (state.board.some((r) => r.some((v) => v < 0))) {
      adviceBox.replaceChildren(el("p", { class: "error" }, "Some cells are still unknown (striped). Tap them to set them."));
      return;
    }
    adviceBox.replaceChildren(el("p", { class: "muted" }, "Thinking…"));
    const r = await fetch("/api/advise", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ board: state.board, tray: state.tray.map(trimPiece) }),
    });
    const j = await r.json();
    adviceBox.replaceChildren(r.ok ? renderAdvice(j) : el("p", { class: "error" }, j.detail || "Error"));
  }

  drawEditor();
  if (res.advice) adviceBox.replaceChildren(renderAdvice(res.advice));
  else if (res.message) adviceBox.replaceChildren(el("p", { class: "error" }, res.message));
}

// ---------------------------------------------------------------- video review

// How much of the on-screen score the reconstructed moves account for.
function scoreLine(sc) {
  if (!sc || sc.on_screen == null) return null;
  const hidden = (sc.gaps || []).reduce((a, g) => a + g.points, 0);
  const bad = (sc.mismatches || []).length;
  const ok = sc.reconstructed === sc.on_screen && !bad;
  return el("p", { class: "small " + (ok ? "" : "muted") },
    `Score check: the moves found add up to ${sc.reconstructed} of the ${sc.on_screen} points scored on screen` +
    (hidden ? `; ${hidden} were scored during unclear stretches` : "") +
    (bad ? `; ${bad} stretch${bad > 1 ? "es don't" : " doesn't"} match, so moves there are not judged` : "") +
    (ok ? " ✓" : "") + ".");
}

function showVideo(res, root, mediaUrl, filtered) {
  const game = res.game, review = res.review;
  const findings = review.findings;
  // the recording itself may have been deleted after a while; the review stays.
  // A filtered recording never left the phone: play the local copy if this page still has it.
  const video = mediaUrl
    ? el("video", { src: mediaUrl, controls: true, playsinline: true, preload: "metadata", muted: true })
    : document.createElement("video");
  const videoNote = mediaUrl ? null : el("p", { class: "muted small" }, filtered
    ? "Only the useful frames were sent; the recording itself stayed on your phone. Choose it again to watch along."
    : "The recording has been deleted from the server; the review is kept.");

  const ending = {
    game_over: "Game over at the end of the recording.",
    playable: "The recording ends while you can still move.",
    unreadable: "The end of the recording could not be read.",
  }[game.ending];

  const summary = el("div", { class: "card" },
    el("h2", {}, "Review"),
    el("p", { class: "verdict " + (findings.length ? "bad" : "good") }, review.summary),
    el("p", { class: "muted small" },
      `${game.moves.filter(Boolean).length} moves in ${review.trays} trays. ${ending}` +
      (game.unresolved.length ? ` ${game.unresolved.length} step(s) could not be explained.` : "")),
    scoreLine(game.score_check),
    ...(review.notes || []).map((n) => el("p", { class: "small" }, el("strong", {}, fmtT(n.t) + " · "), n.text)),
    mediaUrl ? video : videoNote,
  );
  root.append(summary);

  const detail = el("div", { class: "card", hidden: true });
  const list = el("div", {});
  if (findings.length) {
    root.append(el("div", { class: "card" }, el("h2", {}, "Key moments"), list));
    root.append(detail);
  }

  const kindOf = (f) => (f.kind === "proven" ? "proven" : "strategic");
  findings.forEach((f, idx) => {
    const item = el("div", { class: `finding ${kindOf(f)}`, onclick: () => open(idx) },
      el("div", { class: "lab" }, `${fmtT(f.t)} · ${f.label}`),
      f.why ? el("p", {}, el("strong", {}, f.why)) : null,
      el("p", {}, f.detail));
    f._item = item;
    list.append(item);
  });

  function open(idx) {
    const f = findings[idx];
    findings.forEach((g) => g._item.classList.toggle("on", g === f));
    video.pause();
    video.currentTime = Math.max(0, f.t - 0.3);
    let tab = "better";
    const body = el("div", {});
    const tabs = el("div", { class: "tabs" });
    const mk = (key, label) => el("button", {
      type: "button", class: key === tab ? "on" : "",
      onclick: () => { tab = key; draw(); },
    }, label);
    function draw() {
      tabs.replaceChildren(mk("played", "Your move"), mk("better", "Suggested move"));
      const line = tab === "played" ? f.played : f.better;
      const note = tab === "played"
        ? (f.played_recorded === false
          ? "Your move, then the follow-up that survived best in simulation (computed). Even this ends worse."
          : "What you played (from the recording).")
        : (f.kind === "proven" ? "A line that places the whole tray (computed)." : "The coach's line (computed).");
      body.replaceChildren(
        el("p", { class: "muted small" }, note),
        stepper(f.board, f.tray, line.steps, {
          startCaption: `Position at ${fmtT(f.t)}`,
          endCaption: tab === "played"
            ? (line.steps.length < f.tray.filter(Boolean).length ? "The rest of the tray no longer fits"
              : (f.played_recorded === false ? "After the tray (best follow-up)" : "After the tray (as played)"))
            : "After the tray",
        }),
      );
    }
    draw();
    const extra = [];
    if (f.moves_to_game_over != null) extra.push(el("span", { class: "stat" }, `${f.moves_to_game_over} move(s) before game over`));
    if (f.equivalent_alternatives) extra.push(el("span", { class: "stat" }, `${f.equivalent_alternatives} first move(s) would have worked`));
    if (f.tray_inferred) extra.push(el("span", { class: "stat" }, "part of this tray was inferred"));
    detail.hidden = false;
    detail.replaceChildren(
      el("h2", {}, `${f.label} at ${fmtT(f.t)}`),
      f.why ? el("p", {}, el("strong", {}, f.why)) : null,
      el("p", {}, f.detail),
      el("p", {}, extra),
      tabs, body,
    );
    detail.scrollIntoView({ behavior: "smooth", block: "start" });
  }

  // timeline
  const flagged = new Map(findings.map((f) => [f.move_index, f]));
  const tl = el("ul", { class: "timeline" });
  game.moves.forEach((m, i) => {
    if (!m) {
      tl.append(el("li", { class: "muted" }, el("span", { class: "t" }, fmtT(game.positions[i].t_end)), "Unclear step"));
      return;
    }
    const f = flagged.get(i);
    const txt = `${slotName(m.slot)} at row ${m.anchor[0] + 1}, col ${m.anchor[1] + 1}` +
      (m.lines ? ` · ${m.lines} line${m.lines > 1 ? "s" : ""}` : "") + (m.inferred ? " · inferred" : "") + (m.uncertain ? " · order unclear" : "");
    tl.append(el("li", {
      class: f ? `flag ${kindOf(f)}` : "",
      onclick: () => { video.pause(); video.currentTime = Math.max(0, m.t - 0.3); if (f) open(findings.indexOf(f)); },
    }, el("span", { class: "t" }, fmtT(m.t)), renderPiece(m.piece), txt));
  });
  root.append(el("div", { class: "card" },
    el("h2", {}, "All moves"),
    el("p", { class: "muted small" }, "Tap a move to jump the video to just before it."),
    tl));

  if (res.final_advice) {
    root.append(el("div", { class: "card" }, renderAdvice(res.final_advice, "Your best move now")));
  } else if (res.last_readable) {
    // The end was unreadable: you may have moved after this board, so ask first.
    const lr = res.last_readable;
    showImage({ observation: { board: lr.board, slots: lr.tray.map((p) => ({ piece: p })) } }, root, {
      title: `Last readable position (${fmtT(lr.t)})`,
      intro: "The end of the recording could not be read, so you may have moved after this. " +
        "If your screen still looks like this (or after fixing it), tap Get advice.",
    });
  }
}

// ---------------------------------------------------------------- flow

async function poll(id) {
  const prog = $("#progress"), fill = $("#bar-fill"), msg = $("#progress-msg");
  prog.hidden = false;
  for (;;) {
    const r = await fetch(`/api/review/${id}`);
    if (!r.ok) throw new Error("Review not found");
    const j = await r.json();
    fill.style.width = `${Math.round((j.progress || 0) * 100)}%`;
    msg.textContent = j.message || j.status;
    if (j.status === "done") { prog.hidden = true; return j; }
    if (j.status === "error") { prog.hidden = true; throw new Error(j.message || "Analysis failed"); }
    await new Promise((res) => setTimeout(res, 700));
  }
}

async function load(id) {
  const err = $("#error");
  err.hidden = true;
  try {
    const j = await poll(id);
    const root = $("#result");
    root.replaceChildren();
    root.hidden = false;
    if (j.kind === "video") showVideo(j.result, root, j.media || localMedia.get(id), j.filtered);
    else showImage(j.result, root);
  } catch (e) {
    err.textContent = e.message;
    err.hidden = false;
  }
}

// Recordings this page filtered itself: review id -> local URL, to watch along.
const localMedia = new Map();

const isVideo = (file) => (file.type || "").startsWith("video/") || /\.(mp4|mov|m4v|webm)$/i.test(file.name);

async function upload(file) {
  const err = $("#error");
  err.hidden = true;
  $("#result").hidden = true;
  const prog = $("#progress"), fill = $("#bar-fill"), msg = $("#progress-msg");
  prog.hidden = false;
  fill.style.width = "0";
  if (isVideo(file) && filterSupported() && !$("#full-video").checked) {
    try {
      const out = await filterRecording(file, (f, m) => { fill.style.width = `${Math.round(f * 100)}%`; msg.textContent = m; }, prog);
      const mb = (out.bytes / 1e6).toFixed(1), was = (file.size / 1e6).toFixed(0);
      send("/api/upload-pack", new File([out.pack], `${file.name}.bcpack`), `Uploading ${mb} MB (instead of ${was} MB)…`,
        (id) => localMedia.set(id, URL.createObjectURL(file)));
    } catch (e) {
      prog.hidden = true;
      err.textContent = `${e.message} You can tick "Send the whole video" and try again.`;
      err.hidden = false;
    }
    return;
  }
  send("/api/upload", file, "Uploading…");
}

function send(url, file, label, onId) {
  const err = $("#error");
  const prog = $("#progress"), fill = $("#bar-fill"), msg = $("#progress-msg");
  msg.textContent = label;
  fill.style.width = "0";
  const fd = new FormData();
  fd.append("file", file);
  const xhr = new XMLHttpRequest();
  xhr.open("POST", url);
  xhr.upload.onprogress = (e) => { if (e.lengthComputable) fill.style.width = `${Math.round((e.loaded / e.total) * 100)}%`; };
  xhr.onload = () => {
    let j = {};
    try { j = JSON.parse(xhr.responseText); } catch (_) { /* ignore */ }
    if (xhr.status !== 200) {
      prog.hidden = true;
      err.textContent = j.detail || `Upload failed (${xhr.status})`;
      err.hidden = false;
      return;
    }
    fill.style.width = "0";
    if (onId) onId(j.id);
    location.hash = `r=${j.id}`;
  };
  xhr.onerror = () => { prog.hidden = true; err.textContent = "Upload failed."; err.hidden = false; };
  xhr.send(fd);
}

async function recent() {
  try {
    const r = await fetch("/api/reviews");
    const items = await r.json();
    if (!items.length) return;
    const ul = $("#recent-list");
    ul.replaceChildren(...items.slice(0, 8).map((it) => el("li", {},
      el("a", { href: `#r=${it.id}` }, it.filename), " ",
      el("span", { class: "muted small" }, `${it.kind} · ${it.status} · ${new Date(it.created * 1000).toLocaleString()}`))));
    $("#recent").hidden = false;
  } catch (_) { /* optional */ }
}

function route() {
  const m = location.hash.match(/r=([0-9a-f]+)/);
  // While a result is showing, the upload box shrinks to just its button.
  document.body.classList.toggle("has-result", !!m);
  if (m) load(m[1]);
  else { $("#result").hidden = true; $("#result").replaceChildren(); }
}

$("#file").addEventListener("change", (e) => { const f = e.target.files[0]; if (f) upload(f); e.target.value = ""; });
window.addEventListener("hashchange", route);
route();
recent();
