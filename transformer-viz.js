// VARIABLE MAP — the state this tab runs on.
//   T_READY — true once initTransformer has run (the module
//     loaded). The tab's sections check it before drawing.
//   T_DATA — the trainer's real per-layer dump, fetched from
//     transformer-layer-data.json (see the contract below). It is
//     the ONLY source of attention and hidden-state numbers on
//     this tab. If a field is missing, that visual says so
//     instead of drawing invented numbers.
//   T_LOSS — the transformer's training record, fetched from
//     train-loss-transformer.json (same shape as the RNN's
//     train-loss.json: lossHist + valHist). Feeds the comparison
//     loss curve. If it fails to load, the curve says so.
//   T_RNN_LOSS — the RNN's training record, fetched from
//     train-loss.json (already shipped). The honest baseline on
//     the comparison chart: same corpus, same vocabulary.
//   T_HEAD — which attention head the heatmaps show: 0-3 for one
//     head, or -1 for the average over all four heads.
//   T_TRACE — which word's layer-by-layer trace is shown: an
//     index into T_DATA.word_traces.
//   ATTN_MAX — attention weights run 0 to 1; the colour scale
//     maps 0 to the palest blue and 1 to the darkest.

// AI Brain Tests v4.9.3 — "More Layers". The visuals for the
// 12-layer transformer tab. This file draws NOTHING from
// invented numbers: every heatmap cell, every journey dot, and
// every nearest neighbour comes from the trainer's dumps.
//
// DATA CONTRACT (for the dump script —
// dump-transformer-layer-data.py must write this file):
//   transformer-layer-data.json, in this folder, shaped as:
//   {
//     "sentence": "the cat sat on the mat",
//     "tokens": ["the", "cat", "sat", "on", "the", "mat"],
//     "tokenIds": [2, 45, 120, 9, 2, 300],
//     "layers": [
//       { "attn_avg": [[0.5, ...], ...],   // [query][key], rows
//         "heads": [[[...]], ...],         // 4 heads, same shape
//         "mean_span": 2.31,              // mean attended distance
//         "entropy": 1.12 }               // mean attention entropy
//       // ... one entry per layer, 12 in total
//     ],
//     "journey": {
//       "pca_note": "PCA fit on layer-12 states, applied to all
//         layers, so layers share one map.",
//       "points": [[{"x": 0.1, "y": -0.2}, ...], ...]
//       // points[layer][token] — one 2-D point per token per layer
//     },
//     "word_traces": [
//       { "token_index": 1, "word": "cat",
//         "per_layer": [
//           { "cos_to_layer0": 1.0,
//             "nearest": [{"word": "cat", "cos": 0.98}, ...] }
//           // ... one entry per layer, 12 in total
//         ] }
//     ],
//     "samples": [
//       { "prompt": "the cat sat on the",
//         "greedy": "the cat sat on the ...",
//         "sampled": "the cat sat on the ..." }
//     ],
//     "model": { "params": 1252244, "d_model": 64,
//       "heads": 4, "layers": 12, "ctx": 32, "vocab": 10004 }
//   }
//   Attention rows are query positions, columns are key positions.
//   Columns past the query position are the causal mask (zero —
//   a word never attends to a later word). Source of the
//   attention numbers: forward() in transformer.js returns
//   attn[l] as Float32Array(HEADS*T*T), indexed (h*T+t)*T+u —
//   the dump's layers[l].heads[h][t][u] is that array reshaped,
//   and attn_avg is the mean over h. hidden[l] in forward() is
//   block l's INPUT (T x D); hidden[LAYERS] is the final block
//   output, before the final LayerNorm — the journey points and
//   the word traces are computed from those hidden states.
//   Every field is optional: a visual whose field is absent
//   renders an honest "not yet computed" box, never a guess.
//   The loss curve reads train-loss-transformer.json, same shape
//   as the RNN's train-loss.json (lossHist/valHist).
const $ = (id) => document.getElementById(id);
const fmt = (n, d = 2) => Number(n).toFixed(d);
function esc(s) {
  return String(s)
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;');
}
let T_READY = false;
let T_DATA = null;
let T_LOSS = null;
let T_RNN_LOSS = null;
let T_HEAD = -1; // -1 = average over the 4 heads
let T_TRACE = 0;

// ---------- honest empty states ----------
// Every visual funnels through here when its data is absent, so
// a missing dump reads as "not computed yet", never as a blank.
function notYet(el, what, file) {
  if (!el) return;
  el.innerHTML =
    '<p class="math-note"><b>Not computed yet.</b> ' +
    esc(what) +
    ' comes from the trainer’s real dump (' +
    esc(file) +
    '), which has not landed yet. Nothing here is guessed — ' +
    'this box fills in when the file arrives.</p>';
}

// ---------- colour: attention weight 0..1 to blue ----------
// 0 is the palest blue, 1 is the darkest. Attention weights are
// probabilities, so they never go negative — no red end.
function attnColor(v) {
  const t = Math.max(0, Math.min(1, Number(v) || 0));
  const r = Math.round(235 - 200 * t);
  const g = Math.round(238 - 170 * t);
  const b = Math.round(255 - 60 * t);
  return 'rgb(' + r + ',' + g + ',' + b + ')';
}
// ---------- the data loads ----------
async function loadLayerData() {
  try {
    const res = await fetch('transformer-layer-data.json');
    if (!res.ok)
      throw new Error(
        'transformer-layer-data.json: HTTP ' + res.status
      );
    T_DATA = await res.json();
    // No badge or dot here: the model card in the skeleton is
    // owned by the integration worker / trainer. Each visual
    // below reports its own state — ready, or honestly "not yet
    // computed" when its field is missing.
  } catch (e) {
    T_DATA = null;
  }
}

async function loadLossFiles() {
  try {
    const res = await fetch('train-loss-transformer.json');
    if (!res.ok)
      throw new Error(
        'train-loss-transformer.json: HTTP ' + res.status
      );
    T_LOSS = await res.json();
  } catch (e) {
    T_LOSS = null;
  }
  try {
    const res = await fetch('train-loss.json');
    if (!res.ok)
      throw new Error('train-loss.json: HTTP ' + res.status);
    T_RNN_LOSS = await res.json();
  } catch (e) {
    T_RNN_LOSS = null;
  }
}

// ---------- (a) one attention heatmap per layer ----------
// Twelve canvases, one per layer. Each cell is one real attention
// weight: row = the word doing the looking (query), column = the
// word being looked at (key). The diagonal and below are the only
// cells that can be non-zero — the causal mask zeroes the rest,
// so a word never attends to a later word. Tap a cell to read
// its exact value.
function attnMatrixFor(layer) {
  if (T_HEAD === -1) return layer.attn_avg || null;
  const heads = layer.heads || [];
  return heads[T_HEAD] || null;
}

function drawOneAttn(cv, layerIdx, matrix, tokens) {
  const ctx = cv.getContext('2d');
  const W = cv.width,
    H = cv.height;
  ctx.clearRect(0, 0, W, H);
  if (!matrix || !tokens) return;
  const n = tokens.length;
  const labelW = 64,
    labelH = 20;
  const cw = (W - labelW - 8) / n;
  const ch = (H - labelH - 8) / n;
  ctx.font = '11px system-ui, sans-serif';
  ctx.textAlign = 'right';
  ctx.textBaseline = 'middle';
  for (let r = 0; r < n; r++) {
    ctx.fillStyle = '#c6cbda';
    ctx.fillText(
      tokens[r],
      labelW - 4,
      labelH + r * ch + ch / 2
    );
  }
  ctx.textAlign = 'center';
  ctx.textBaseline = 'bottom';
  for (let c = 0; c < n; c++) {
    ctx.fillStyle = '#c6cbda';
    ctx.fillText(
      tokens[c],
      labelW + c * cw + cw / 2,
      labelH - 2
    );
  }
  for (let r = 0; r < n; r++) {
    for (let c = 0; c < n; c++) {
      const v = matrix[r] ? matrix[r][c] || 0 : 0;
      ctx.fillStyle = attnColor(v);
      ctx.fillRect(
        labelW + c * cw + 1,
        labelH + r * ch + 1,
        cw - 2,
        ch - 2
      );
    }
  }
  // The causal mask, drawn as a reminder: the upper triangle is
  // always empty, because a word cannot look at later words.
  ctx.strokeStyle = '#9aa0b0';
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(labelW, labelH);
  ctx.lineTo(labelW + n * cw, labelH + n * ch);
  ctx.stroke();
  cv._tLayer = layerIdx;
  cv._tMatrix = matrix;
  cv._tTokens = tokens;
  cv._tGeom = { labelW, labelH, cw, ch };
}

function attnCellAt(cv, px, py) {
  const g = cv._tGeom;
  if (!g) return null;
  const r = Math.floor((py - g.labelH) / g.ch);
  const c = Math.floor((px - g.labelW) / g.cw);
  const n = (cv._tTokens || []).length;
  if (r < 0 || r >= n || c < 0 || c >= n) return null;
  return { r, c, v: cv._tMatrix[r][c] || 0 };
}

function renderAttnGrid() {
  const grid = $('tAttnGrid');
  if (!grid) return;
  const layers = (T_DATA && T_DATA.layers) || [];
  const tokens = (T_DATA && T_DATA.tokens) || [];
  if (layers.length !== 12 || !tokens.length) {
    notYet(
      grid,
      'The twelve per-layer attention heatmaps',
      'transformer-layer-data.json (layers[].attn_avg / heads, tokens)'
    );
    return;
  }
  grid.innerHTML = '';
  const headName =
    T_HEAD === -1 ? 'average of all 4 heads' : 'head ' + (T_HEAD + 1);
  const cap = document.createElement('p');
  cap.className = 'math-note';
  cap.textContent =
    'Sentence: “' +
    (T_DATA.sentence || tokens.join(' ')) +
    '”. Showing the ' +
    headName +
    ' — each row is the word doing the looking, each column the word being looked at. Darker blue = more attention. The upper triangle is always empty: the causal mask stops a word looking at later words. The table under each heatmap prints the same weights as numbers, so the values are visible without tapping; tapping a cell still reads one weight out loud.';
  grid.appendChild(cap);
  layers.forEach((layer, i) => {
    const box = document.createElement('div');
    box.className = 't-attn-box';
    const title = document.createElement('h4');
    title.textContent = 'Layer ' + (i + 1);
    box.appendChild(title);
    const cv = document.createElement('canvas');
    cv.width = 340;
    cv.height = 300;
    cv.className = 't-attn-canvas';
    box.appendChild(cv);
    // The exact weights, printed on the box: the same matrix
    // the heatmap draws (the current head setting), as numbers,
    // so the values are visible without tapping anything. Rows
    // are the looking words, columns the looked-at words.
    const matrix = attnMatrixFor(layer);
    const nums = document.createElement('div');
    let tbl = '<table class="sim-table t-attn-nums"><tr><th></th>';
    tokens.forEach((t) => {
      tbl += '<th>' + esc(t) + '</th>';
    });
    tbl += '</tr>';
    (matrix || []).forEach((row, r) => {
      tbl += '<tr><th>' + esc(tokens[r]) + '</th>';
      for (let c = 0; c < tokens.length; c++)
        tbl += '<td>' + fmt(row ? row[c] || 0 : 0, 2) + '</td>';
      tbl += '</tr>';
    });
    nums.innerHTML = tbl + '</table>';
    box.appendChild(nums);
    const read = document.createElement('div');
    read.className = 'vec-status';
    read.textContent = 'Tap a cell to read its exact weight.';
    box.appendChild(read);
    cv.addEventListener('click', (e) => {
      const rect = cv.getBoundingClientRect();
      const px =
        (e.clientX - rect.left) * (cv.width / rect.width);
      const py =
        (e.clientY - rect.top) * (cv.height / rect.height);
      const cell = attnCellAt(cv, px, py);
      if (!cell) return;
      read.textContent =
        'Layer ' +
        (i + 1) +
        ': “' +
        tokens[cell.r] +
        '” attends to “' +
        tokens[cell.c] +
        '” with weight ' +
        fmt(cell.v, 3) +
        ' (' +
        headName +
        ').';
    });
    grid.appendChild(box);
    drawOneAttn(cv, i, matrix, tokens);
  });
}

function wireHeadPicker() {
  const el = $('tHeadPicker');
  if (!el) return;
  el.querySelectorAll('button').forEach((btn) => {
    btn.addEventListener('click', () => {
      T_HEAD = Number(btn.dataset.head);
      el.querySelectorAll('button').forEach((b) =>
        b.classList.toggle(
          'primary',
          b === btn
        )
      );
      renderAttnGrid();
      renderLayerCompare();
    });
  });
}

// ---------- (d) layer 1 vs layer 12 ----------
// The same sentence, the same head setting, two layers side by
// side — plus the per-layer span and entropy table, which is
// what "what changes layer by layer" looks like as numbers.
function renderLayerCompare() {
  const wrap = $('tCompare12');
  if (!wrap) return;
  const layers = (T_DATA && T_DATA.layers) || [];
  const tokens = (T_DATA && T_DATA.tokens) || [];
  if (layers.length !== 12 || !tokens.length) {
    notYet(
      wrap,
      'The layer-1 vs layer-12 comparison',
      'transformer-layer-data.json (layers[].attn_avg / heads, mean_span, entropy)'
    );
    return;
  }
  const headName =
    T_HEAD === -1 ? 'average of all 4 heads' : 'head ' + (T_HEAD + 1);
  let html =
    '<p class="math-note">Same sentence, same ' +
    esc(headName) +
    ' — layer 1 on the left, layer 12 on the right. Watch where the dark cells move: early layers mostly look at nearby words, late layers reach further back. The table underneath is the same change as numbers: mean span is how far back, on average, a word looks (in words); entropy is how spread out the looking is (high = looking everywhere, low = locked onto one word).</p>' +
    '<div class="t-compare-pair">' +
    '<div><h4>Layer 1</h4><canvas id="tCmp1" width="340" height="300"></canvas></div>' +
    '<div><h4>Layer 12</h4><canvas id="tCmp12" width="340" height="300"></canvas></div></div>' +
    '<table class="sim-table"><tr><th>Layer</th><th>Mean span (words)</th><th>Mean entropy</th></tr>';
  layers.forEach((layer, i) => {
    html +=
      '<tr><th>' +
      (i + 1) +
      '</th><td>' +
      (layer.mean_span === undefined
        ? 'not computed'
        : fmt(layer.mean_span, 2)) +
      '</td><td>' +
      (layer.entropy === undefined
        ? 'not computed'
        : fmt(layer.entropy, 2)) +
      '</td></tr>';
  });
  html += '</table>';
  wrap.innerHTML = html;
  drawOneAttn(
    $('tCmp1'),
    0,
    attnMatrixFor(layers[0]),
    tokens
  );
  drawOneAttn(
    $('tCmp12'),
    11,
    attnMatrixFor(layers[11]),
    tokens
  );
}

// ---------- (b) the sentence travelling up ----------
// One row per layer, one dot per word. The dots' positions come
// from the trainer's PCA (fit once, on layer 12, applied to all
// layers — see journey.pca_note), so layers share one map and
// movement between rows is real movement, not a re-fit. Lines
// join the same word from one layer to the next.
function renderJourney() {
  const wrap = $('tJourney');
  if (!wrap) return;
  const j = T_DATA && T_DATA.journey;
  const tokens = (T_DATA && T_DATA.tokens) || [];
  if (!j || !j.points || j.points.length !== 12) {
    notYet(
      wrap,
      'The sentence travelling up through the 12 layers',
      'transformer-layer-data.json (journey.points, one 2-D point per token per layer)'
    );
    return;
  }
  wrap.innerHTML =
    '<p class="math-note">' +
    esc(
      j.pca_note ||
        'Positions are a 2-D projection (PCA) of each layer’s real 64-number states.'
    ) +
    ' Each row is one layer; each dot is one word of “' +
    esc(T_DATA.sentence || tokens.join(' ')) +
    '”. Lines join the same word from one layer to the next — a word that barely moves is already settled; a word that travels far is still being reinterpreted.</p>' +
    '<canvas id="tJourneyCanvas" width="640" height="420"></canvas>';
  const cv = $('tJourneyCanvas');
  const ctx = cv.getContext('2d');
  const W = cv.width,
    H = cv.height;
  let xs = [],
    ys = [];
  j.points.forEach((layer) =>
    layer.forEach((p) => {
      xs.push(p.x);
      ys.push(p.y);
    })
  );
  const minX = Math.min(...xs),
    maxX = Math.max(...xs);
  const minY = Math.min(...ys),
    maxY = Math.max(...ys);
  const padX = 70,
    padY = 14;
  const rowH = (H - padY * 2) / 12;
  const X = (x) =>
    padX +
    ((x - minX) / (maxX - minX || 1)) * (W - padX - 20);
  const Y = (l, y) =>
    padY +
    l * rowH +
    rowH / 2 +
    ((y - (minY + maxY) / 2) / (maxY - minY || 1)) *
      (rowH * 0.7);
  const colors = [
    '#5b8def',
    '#e07a5f',
    '#81b29a',
    '#f2cc8f',
    '#b5838d',
    '#8ecae6',
    '#ffb703',
    '#90be6d',
    '#f28482',
    '#6d6875',
    '#43aa8b',
    '#f9c74f'
  ];
  ctx.font = '11px system-ui, sans-serif';
  ctx.textAlign = 'right';
  ctx.textBaseline = 'middle';
  for (let l = 0; l < 12; l++) {
    ctx.fillStyle = '#c6cbda';
    ctx.fillText('Layer ' + (l + 1), padX - 8, padY + l * rowH + rowH / 2);
    ctx.strokeStyle = '#232833';
    ctx.beginPath();
    ctx.moveTo(padX, padY + l * rowH + rowH);
    ctx.lineTo(W - 10, padY + l * rowH + rowH);
    ctx.stroke();
  }
  for (let t = 0; t < tokens.length; t++) {
    ctx.strokeStyle = 'rgba(154,160,176,0.35)';
    ctx.beginPath();
    for (let l = 0; l < 12; l++) {
      const p = j.points[l][t];
      if (!p) continue;
      if (l === 0) ctx.moveTo(X(p.x), Y(l, p.y));
      else ctx.lineTo(X(p.x), Y(l, p.y));
    }
    ctx.stroke();
  }
  for (let l = 0; l < 12; l++) {
    for (let t = 0; t < tokens.length; t++) {
      const p = j.points[l][t];
      if (!p) continue;
      ctx.fillStyle = colors[t % colors.length];
      ctx.beginPath();
      ctx.arc(X(p.x), Y(l, p.y), 5, 0, Math.PI * 2);
      ctx.fill();
      if (l === 0) {
        ctx.fillStyle = '#e8eaf0';
        ctx.textAlign = 'center';
        ctx.textBaseline = 'bottom';
        ctx.fillText(tokens[t], X(p.x), Y(l, p.y) - 8);
        ctx.textAlign = 'right';
        ctx.textBaseline = 'middle';
      }
    }
  }
}

// ---------- (c) one word, layer by layer ----------
// For the chosen word: how far its vector has moved from where
// it started (cosine to its layer-0 self), and which vocabulary
// words it is closest to at each layer. Nearest neighbours are
// computed by the trainer against the real embedding table —
// they are the model's own judgement of what the word "means"
// at that depth.
function renderWordTrace() {
  const wrap = $('tWordTrace');
  if (!wrap) return;
  const traces = (T_DATA && T_DATA.word_traces) || [];
  if (!traces.length) {
    notYet(
      wrap,
      'The one-word layer-by-layer trace',
      'transformer-layer-data.json (word_traces[].per_layer[].nearest, cos_to_layer0)'
    );
    return;
  }
  const trace = traces[T_TRACE] || traces[0];
  const tokens = (T_DATA && T_DATA.tokens) || [];
  let html =
    '<p class="math-note">Word: <b>' +
    esc(trace.word) +
    '</b> (position ' +
    (trace.token_index + 1) +
    ' of ' +
    tokens.length +
    ' in “' +
    esc(T_DATA.sentence || tokens.join(' ')) +
    '”). “Cosine to layer 0” is how far the word’s vector has moved from its starting self: 1.00 means unchanged, lower means more reinterpreted. “Nearest words” are the vocabulary words its vector points closest to at that layer — the model’s own sense of what the word means there.</p>';
  if (traces.length > 1) {
    html += '<div class="words" id="tTracePicker">';
    traces.forEach((tr, i) => {
      html +=
        '<button type="button" class="btn' +
        (i === T_TRACE ? ' primary' : '') +
        '" data-trace="' +
        i +
        '">' +
        esc(tr.word) +
        '</button>';
    });
    html += '</div>';
  }
  html +=
    '<table class="sim-table"><tr><th>Layer</th><th>Cosine to layer 0</th><th>Nearest words at this layer</th></tr>';
  trace.per_layer.forEach((pl, i) => {
    html +=
      '<tr><th>' +
      (i + 1) +
      '</th><td>' +
      (pl.cos_to_layer0 === undefined
        ? 'not computed'
        : fmt(pl.cos_to_layer0, 3)) +
      '</td><td>' +
      (pl.nearest || [])
        .map(
          (n) => esc(n.word) + ' (' + fmt(n.cos, 2) + ')'
        )
        .join(', ') +
      '</td></tr>';
  });
  html += '</table>';
  wrap.innerHTML = html;
  const picker = $('tTracePicker');
  if (picker) {
    picker.querySelectorAll('button').forEach((btn) => {
      btn.addEventListener('click', () => {
        T_TRACE = Number(btn.dataset.trace);
        renderWordTrace();
      });
    });
  }
}

// ---------- (f) RNN vs transformer: loss curves ----------
// Two real validation series on one chart — but ONLY the
// epoch-end points. The valHist files mix two series (mid-run
// checks every 500 steps on 128 tokens, and epoch-end checks
// on 256 tokens), and plotting both would mix rulers on one
// chart. So each series is filtered to steps that are exact
// multiples of stepsPerEpoch (5,070 for the RNN): epoch 1, 2,
// 3. Training loss is NOT plotted: the RNN's training loss is
// a sampled-softmax estimate and the two would not be
// comparable.
function epochEnds(valHist, stepsPerEpoch) {
  return (valHist || []).filter(
    (p) => p.step % stepsPerEpoch === 0
  );
}

function drawVsLoss() {
  const cv = $('tVsLoss');
  if (!cv) return;
  const ctx = cv.getContext('2d');
  const W = cv.width,
    H = cv.height;
  ctx.clearRect(0, 0, W, H);
  const rnnSteps =
    (T_RNN_LOSS && T_RNN_LOSS.stepsPerEpoch) || 5070;
  const trSteps =
    (T_LOSS && T_LOSS.stepsPerEpoch) || 5070;
  const rnn = epochEnds(
    T_RNN_LOSS && T_RNN_LOSS.valHist,
    rnnSteps
  );
  const tr = epochEnds(T_LOSS && T_LOSS.valHist, trSteps);
  if (!rnn.length && !tr.length) {
    ctx.fillStyle = '#9aa0b0';
    ctx.font = '14px system-ui, sans-serif';
    ctx.textAlign = 'center';
    ctx.fillText(
      'No validation data loaded yet.',
      W / 2,
      H / 2
    );
    ctx.textAlign = 'left';
    return;
  }
  const all = []
    .concat(rnn || [], tr || [])
    .map((p) => p.valLoss);
  const lo = Math.min(...all) - 0.2;
  const hi = Math.max(...all) + 0.2;
  const maxStep = Math.max(
    ...[].concat(rnn || [], tr || []).map((p) => p.step)
  );
  const X = (s) => 46 + (s / (maxStep || 1)) * (W - 56);
  const Y = (v) => 12 + ((hi - v) / (hi - lo)) * (H - 34);
  ctx.strokeStyle = '#262b36';
  ctx.strokeRect(46.5, 11.5, W - 56, H - 34);
  ctx.fillStyle = '#9aa0b0';
  ctx.font = '11px system-ui, sans-serif';
  ctx.textAlign = 'right';
  for (let i = 0; i <= 4; i++) {
    const v = lo + ((hi - lo) * i) / 4;
    ctx.fillText(fmt(v, 1), 42, Y(v) + 4);
  }
  const line = (series, color) => {
    ctx.strokeStyle = color;
    ctx.lineWidth = 2;
    ctx.beginPath();
    series.forEach((p, i) => {
      if (i === 0) ctx.moveTo(X(p.step), Y(p.valLoss));
      else ctx.lineTo(X(p.step), Y(p.valLoss));
    });
    ctx.stroke();
    ctx.lineWidth = 1;
  };
  if (rnn.length) line(rnn, '#5b8def');
  if (tr.length) line(tr, '#e07a5f');
  ctx.textAlign = 'left';
  ctx.font = '13px system-ui, sans-serif';
  let lx = 52;
  if (rnn.length) {
    ctx.fillStyle = '#5b8def';
    ctx.fillText('— RNN (shipped: 4.814 at epoch 2)', lx, H - 6);
    lx += 230;
  }
  if (tr.length) {
    ctx.fillStyle = '#e07a5f';
    ctx.fillText('— Transformer', lx, H - 6);
  }
  if (!tr.length) {
    ctx.fillStyle = '#9aa0b0';
    ctx.fillText(
      'Transformer series: not trained yet — this line appears when train-loss-transformer.json lands.',
      52,
      H - 6
    );
  }
}

// ---------- (f) RNN vs transformer: samples ----------
// The samples table on the page has one row per prompt: the RNN
// column is static text (samples.txt, copied verbatim), and the
// transformer cells carry data-xf-sample="greedy" / "sampled"
// plus data-prompt. This fills those cells from the dump,
// matched by prompt string. A cell with no matching sample says
// "not computed yet" instead of guessing.
function renderVsSamples() {
  const samples = (T_DATA && T_DATA.samples) || [];
  document.querySelectorAll('[data-xf-sample]').forEach((cell) => {
    const s = samples.find(
      (x) => x.prompt === cell.dataset.prompt
    );
    const kind = cell.dataset.xfSample;
    cell.textContent =
      s && s[kind] ? s[kind] : 'not computed yet';
  });
}

// ---------- training status + wiring ----------
function renderTrainStatus() {
  const el = $('tXfTrainStatus');
  if (!el) return;
  if (!T_LOSS) {
    el.textContent =
      'Not trained yet — the loss curve fills in when train-loss-transformer.json lands. Same corpus and vocabulary as the RNN, 3 epochs.';
    return;
  }
  const last = T_LOSS.lossHist[T_LOSS.lossHist.length - 1];
  el.textContent =
    'Trained: 3 epochs, ' +
    (T_LOSS.totalSteps || '—') +
    ' steps, final training loss ' +
    fmt(last.loss, 3) +
    ' (training loss is the training signal — the validation numbers in the comparison below are the honest score).';
}

export async function initTransformer() {
  if (T_READY) return;
  T_READY = true;
  await loadLayerData();
  await loadLossFiles();
  wireHeadPicker();
  renderAttnGrid();
  renderLayerCompare();
  renderJourney();
  renderWordTrace();
  renderVsSamples();
  renderTrainStatus();
  drawVsLoss();
}
