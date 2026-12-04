// VARIABLE MAP — the state this tab runs on.
//   TVOCAB / tWordToId / TV — the same word list as the Next Word
//     Prediction tab (10,004 words), its lookup, and its length.
//     The ternary displays read them, never the other tab's copy.
//   T / T_READY — the shipped ternary model: params (rounded
//     weights times one scale each), scales (one per matrix),
//     tern (the -1/0/1 tables), zeroFrac, valLoss, ppl. The
//     ternary Step 5 and chat read T. Built by decodeTernaryModel
//     from weights-ternary.json; change that file's format and
//     this decoder must change with it.
//   T_JSON_BYTES — the size of weights-ternary.json as downloaded.
//     T_TRAIN_REC — the optional training record (display only).
//   T_LIVE_GETTER / T_TOGGLE_DEMO / T_LIVE_TIMER / T_LIVE_WORDS —
//     the live rounding demo: the getter hands over the Next Word
//     Prediction tab's learner (DEMO), the toggle is that tab's
//     Start/Pause switch (same learner, same state), the timer
//     redraws the rounded picture every 500 ms, T_LIVE_WORDS = 24
//     rows shown. Rounding is display-only; the learner
//     underneath keeps its decimals. The picture only moves when
//     the learner trains — press Start training.
//   TDEMO — the tiny hand-worked rounding demo (4 inputs, 4
//     weights): the only place on this tab where YOU change a
//     number and watch the maths answer back.
//   PLOT_WORDS / HEAT_WORDS / ANALOGY_WORDS / SAMPLE_PROMPTS —
//     display lists: which words get drawn, compared, and sampled.
//     Change a list and the pictures change; the model does not.

// AI Brain Tests v4.5 — the -1, 0, 1 matrix experiment. Same small
// model, same words, same job — but every weight in the three big
// matrices is only -1, 0, or +1, times one scale number per matrix.
// Trained with the straight-through estimator: the forward pass uses
// the rounded weights, the learning nudges flow through to hidden
// decimal weights underneath. What ships here is the rounded model —
// real weights, real generation, nothing staged.
import * as R from './rnn.js';

const $ = (id) => document.getElementById(id);
const fmt = (n, d = 2) => Number(n).toFixed(d);
function esc(s) {
  return String(s)
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;');
}
function setDot(id, state) {
  const el = $(id);
  if (el)
    el.className =
      'dot' +
      (state === 'ready'
        ? ' ready'
        : state === 'failed'
          ? ' failed'
          : '');
}
function setBadge(id, text) {
  const el = $(id);
  if (el) el.textContent = text;
}

// ---------- pure maths (same as the Next Word Prediction tab) ----------
function cosine(a, b) {
  let dot = 0,
    na = 0,
    nb = 0;
  for (let i = 0; i < a.length; i++) {
    dot += a[i] * b[i];
    na += a[i] * a[i];
    nb += b[i] * b[i];
  }
  return dot / (Math.sqrt(na) * Math.sqrt(nb) + 1e-12);
}
// PCA to k components: centre, covariance, top-k directions by power
// iteration + deflation. Returns one k-number point per word.
function pcaK(vectors, k) {
  const n = vectors.length,
    d = vectors[0].length;
  const mean = new Float64Array(d);
  vectors.forEach((v) => {
    for (let i = 0; i < d; i++) mean[i] += v[i] / n;
  });
  const X = vectors.map((v) => {
    const r = new Float64Array(d);
    for (let i = 0; i < d; i++) r[i] = v[i] - mean[i];
    return r;
  });
  let C = new Float64Array(d * d);
  for (let i = 0; i < d; i++)
    for (let j = 0; j < d; j++) {
      let s = 0;
      for (let m = 0; m < n; m++) s += X[m][i] * X[m][j];
      C[i * d + j] = s / n;
    }
  function powerIter(M, seed) {
    const rng = R.mulberry32(seed);
    let v = new Float64Array(d);
    for (let i = 0; i < d; i++) v[i] = rng() * 2 - 1;
    for (let it = 0; it < 200; it++) {
      const w = new Float64Array(d);
      for (let i = 0; i < d; i++) {
        let s = 0;
        for (let j = 0; j < d; j++) s += M[i * d + j] * v[j];
        w[i] = s;
      }
      let norm = 0;
      for (let i = 0; i < d; i++) norm += w[i] * w[i];
      norm = Math.sqrt(norm) || 1;
      for (let i = 0; i < d; i++) v[i] = w[i] / norm;
    }
    return v;
  }
  const comps = [];
  for (let c = 0; c < k; c++) {
    const v = powerIter(C, 7 + c * 14);
    comps.push(v);
    let lam = 0;
    for (let i = 0; i < d; i++) {
      let t = 0;
      for (let j = 0; j < d; j++) t += C[i * d + j] * v[j];
      lam += v[i] * t;
    }
    const C2 = new Float64Array(d * d);
    for (let i = 0; i < d; i++)
      for (let j = 0; j < d; j++)
        C2[i * d + j] = C[i * d + j] - lam * v[i] * v[j];
    C = C2;
  }
  return X.map((x) =>
    comps.map((v) => {
      let s = 0;
      for (let i = 0; i < d; i++) s += x[i] * v[i];
      return s;
    })
  );
}
// Scale each PCA axis to unit spread — display scaling only.
function normalizeAxes(pts) {
  const k = pts[0].length;
  const out = pts.map((p) => p.slice());
  for (let a = 0; a < k; a++) {
    let mean = 0;
    out.forEach((p) => {
      mean += p[a] / out.length;
    });
    let sd = 0;
    out.forEach((p) => {
      sd += ((p[a] - mean) * (p[a] - mean)) / out.length;
    });
    sd = Math.sqrt(sd) || 1;
    out.forEach((p) => {
      p[a] = (p[a] - mean) / sd;
    });
  }
  return out;
}

const PLOT_WORDS = [
  'king',
  'queen',
  'man',
  'woman',
  'boy',
  'girl',
  'dog',
  'cat',
  'bird',
  'fish',
  'paris',
  'france',
  'london',
  'england',
  'water',
  'food',
  'bread',
  'cheese',
  'sun',
  'moon',
  'star',
  'sky',
  'car',
  'book',
  'school',
  'house',
  'tree',
  'flower'
];
const HEAT_WORDS = ['king', 'queen', 'man', 'woman', 'dog', 'cat'];
const ANALOGY_WORDS = { a: 'king', b: 'man', c: 'woman', d: 'queen' };
const SAMPLE_PROMPTS = [
  'the cat sat on the',
  'the sun is',
  'dogs are',
  'in the morning',
  'the king of',
  'water is',
  'people like to',
  'a big red'
];

// ---------- state ----------
let TVOCAB = null,
  tWordToId = null,
  TV = 0;
// { params, V, E, H, scales, tern, zeroFrac, valLoss, ppl }
let T = null;
let T_READY = false;
let T_JSON_BYTES = 0;
let T_TRAIN_REC = null;

// ---------- decoding the shipped ternary weights ----------
// File format (weights-ternary.json): { scales: [aWe, aWxh, aWhh],
//   ternary: base64 of 2-bit-packed bytes — 4 weights per byte, code
//   = v+1 where v in {-1,0,1} maps to {0,1,2}, first weight in the
//   lowest 2 bits, packed in order We, Wxh, Whh; bh/by: base64 of
//   float16 bytes; valLoss, ppl }.
function decodeTernaryModel(j) {
  const scales = j.scales;
  const bytes = R.b64decode(j.ternary);
  const counts = [TV * R.E, R.E * R.H, R.H * R.H];
  const names = ['We', 'Wxh', 'Whh'];
  const tern = {},
    params = {};
  let n = 0;
  counts.forEach((count, k) => {
    const arr = new Int8Array(count);
    const f = new Float32Array(count);
    for (let i = 0; i < count; i++) {
      const byte = bytes[n >> 2];
      const code = (byte >> ((n & 3) * 2)) & 3;
      const v = code - 1;
      arr[i] = v;
      f[i] = scales[k] * v;
      n++;
    }
    tern[names[k]] = arr;
    params[names[k]] = f;
  });
  const decBias = (b64) => {
    const u8 = R.b64decode(b64);
    const u16 = new Uint16Array(
      u8.buffer,
      u8.byteOffset,
      Math.floor(u8.byteLength / 2)
    );
    const out = new Float32Array(u16.length);
    for (let i = 0; i < u16.length; i++)
      out[i] = R.halfBitsToFloat(u16[i]);
    return out;
  };
  params.bh = decBias(j.bh);
  params.by = decBias(j.by);
  const zeroFrac = {};
  names.forEach((nm) => {
    let z = 0;
    const a = tern[nm];
    for (let i = 0; i < a.length; i++) if (a[i] === 0) z++;
    zeroFrac[nm] = z / a.length;
  });
  return { params, scales, tern, zeroFrac };
}

// ---------- loading ----------
export async function initTernary(getLiveDemo, toggleDemo) {
  if (T_READY) return;
  try {
    const res = await fetch('vocab.json');
    if (!res.ok) throw new Error('vocab.json: HTTP ' + res.status);
    TVOCAB = await res.json();
    TV = TVOCAB.length;
    tWordToId = new Map(TVOCAB.map((w, i) => [w, i]));
    setDot('tVocabDot', 'ready');
    setBadge(
      'tVocabBadge',
      'Vocabulary — ' +
        TV.toLocaleString() +
        ' words ready (the same 10,000 most common English words)'
    );
  } catch (e) {
    setDot('tVocabDot', 'failed');
    setBadge(
      'tVocabBadge',
      'Vocabulary — failed to load: ' + e.message
    );
    return;
  }
  try {
    const res = await fetch('weights-ternary.json');
    if (!res.ok)
      throw new Error('weights-ternary.json: HTTP ' + res.status);
    const text = await res.text();
    T_JSON_BYTES = text.length;
    const j = JSON.parse(text);
    const dec = decodeTernaryModel(j);
    T = {
      params: dec.params,
      V: TV,
      E: R.E,
      H: R.H,
      scales: dec.scales,
      tern: dec.tern,
      zeroFrac: dec.zeroFrac,
      valLoss: j.valLoss,
      ppl: j.ppl
    };
    T_READY = true;
    setDot('tWeightsDot', 'ready');
    setBadge(
      'tWeightsBadge',
      'Ternary weights — ready (' +
        (648448).toLocaleString() +
        ' weights, each −1, 0, or +1)'
    );
    $('tLoadDetail').textContent =
      'Same architecture as the main model: embedding 64, hidden 64, tied output weights, ' +
      R.paramCount(TV).toLocaleString() +
      ' parameters. The only difference is what the weights are allowed to be.';
    $('tNextBtn').disabled = false;
    $('tKeepBtn').disabled = false;
    $('tChatInput').disabled = false;
    $('tChatSend').disabled = false;
    $('tNextStatus').textContent =
      'Ready — predicting with the ternary model.';
    $('tChatStatus').textContent =
      'Ready — the ternary model is listening.';
    // Wire the ask boxes as soon as the weights are ready — before
    // any visual renders. The handlers guard on T_READY, so wiring
    // early is safe, and a visual that fails to render can no
    // longer leave the buttons unwired (and dead).
    wireTControls();
  } catch (e) {
    setDot('tWeightsDot', 'failed');
    setBadge(
      'tWeightsBadge',
      'Ternary weights — failed to load: ' + e.message
    );
    $('tNextStatus').textContent =
      'The ternary weights could not load. ' + e.message;
    $('tChatStatus').textContent =
      'The ternary weights could not load. ' + e.message;
    return;
  }
  // Rendering is separate from loading: a visual that fails to
  // render is a rendering failure, not a weights failure, and it
  // must not pretend otherwise or touch the ask boxes (wired
  // above). The failure is written on the detail line instead.
  try {
    renderAllTernary();
  } catch (e) {
    const d = $('tLoadDetail');
    if (d)
      d.textContent =
        'The ternary weights loaded and the ask boxes work, but a visual on this tab could not render: ' +
        e.message;
  }
  // Training record is optional — the numbers still show without it.
  try {
    const res = await fetch('ternary-train-loss.json');
    if (res.ok) {
      T_TRAIN_REC = await res.json();
      renderTPreStats();
    }
  } catch (e) {
    /* optional */
  }
  // The live demo runs even if the shipped ternary weights failed to
  // load: it shows the Next Word Prediction tab's live learner,
  // not the shipped weights.
  startTLiveDemo(getLiveDemo, toggleDemo);
}

// ---------- live ternary learner: the Next Word Prediction tab's
// learner, rounded ----------
// ----------
// Same learner, same weights — every number rounded
// to -1, 0, or +1 for display only. The learner underneath keeps its
// decimals.
let T_LIVE_GETTER = null;
let T_TOGGLE_DEMO = null;
let T_LIVE_TIMER = null;
const T_LIVE_WORDS = 24; // first 24 words x 64 numbers
function ternaryRound(v) {
  return v >= 0.5 ? 1 : v <= -0.5 ? -1 : 0;
}

// The ternary tab's Start training button drives the SAME live
// learner as the Next Word Prediction tab's buttons — one learner,
// three buttons, one state (DEMO.running). The rounding demo
// itself never trains anything: it only redraws the learner's
// weights, rounded, twice a second. So when the learner is
// paused, the picture is still — the button gates the movement,
// not the drawing.
function syncTStartBtn() {
  const btn = $('tStartBtn');
  if (!btn) return;
  const demo = T_LIVE_GETTER ? T_LIVE_GETTER() : null;
  if (!demo || !demo.rnn) {
    btn.textContent = 'Start training';
  } else if (demo.running) {
    btn.textContent = 'Pause training';
  } else {
    btn.textContent =
      demo.steps > 0 ? 'Resume training' : 'Start training';
  }
  const st = $('tTrainStatus');
  if (st)
    st.textContent =
      !demo || !demo.rnn
        ? 'Live learner — waiting. Press Start training to begin.'
        : demo.running
          ? 'Live learner — training now, step ' +
            demo.steps +
            '.'
          : demo.steps > 0
            ? 'Live learner — paused at step ' +
              demo.steps +
              '. Press Resume training to continue.'
            : 'Live learner — ready and waiting. ' +
              'Press Start training to begin.';
}
window.__syncTernaryStartBtn = syncTStartBtn;

function startTLiveDemo(getLiveDemo, toggleDemo) {
  T_LIVE_GETTER =
    typeof getLiveDemo === 'function' ? getLiveDemo : null;
  T_TOGGLE_DEMO =
    typeof toggleDemo === 'function' ? toggleDemo : null;
  const btn = $('tStartBtn');
  if (btn && !btn.dataset.wired) {
    btn.dataset.wired = '1';
    btn.addEventListener('click', () => {
      if (T_TOGGLE_DEMO) T_TOGGLE_DEMO();
    });
  }
  syncTStartBtn();
  if (T_LIVE_TIMER) return;
  renderTLive();
  T_LIVE_TIMER = setInterval(renderTLive, 500);
}

function renderTLive() {
  const cv = $('tLiveCanvas'),
    statusEl = $('tLiveStatus'),
    statsEl = $('tLiveStats');
  if (!cv || !statusEl || !statsEl) return;
  syncTStartBtn();
  // only draw while this tab is showing
  if ($('ternaryView').hidden) return;
  const demo = T_LIVE_GETTER ? T_LIVE_GETTER() : null;
  if (!demo || !demo.rnn) {
    statusEl.textContent =
      'The live learner has not started yet — press Start training at the top of this tab to begin.';
    return;
  }
  const We = demo.rnn.params.We;
  const ctx = cv.getContext('2d');
  const W = cv.width,
    H = cv.height;
  // Offscreen: one pixel per weight (64 wide x 24 tall), then scaled
  // up.
  const off = document.createElement('canvas');
  off.width = R.E;
  off.height = T_LIVE_WORDS;
  const octx = off.getContext('2d');
  const img = octx.createImageData(R.E, T_LIVE_WORDS);
  let zeros = 0,
    ones = 0;
  const total = R.E * T_LIVE_WORDS;
  for (let r = 0; r < T_LIVE_WORDS; r++) {
    for (let c = 0; c < R.E; c++) {
      const v = ternaryRound(We[r * R.E + c]);
      if (v === 0) zeros++;
      else if (v === 1) ones++;
      const o = (r * R.E + c) * 4;
      if (v === 1) {
        img.data[o] = 255;
        img.data[o + 1] = 179;
        img.data[o + 2] = 123;
        img.data[o + 3] = 255;
      } else if (v === -1) {
        img.data[o] = 47;
        img.data[o + 1] = 111;
        img.data[o + 2] = 237;
        img.data[o + 3] = 255;
      } else {
        img.data[o] = 35;
        img.data[o + 1] = 42;
        img.data[o + 2] = 54;
        img.data[o + 3] = 255;
      }
    }
  }
  octx.putImageData(img, 0, 0);
  ctx.imageSmoothingEnabled = true;
  ctx.drawImage(off, 0, 0, W, H);
  const avg = demo.lossHist.length
    ? demo.lossHist.slice(-20).reduce((a, c) => a + c, 0) /
      Math.min(20, demo.lossHist.length)
    : null;
  const wordList = TVOCAB
    ? TVOCAB.slice(0, T_LIVE_WORDS).join(', ')
    : 'the first 24 words in vocabulary order';
  statusEl.textContent =
    'Live — step ' +
    demo.steps +
    (demo.running
      ? ' (training now)'
      : ' (paused — press Start training at the top of this tab to resume)') +
    ' · first ' +
    T_LIVE_WORDS +
    ' words × 64 numbers, rounded to −1, 0, +1.';
  statsEl.innerHTML =
    'Rows, top to bottom: ' +
    esc(wordList) +
    '.<br>' +
    'Rounded just now: <b>' +
    ((zeros / total) * 100).toFixed(1) +
    '% zeros</b> (skipped) · ' +
    ((ones / total) * 100).toFixed(1) +
    '% +1 · ' +
    (((total - zeros - ones) / total) * 100).toFixed(1) +
    '% −1 · ' +
    'recent loss (sampled): <b>' +
    (avg === null ? '—' : fmt(avg, 3)) +
    '</b> · step ' +
    demo.steps +
    '.';
}

function renderAllTernary() {
  renderTCompare();
  buildTMathDemo();
  renderTRealMath();
  renderTMatrix();
  renderTRaw();
  buildTWordChips();
  showTVector('king');
  computeT3d();
  tSetup3d();
  buildTAnglePickers();
  renderTAngle();
  renderTSimHeatmap();
  renderTModelStats();
  buildTLayerList();
  renderTFwdDisplay();
  renderTPreStats();
  renderTPreSamples();
  tRunNextWord();
}

// ---------- what it costs, what it saves ----------
function renderTCompare() {
  const el = $('tCompareStats');
  if (!el || !T_READY) return;
  const tKB = Math.round(T_JSON_BYTES / 1024);
  const rows = [
    ['Parameters', '658,516', '658,516'],
    ['Weight values', 'decimals (16-bit floats)', '−1, 0, +1 only'],
    ['Bits per weight', '16', '1.58'],
    ['Weights file', 'about 1.7 MB', 'about ' + tKB + ' KB'],
    ['Multiplications per dot product', '64', '0 (then one × α)'],
    [
      'Embedding weights that are 0',
      '— (decimals are almost never exactly 0)',
      (T.zeroFrac.We * 100).toFixed(1) + '% skipped'
    ],
    ['Validation loss', '4.45', fmt(T.valLoss, 2)],
    ['Perplexity (lower is better)', '~86', '~' + Math.round(T.ppl)]
  ];
  el.innerHTML =
    '<table class="sim-table"><tr><th></th><th>Float model</th><th>−1, 0, 1 model</th></tr>' +
    rows
      .map(
        ([k, a, b]) =>
          '<tr><th>' +
          k +
          '</th><td>' +
          a +
          '</td><td>' +
          b +
          '</td></tr>'
      )
      .join('') +
    '</table>';
}

// ---------- the maths, changed: interactive dot product ----------
const TDEMO = { x: [0.8, -1.2, 0.5, 1.6], w: [1, 0, -1, 1] };
function buildTMathDemo() {
  const el = $('tMathDemo');
  if (!el) return;
  el.innerHTML = '';
  const inRow = document.createElement('div');
  inRow.className = 'md-row';
  inRow.innerHTML = '<span class="md-lab">Inputs</span>';
  TDEMO.x.forEach((v, i) => {
    const cell = document.createElement('div');
    cell.className = 'md-cell';
    cell.innerHTML =
      '<input type="range" min="-2" max="2" step="0.1" value="' +
      v +
      '"><span class="md-val">' +
      fmt(v, 1) +
      '</span>';
    const slider = cell.querySelector('input');
    slider.addEventListener('input', () => {
      TDEMO.x[i] = parseFloat(slider.value);
      cell.querySelector('.md-val').textContent = fmt(TDEMO.x[i], 1);
      renderTMathDemo();
    });
    inRow.appendChild(cell);
  });
  el.appendChild(inRow);
  const wRow = document.createElement('div');
  wRow.className = 'md-row';
  wRow.innerHTML = '<span class="md-lab">Weights (tap)</span>';
  TDEMO.w.forEach((v, i) => {
    const cell = document.createElement('div');
    cell.className = 'md-cell';
    const b = document.createElement('button');
    b.className = 't-wbtn';
    b.dataset.v = String(v);
    b.textContent = (v > 0 ? '+' : '') + v;
    b.addEventListener('click', () => {
      TDEMO.w[i] = TDEMO.w[i] === 1 ? 0 : TDEMO.w[i] === 0 ? -1 : 1;
      b.dataset.v = String(TDEMO.w[i]);
      b.textContent = (TDEMO.w[i] > 0 ? '+' : '') + TDEMO.w[i];
      cell.querySelector('.md-val').textContent =
        TDEMO.w[i] === 1
          ? 'add'
          : TDEMO.w[i] === -1
            ? 'subtract'
            : 'skip';
      renderTMathDemo();
    });
    cell.appendChild(b);
    cell.insertAdjacentHTML(
      'beforeend',
      '<span class="md-val">' +
        (v === 1 ? 'add' : v === -1 ? 'subtract' : 'skip') +
        '</span>'
    );
    wRow.appendChild(cell);
  });
  el.appendChild(wRow);
  const res = document.createElement('div');
  res.id = 'tMathDemoOut';
  el.appendChild(res);
  renderTMathDemo();
}
function renderTMathDemo() {
  const out = $('tMathDemoOut');
  if (!out) return;
  const { x, w } = TDEMO;
  let floatSum = 0,
    ternSum = 0;
  const floatTerms = [],
    ternTerms = [];
  for (let i = 0; i < 4; i++) {
    const prod = x[i] * w[i];
    floatSum += prod;
    floatTerms.push(
      fmt(x[i], 1) +
        '×' +
        (w[i] > 0 ? '+' : '') +
        w[i] +
        ' = ' +
        fmt(prod, 2)
    );
    if (w[i] === 1) {
      ternTerms.push('+' + fmt(x[i], 1));
      ternSum += x[i];
    } else if (w[i] === -1) {
      ternTerms.push('−' + fmt(Math.abs(x[i]), 1));
      ternSum -= x[i];
    } else ternTerms.push('skip');
  }
  out.innerHTML =
    '<div class="md-terms" style="margin-top:10px"><b>Float way:</b> ' +
    floatTerms.join(' &nbsp;+&nbsp; ') +
    '</div>' +
    '<div class="md-total">Float total: <b>' +
    fmt(floatSum, 2) +
    '</b> &nbsp;·&nbsp; multiplications: <b>4</b></div>' +
    '<div class="md-terms" style="margin-top:8px"><b>Ternary way:</b> ' +
    ternTerms.join(' &nbsp;·&nbsp; ') +
    '</div>' +
    '<div class="md-total">Ternary total: <b>' +
    fmt(ternSum, 2) +
    '</b> &nbsp;·&nbsp; multiplications: <b>0</b></div>' +
    '<div style="color:#9aa0b0;font-size:0.85rem;margin-top:6px">Same answer. In the real model each dot product has 64 terms, not 4 — 64 multiplications become 0, plus one multiply by the scale number α at the end.</div>';
}

// ---------- one real dot product, from the real model ----------
function renderTRealMath() {
  const el = $('tRealMath');
  if (!el || !T_READY) return;
  const We = T.params.We,
    Wxh = T.params.Wxh,
    bh = T.params.bh;
  const aWxh = T.scales[1];
  const kingId = tWordToId.get('king');
  const j = 0; // first hidden unit
  let floatSum = bh[j];
  const floatTerms = [];
  let addSub = 0;
  const ternTerms = [];
  const tcol = T.tern.Wxh;
  for (let i = 0; i < R.E; i++) {
    const xi = We[kingId * R.E + i];
    const wij = Wxh[i * R.H + j];
    floatSum += xi * wij;
    const tij = tcol[i * R.H + j];
    if (tij === 1) addSub += xi;
    else if (tij === -1) addSub -= xi;
    if (i < 8) {
      floatTerms.push(
        fmt(xi, 2) + '×' + fmt(wij, 3) + ' = ' + fmt(xi * wij, 3)
      );
      ternTerms.push(
        tij === 1
          ? '+' + fmt(xi, 2)
          : tij === -1
            ? '−' + fmt(Math.abs(xi), 2)
            : 'skip'
      );
    }
  }
  const ternSum = bh[j] + aWxh * addSub;
  el.innerHTML =
    'Hidden unit 0, after reading “king”. Its sum is the bias plus 64 products — here are the first 8 of each way, then the full totals:' +
    '<div class="row"><span>Float way, first 8 products</span></div>' +
    '<div style="color:#9aa0b0;font-size:0.85rem">' +
    floatTerms.join(' · ') +
    ' · … (56 more)</div>' +
    '<div class="row"><span>Float total (bias + all 64 products)</span><b>' +
    fmt(floatSum, 4) +
    '</b></div>' +
    '<div class="row"><span>Ternary way, first 8 terms</span></div>' +
    '<div style="color:#9aa0b0;font-size:0.85rem">' +
    ternTerms.join(' · ') +
    ' · … (56 more) — then × α (' +
    fmt(aWxh, 3) +
    ') once</div>' +
    '<div class="row"><span>Ternary total (bias + α × the adds/subtracts)</span><b>' +
    fmt(ternSum, 4) +
    '</b></div>' +
    '<div style="color:#9aa0b0;font-size:0.85rem;margin-top:6px">Same number, to within rounding. The float way did 64 multiplications; the ternary way did 0 — it only added, subtracted, and skipped, then multiplied once by α.</div>';
}

// ---------- the ternary table: full heatmap (three colours)
// ----------
let T_MATRIX_SEL = null;
function renderTMatrix() {
  const cv = $('tMatrixCanvas');
  if (!cv || !T_READY) return;
  const ctx = cv.getContext('2d');
  const W = cv.width,
    H = cv.height;
  // Offscreen: one pixel per weight (64 wide x V tall), then scaled
  // down.
  const off = document.createElement('canvas');
  off.width = R.E;
  off.height = TV;
  const octx = off.getContext('2d');
  const img = octx.createImageData(R.E, TV);
  const We = T.tern.We;
  for (let r = 0; r < TV; r++) {
    for (let c = 0; c < R.E; c++) {
      const v = We[r * R.E + c];
      const o = (r * R.E + c) * 4;
      if (v === 1) {
        img.data[o] = 255;
        img.data[o + 1] = 179;
        img.data[o + 2] = 123;
        img.data[o + 3] = 255;
      } else if (v === -1) {
        img.data[o] = 47;
        img.data[o + 1] = 111;
        img.data[o + 2] = 237;
        img.data[o + 3] = 255;
      } else {
        img.data[o] = 35;
        img.data[o + 1] = 42;
        img.data[o + 2] = 54;
        img.data[o + 3] = 255;
      }
    }
  }
  octx.putImageData(img, 0, 0);
  ctx.imageSmoothingEnabled = true;
  ctx.drawImage(off, 0, 0, W, H);
  if (T_MATRIX_SEL !== null) {
    const y = (T_MATRIX_SEL / TV) * H;
    ctx.strokeStyle = '#ffffff';
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(0, y);
    ctx.lineTo(W, y);
    ctx.stroke();
  }
}
function setupTMatrixTap() {
  const cv = $('tMatrixCanvas');
  if (!cv) return;
  cv.addEventListener('click', (e) => {
    if (!T_READY) return;
    const rect = cv.getBoundingClientRect();
    const col = Math.max(
      0,
      Math.min(
        R.E - 1,
        Math.floor(((e.clientX - rect.left) / rect.width) * R.E)
      )
    );
    const row = Math.max(
      0,
      Math.min(
        TV - 1,
        Math.floor(((e.clientY - rect.top) / rect.height) * TV)
      )
    );
    T_MATRIX_SEL = row;
    renderTMatrix();
    const word = TVOCAB[row];
    const v = T.tern.We[row * R.E + col];
    $('tMatrixReadout').textContent =
      'Row ' +
      row +
      ' (“' +
      word +
      '”), axis ' +
      (col + 1) +
      ': ' +
      (v > 0 ? '+1' : String(v)) +
      ' — the real value is ' +
      fmt(T.params.We[row * R.E + col], 3) +
      ' (α × ' +
      (v > 0 ? '+1' : String(v)) +
      ').';
    showTVector(word);
  });
}

// ---------- the raw table: first rows, in table order ----------
function renderTRaw() {
  const cv = $('tRawCanvas');
  if (!cv || !T_READY) return;
  const ctx = cv.getContext('2d');
  const W = cv.width,
    H = cv.height;
  ctx.clearRect(0, 0, W, H);
  ctx.fillStyle = '#10131a';
  ctx.fillRect(0, 0, W, H);
  const rows = 8,
    labelW = 64,
    cw = (W - labelW) / R.E,
    rh = H / rows;
  ctx.font = '11px system-ui, sans-serif';
  for (let r = 0; r < rows; r++) {
    const y = r * rh;
    ctx.fillStyle = '#9aa0b0';
    ctx.textAlign = 'left';
    ctx.fillText(TVOCAB[r], 4, y + rh / 2 + 4);
    for (let c = 0; c < R.E; c++) {
      const v = T.tern.We[r * R.E + c];
      ctx.fillStyle =
        v === 1 ? '#ffb37b' : v === -1 ? '#2f6fed' : '#232a36';
      ctx.fillRect(labelW + c * cw, y + 2, cw - 1, rh - 4);
    }
  }
  $('tRawStatus').textContent =
    'Rows 0–7 of ' +
    TV.toLocaleString() +
    ', in table order. Orange = +1, dark = 0, blue = −1.';
}

// ---------- one word, up close ----------
function buildTWordChips() {
  const el = $('tWordChips');
  if (!el) return;
  el.innerHTML = '';
  PLOT_WORDS.slice(0, 12).forEach((w) => {
    const b = document.createElement('button');
    b.textContent = w;
    b.addEventListener('click', () => showTVector(w));
    el.appendChild(b);
  });
}
function showTVector(word) {
  document
    .querySelectorAll('#tWordChips button')
    .forEach((b) =>
      b.classList.toggle('active', b.textContent === word)
    );
  if (!T_READY) {
    $('tVecStatus').textContent =
      'Waiting for the ternary weights to load…';
    return;
  }
  const id = tWordToId.get(word);
  const row = Array.from(T.tern.We.slice(id * R.E, id * R.E + R.E));
  const cv = $('tVecCanvas');
  const ctx = cv.getContext('2d');
  const W = cv.width,
    H = cv.height;
  ctx.clearRect(0, 0, W, H);
  const cw = W / R.E;
  for (let i = 0; i < R.E; i++) {
    ctx.fillStyle =
      row[i] === 1
        ? '#ffb37b'
        : row[i] === -1
          ? '#2f6fed'
          : '#232a36';
    ctx.fillRect(i * cw, 0, cw - 1, H);
  }
  let n1 = 0,
    n0 = 0,
    nm1 = 0;
  row.forEach((v) => {
    if (v === 1) n1++;
    else if (v === 0) n0++;
    else nm1++;
  });
  $('tVecReadout').textContent =
    '“' +
    word +
    '” as ' +
    R.E +
    ' numbers — first 6: ' +
    row
      .slice(0, 6)
      .map((v) => (v > 0 ? '+' : '') + v)
      .join(', ') +
    ' · +1: ' +
    n1 +
    ', 0: ' +
    n0 +
    ', −1: ' +
    nm1 +
    ' (each × α = ' +
    fmt(T.scales[0], 3) +
    ').';
  $('tVecStatus').textContent =
    'Orange = +1, dark = 0, blue = −1. These are the rounded weights — the model really stores only these three values.';
}

// ---------- 3D vector graph (ternary embeddings) ----------
const TVIEW3D = {
  yaw: 0.6,
  pitch: 0.35,
  selA: 'king',
  selB: 'queen',
  showAnalogy: false,
  analogyStep: 0,
  zoom: 1
};
const TGRAPH3D_F = 8;
const TZOOM3D_MIN = 0.5,
  TZOOM3D_MAX = 4;
let tPca = { pts3: null, labels: null, links: null };

function tProject3d(p, W, H) {
  const [x, y, z] = p;
  const cy1 = Math.cos(TVIEW3D.yaw),
    sy1 = Math.sin(TVIEW3D.yaw);
  const x1 = x * cy1 + z * sy1,
    z1 = -x * sy1 + z * cy1,
    y1 = y;
  const cp = Math.cos(TVIEW3D.pitch),
    sp = Math.sin(TVIEW3D.pitch);
  const y2 = y1 * cp - z1 * sp,
    z2 = y1 * sp + z1 * cp,
    x2 = x1;
  const s = TGRAPH3D_F / (TGRAPH3D_F + z2);
  const scale = Math.min(W, H) * 0.16 * TVIEW3D.zoom;
  return [W / 2 + x2 * scale * s, H / 2 - y2 * scale * s, z2, s];
}

function computeT3d() {
  if (!T_READY) return;
  const We = T.params.We;
  const vecs = PLOT_WORDS.map((w) =>
    Array.from(
      We.slice(tWordToId.get(w) * R.E, tWordToId.get(w) * R.E + R.E)
    )
  );
  tPca.pts3 = normalizeAxes(pcaK(vecs, 3));
  tPca.labels = PLOT_WORDS.slice();
  const links = [];
  for (let i = 0; i < PLOT_WORDS.length; i++)
    for (let j = i + 1; j < PLOT_WORDS.length; j++) {
      if (cosine(vecs[i], vecs[j]) > 0.35) links.push({ i, j });
    }
  tPca.links = links;
  const pairs = [
    ['king', 'queen'],
    ['paris', 'france'],
    ['king', 'dog'],
    ['cat', 'dog'],
    ['sun', 'moon'],
    ['bread', 'cheese']
  ];
  $('tCosineList').innerHTML = pairs
    .map(([a, b]) => {
      const va = Array.from(
        We.slice(tWordToId.get(a) * R.E, tWordToId.get(a) * R.E + R.E)
      );
      const vb = Array.from(
        We.slice(tWordToId.get(b) * R.E, tWordToId.get(b) * R.E + R.E)
      );
      return (
        '<div class="cos-row"><span>“' +
        a +
        '” ↔ “' +
        b +
        '”</span><span class="val">' +
        fmt(cosine(va, vb), 3) +
        '</span></div>'
      );
    })
    .join('');
  $('tGraph3dStatus').textContent =
    'Ternary embeddings — every coordinate built from −1s, 0s, and +1s. ' +
    (links.length
      ? links.length +
        ' connecting line' +
        (links.length === 1 ? '' : 's') +
        ' — pairs whose arrows point together.'
      : 'No connecting lines — with only three values, fewer pairs clear the bar.') +
    ' Drag to turn · pinch or scroll to zoom · double-tap to reset.';
  tDraw3d();
}

function tDraw3d() {
  const cv = $('tGraph3dCanvas');
  if (!cv) return;
  const ctx = cv.getContext('2d');
  const W = cv.width,
    H = cv.height;
  ctx.clearRect(0, 0, W, H);
  ctx.fillStyle = '#10131a';
  ctx.fillRect(0, 0, W, H);
  if (!tPca.pts3) {
    ctx.fillStyle = '#9aa0b0';
    ctx.font = '14px system-ui, sans-serif';
    ctx.textAlign = 'center';
    ctx.fillText(
      'Waiting for the ternary weights to load…',
      W / 2,
      H / 2
    );
    return;
  }
  const pts = tPca.pts3,
    labels = tPca.labels;
  const origin = tProject3d([0, 0, 0], W, H);
  const ox = origin[0],
    oy = origin[1];
  const axes = [
    [1, 0, 0, 'PC1'],
    [0, 1, 0, 'PC2'],
    [0, 0, 1, 'PC3']
  ];
  ctx.font = '11px system-ui, sans-serif';
  ctx.textAlign = 'center';
  axes.forEach(([ax, ay, az, name]) => {
    const p1 = tProject3d([-2.2 * ax, -2.2 * ay, -2.2 * az], W, H);
    const p2 = tProject3d([2.2 * ax, 2.2 * ay, 2.2 * az], W, H);
    ctx.strokeStyle = '#232a36';
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(p1[0], p1[1]);
    ctx.lineTo(p2[0], p2[1]);
    ctx.stroke();
    ctx.fillStyle = '#5b6474';
    ctx.fillText(name, p2[0], p2[1] - 4);
  });
  ctx.strokeStyle = '#2c3340';
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(ox - 6, oy);
  ctx.lineTo(ox + 6, oy);
  ctx.moveTo(ox, oy - 6);
  ctx.lineTo(ox, oy + 6);
  ctx.stroke();
  ctx.fillStyle = '#9aa0b0';
  ctx.fillText('centre', ox, oy + 20);
  const tips = pts.map((p) => tProject3d(p, W, H));
  (tPca.links || []).forEach(({ i, j }) => {
    ctx.strokeStyle = 'rgba(255, 179, 123, 0.8)';
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.moveTo(tips[i][0], tips[i][1]);
    ctx.lineTo(tips[j][0], tips[j][1]);
    ctx.stroke();
  });
  const order = pts
    .map((_, i) => i)
    .sort((a, b) => tips[b][2] - tips[a][2]);
  order.forEach((i) => {
    const [x, y] = tips[i];
    const isA = labels[i] === TVIEW3D.selA,
      isB = labels[i] === TVIEW3D.selB;
    const col = isA ? '#2f6fed' : isB ? '#7be3a8' : '#5b8def';
    ctx.strokeStyle = col;
    ctx.lineWidth = isA || isB ? 3 : 1.5;
    ctx.beginPath();
    ctx.moveTo(ox, oy);
    ctx.lineTo(x, y);
    ctx.stroke();
    const ang = Math.atan2(y - oy, x - ox);
    const ah = isA || isB ? 10 : 7;
    ctx.fillStyle = col;
    ctx.beginPath();
    ctx.moveTo(x, y);
    ctx.lineTo(
      x - ah * Math.cos(ang - 0.45),
      y - ah * Math.sin(ang - 0.45)
    );
    ctx.lineTo(
      x - ah * Math.cos(ang + 0.45),
      y - ah * Math.sin(ang + 0.45)
    );
    ctx.closePath();
    ctx.fill();
  });
  // Arc between the two picked words.
  const ia = labels.indexOf(TVIEW3D.selA),
    ib = labels.indexOf(TVIEW3D.selB);
  if (ia >= 0 && ib >= 0 && ia !== ib) {
    const a = pts[ia],
      b = pts[ib];
    const na = Math.hypot(a[0], a[1], a[2]) || 1,
      nb = Math.hypot(b[0], b[1], b[2]) || 1;
    const ua = [a[0] / na, a[1] / na, a[2] / na],
      ub = [b[0] / nb, b[1] / nb, b[2] / nb];
    const dot = Math.max(
      -1,
      Math.min(1, ua[0] * ub[0] + ua[1] * ub[1] + ua[2] * ub[2])
    );
    const ang = Math.acos(dot);
    if (ang > 0.05) {
      const r = 0.55 * Math.min(na, nb);
      const sinA = Math.sin(ang);
      ctx.strokeStyle = '#ffb37b';
      ctx.lineWidth = 2.5;
      ctx.beginPath();
      for (let t = 0; t <= 20; t++) {
        const f = t / 20;
        const w1 = Math.sin((1 - f) * ang) / sinA,
          w2 = Math.sin(f * ang) / sinA;
        const p = [
          r * (w1 * ua[0] + w2 * ub[0]),
          r * (w1 * ua[1] + w2 * ub[1]),
          r * (w1 * ua[2] + w2 * ub[2])
        ];
        const q = tProject3d(p, W, H);
        if (t === 0) ctx.moveTo(q[0], q[1]);
        else ctx.lineTo(q[0], q[1]);
      }
      ctx.stroke();
    }
  }
  // Analogy path: king, minus man, plus woman.
  if (TVIEW3D.showAnalogy && TVIEW3D.analogyStep >= 1) {
    const ik = labels.indexOf(ANALOGY_WORDS.a),
      im = labels.indexOf(ANALOGY_WORDS.b),
      iw = labels.indexOf(ANALOGY_WORDS.c),
      iq = labels.indexOf(ANALOGY_WORDS.d);
    if (ik >= 0 && im >= 0 && iw >= 0 && iq >= 0) {
      const P0 = pts[ik];
      const P1 = [
        P0[0] - pts[im][0],
        P0[1] - pts[im][1],
        P0[2] - pts[im][2]
      ];
      const P2 = [
        P1[0] + pts[iw][0],
        P1[1] + pts[iw][1],
        P1[2] + pts[iw][2]
      ];
      const q0 = tProject3d(P0, W, H),
        q1 = tProject3d(P1, W, H),
        q2 = tProject3d(P2, W, H);
      const qt = tips[iq];
      ctx.strokeStyle = '#ffb37b';
      ctx.lineWidth = 2.5;
      ctx.beginPath();
      ctx.moveTo(q0[0], q0[1]);
      ctx.lineTo(q1[0], q1[1]);
      ctx.stroke();
      ctx.fillStyle = '#ffb37b';
      ctx.font = '11px system-ui, sans-serif';
      ctx.fillText(
        '1 · − man',
        (q0[0] + q1[0]) / 2 + 6,
        (q0[1] + q1[1]) / 2 - 4
      );
      if (TVIEW3D.analogyStep >= 2) {
        ctx.strokeStyle = '#7be3a8';
        ctx.lineWidth = 2.5;
        ctx.beginPath();
        ctx.moveTo(q1[0], q1[1]);
        ctx.lineTo(q2[0], q2[1]);
        ctx.stroke();
        ctx.fillStyle = '#7be3a8';
        ctx.fillText(
          '2 · + woman',
          (q1[0] + q2[0]) / 2 + 6,
          (q1[1] + q2[1]) / 2 - 4
        );
        ctx.fillStyle = '#ffb37b';
        ctx.beginPath();
        ctx.arc(q2[0], q2[1], 6, 0, Math.PI * 2);
        ctx.fill();
        ctx.strokeStyle = '#10131a';
        ctx.lineWidth = 2;
        ctx.beginPath();
        ctx.arc(q2[0], q2[1], 6, 0, Math.PI * 2);
        ctx.stroke();
        ctx.fillStyle = '#e8eaf0';
        ctx.font = 'bold 11px system-ui, sans-serif';
        ctx.fillText('king − man + woman', q2[0] + 9, q2[1] - 6);
        const r = tAnalogyResult || tComputeAnalogy();
        ctx.strokeStyle = 'rgba(232, 234, 240, 0.6)';
        ctx.lineWidth = 1.5;
        ctx.setLineDash([5, 4]);
        ctx.beginPath();
        ctx.moveTo(q2[0], q2[1]);
        ctx.lineTo(qt[0], qt[1]);
        ctx.stroke();
        ctx.setLineDash([]);
        if (r) {
          ctx.fillStyle = '#9aa0b0';
          ctx.font = '11px system-ui, sans-serif';
          ctx.fillText(
            'cos to queen: ' + fmt(r.cosToD, 3),
            (q2[0] + qt[0]) / 2 + 6,
            (q2[1] + qt[1]) / 2 - 4
          );
        }
      }
    }
  }
  // Labels on top — picked words first, the rest skipped on
  // collision.
  ctx.font = '12px system-ui, sans-serif';
  ctx.textAlign = 'center';
  const placedBoxes = [];
  const labelOrder = [];
  const iaL = labels.indexOf(TVIEW3D.selA),
    ibL = labels.indexOf(TVIEW3D.selB);
  if (iaL >= 0) labelOrder.push(iaL);
  if (ibL >= 0 && ibL !== iaL) labelOrder.push(ibL);
  order.forEach((i) => {
    if (labelOrder.indexOf(i) < 0) labelOrder.push(i);
  });
  labelOrder.forEach((i) => {
    const [x, y] = tips[i];
    const w = ctx.measureText(labels[i]).width;
    const box = {
      x0: x - w / 2 - 3,
      x1: x + w / 2 + 3,
      y0: y - 19,
      y1: y - 5
    };
    if (
      placedBoxes.some(
        (b) =>
          box.x0 < b.x1 &&
          box.x1 > b.x0 &&
          box.y0 < b.y1 &&
          box.y1 > b.y0
      )
    )
      return;
    placedBoxes.push(box);
    const isA = labels[i] === TVIEW3D.selA,
      isB = labels[i] === TVIEW3D.selB;
    ctx.fillStyle = isA || isB ? '#ffffff' : '#e8eaf0';
    ctx.fillText(labels[i], x, y - 8);
  });
}

function tSetup3d() {
  const cv = $('tGraph3dCanvas');
  if (!cv) return;
  cv.style.touchAction = 'none';
  const pointers = new Map();
  let pinchDist = 0,
    pinched = false;
  let lastTapAt = 0,
    lastTapX = 0,
    lastTapY = 0;
  cv.addEventListener('pointerdown', (e) => {
    cv.setPointerCapture(e.pointerId);
    pointers.set(e.pointerId, {
      x: e.clientX,
      y: e.clientY,
      downX: e.clientX,
      downY: e.clientY
    });
    if (pointers.size === 2) {
      const [a, b] = [...pointers.values()];
      pinchDist = Math.hypot(a.x - b.x, a.y - b.y);
      pinched = true;
    }
  });
  cv.addEventListener('pointermove', (e) => {
    const p = pointers.get(e.pointerId);
    if (!p) return;
    const dx = e.clientX - p.x,
      dy = e.clientY - p.y;
    pointers.set(e.pointerId, {
      x: e.clientX,
      y: e.clientY,
      downX: p.downX,
      downY: p.downY
    });
    if (pointers.size === 2) {
      const [a, b] = [...pointers.values()];
      const d = Math.hypot(a.x - b.x, a.y - b.y);
      if (pinchDist > 0 && d > 0) {
        TVIEW3D.zoom = Math.max(
          TZOOM3D_MIN,
          Math.min(TZOOM3D_MAX, TVIEW3D.zoom * (d / pinchDist))
        );
        pinchDist = d;
        tDraw3d();
      }
    } else if (pointers.size === 1) {
      TVIEW3D.yaw += dx * 0.01;
      TVIEW3D.pitch = Math.max(
        -1.2,
        Math.min(1.2, TVIEW3D.pitch + dy * 0.01)
      );
      tDraw3d();
    }
  });
  const endPointer = (e) => {
    const p = pointers.get(e.pointerId);
    const wasTap =
      p &&
      pointers.size === 1 &&
      !pinched &&
      e.pointerType === 'touch' &&
      Math.hypot(e.clientX - p.downX, e.clientY - p.downY) < 10;
    pointers.delete(e.pointerId);
    if (pointers.size === 0) {
      if (wasTap) {
        const now = performance.now();
        if (
          now - lastTapAt < 300 &&
          Math.hypot(e.clientX - lastTapX, e.clientY - lastTapY) < 30
        ) {
          TVIEW3D.zoom = 1;
          tDraw3d();
          lastTapAt = 0;
        } else {
          lastTapAt = now;
          lastTapX = e.clientX;
          lastTapY = e.clientY;
        }
      }
      pinched = false;
      pinchDist = 0;
    } else if (pointers.size === 1) {
      pinchDist = 0;
    }
  };
  cv.addEventListener('pointerup', endPointer);
  cv.addEventListener('pointercancel', endPointer);
  cv.addEventListener(
    'wheel',
    (e) => {
      e.preventDefault();
      TVIEW3D.zoom = Math.max(
        TZOOM3D_MIN,
        Math.min(
          TZOOM3D_MAX,
          TVIEW3D.zoom * Math.exp(-e.deltaY * 0.0015)
        )
      );
      tDraw3d();
    },
    { passive: false }
  );
  cv.addEventListener('dblclick', () => {
    TVIEW3D.zoom = 1;
    tDraw3d();
  });
  const reset = $('tGraph3dReset');
  if (reset)
    reset.addEventListener('click', () => {
      TVIEW3D.yaw = 0.6;
      TVIEW3D.pitch = 0.35;
      TVIEW3D.zoom = 1;
      tDraw3d();
    });
}

// ---------- interactive angle ----------
function buildTAnglePickers() {
  const a = $('tAngleA'),
    b = $('tAngleB');
  if (!a || !b) return;
  PLOT_WORDS.forEach((w) => {
    const o1 = document.createElement('option');
    o1.value = w;
    o1.textContent = w;
    a.appendChild(o1);
    const o2 = document.createElement('option');
    o2.value = w;
    o2.textContent = w;
    b.appendChild(o2);
  });
  a.value = 'king';
  b.value = 'queen';
  a.addEventListener('change', renderTAngle);
  b.addEventListener('change', renderTAngle);
}
function renderTAngle() {
  const mathEl = $('tAngleMath');
  if (!mathEl) return;
  if (!T_READY) {
    mathEl.textContent = 'Waiting for the ternary weights to load…';
    return;
  }
  const wa = $('tAngleA').value,
    wb = $('tAngleB').value;
  const We = T.params.We;
  const va = Array.from(
    We.slice(tWordToId.get(wa) * R.E, tWordToId.get(wa) * R.E + R.E)
  );
  const vb = Array.from(
    We.slice(tWordToId.get(wb) * R.E, tWordToId.get(wb) * R.E + R.E)
  );
  let dot = 0,
    na = 0,
    nb = 0,
    zeros = 0;
  const firstProds = [];
  for (let i = 0; i < R.E; i++) {
    const prod = va[i] * vb[i];
    dot += prod;
    na += va[i] * va[i];
    nb += vb[i] * vb[i];
    if (prod === 0) zeros++;
    if (i < 6)
      firstProds.push(
        fmt(va[i], 2) + '×' + fmt(vb[i], 2) + '=' + fmt(prod, 3)
      );
  }
  na = Math.sqrt(na);
  nb = Math.sqrt(nb);
  const cos = dot / (na * nb + 1e-12);
  const angleDeg =
    (Math.acos(Math.max(-1, Math.min(1, cos))) * 180) / Math.PI;
  let dist2 = 0;
  for (let i = 0; i < R.E; i++)
    dist2 += (va[i] - vb[i]) * (va[i] - vb[i]);
  const dist = Math.sqrt(dist2);
  const mEl = $('tMeasures');
  if (mEl) {
    mEl.innerHTML =
      '<div class="measure-box"><div class="num">' +
      fmt(cos, 3) +
      '</div><div class="lbl">Cosine similarity</div><div class="sub">the angle — direction only. 1 = same way, 0 = unrelated.</div></div>' +
      '<div class="measure-box"><div class="num">' +
      fmt(dot, 3) +
      '</div><div class="lbl">Dot product</div><div class="sub">direction × length — the raw component-by-component sum.</div></div>' +
      '<div class="measure-box"><div class="num">' +
      fmt(dist, 3) +
      '</div><div class="lbl">Euclidean distance</div><div class="sub">the gap between the arrow tips. Smaller = closer together.</div></div>';
  }
  TVIEW3D.selA = wa;
  TVIEW3D.selB = wb;
  tDraw3d();
  mathEl.innerHTML =
    '<div class="row"><span>Dot product — multiply component by component, add them up</span><b>' +
    fmt(dot, 3) +
    '</b></div>' +
    '<div style="color:#9aa0b0;font-size:0.85rem;margin:2px 0 6px">First 6 of the 64 products: ' +
    esc(firstProds.join(' · ')) +
    ' · … (58 more) → sum ' +
    fmt(dot, 3) +
    '</div>' +
    '<div style="color:#9aa0b0;font-size:0.85rem;margin:2px 0 6px">Of the 64 products, <b>' +
    zeros +
    ' are zero</b> — one side or the other is 0, so the ternary model skips them. The dot product is built from the ' +
    (64 - zeros) +
    ' that are left.</div>' +
    '<div class="row"><span>Length of “' +
    esc(wa) +
    '” (|A|)</span><b>' +
    fmt(na, 3) +
    '</b></div>' +
    '<div class="row"><span>Length of “' +
    esc(wb) +
    '” (|B|)</span><b>' +
    fmt(nb, 3) +
    '</b></div>' +
    '<div class="row"><span>Cosine similarity = dot ÷ (|A| × |B|)</span><b>' +
    fmt(cos, 3) +
    '</b></div>' +
    '<div class="row"><span>Angle between the arrows = arccos(cosine)</span><b>' +
    fmt(angleDeg, 1) +
    '°</b></div>' +
    '<div style="color:#9aa0b0;font-size:0.85rem;margin-top:6px">' +
    (cos > 0.5
      ? 'A small angle — these words point nearly the same way. That is what “similar” means to a model.'
      : cos > 0.1
        ? 'A medium angle — somewhat related, but pointing in different directions.'
        : 'A wide angle — these words point in different directions. To the model, they are unrelated.') +
    ' The angle in degrees is exact (from the full 64 numbers); the arc in the 3D graph is a flattened view (three directions out of 64, axes scaled), so it is approximate.</div>';
}

// ---------- the famous analogy ----------
let tAnalogyResult = null;
function tGetVec(word) {
  const id = tWordToId.get(word);
  return Array.from(T.params.We.slice(id * R.E, id * R.E + R.E));
}
function tComputeAnalogy() {
  if (!T_READY) return null;
  const va = tGetVec(ANALOGY_WORDS.a),
    vb = tGetVec(ANALOGY_WORDS.b),
    vc = tGetVec(ANALOGY_WORDS.c),
    vd = tGetVec(ANALOGY_WORDS.d);
  const res = va.map((v, i) => v - vb[i] + vc[i]);
  const cosToD = cosine(res, vd);
  const nearest = PLOT_WORDS.map((w) => ({
    w,
    c: cosine(res, tGetVec(w))
  }))
    .sort((x, y) => y.c - x.c)
    .slice(0, 3);
  tAnalogyResult = { res, cosToD, nearest };
  return tAnalogyResult;
}
function renderTAnalogy() {
  const el = $('tAnalogyMath');
  if (!el) return;
  if (!TVIEW3D.showAnalogy) {
    el.textContent =
      'Turn the analogy on to see where it really lands.';
    return;
  }
  const r = tComputeAnalogy();
  if (!r) {
    el.textContent = 'Waiting for the ternary weights to load…';
    return;
  }
  const verdict =
    r.cosToD > 0.5
      ? 'It lands close to queen — even with only −1, 0, and +1, the model has kept the analogy.'
      : r.cosToD > 0.2
        ? 'It lands part-way toward queen — the analogy survived rounding, but it is weaker than the float model’s.'
        : 'It lands far from queen — rounding to three values cost this model the analogy. That is a real result: compare it with the float model’s number on the Next Word Prediction tab.';
  el.innerHTML =
    '<div class="row"><span>king − man + woman, compared with queen (cosine)</span><b>' +
    fmt(r.cosToD, 3) +
    '</b></div>' +
    '<div style="color:#9aa0b0;font-size:0.85rem;margin:2px 0 6px">Closest words to where the result lands: ' +
    r.nearest
      .map((n) => '“' + esc(n.w) + '” ' + fmt(n.c, 3))
      .join(' · ') +
    '</div>' +
    '<div style="color:#9aa0b0;font-size:0.85rem;margin-top:6px">' +
    verdict +
    '</div>';
}
function tToggleAnalogy() {
  if (!T_READY) {
    $('tAnalogyMath').textContent =
      'Waiting for the ternary weights to load…';
    return;
  }
  TVIEW3D.showAnalogy = !TVIEW3D.showAnalogy;
  const btn = $('tAnalogyBtn');
  if (btn)
    btn.textContent = TVIEW3D.showAnalogy
      ? 'Hide the king − man + woman analogy'
      : 'Show the king − man + woman analogy';
  if (!TVIEW3D.showAnalogy) {
    TVIEW3D.analogyStep = 0;
    renderTAnalogy();
    tDraw3d();
    return;
  }
  TVIEW3D.analogyStep = 1;
  renderTAnalogy();
  tDraw3d();
  setTimeout(() => {
    if (TVIEW3D.showAnalogy) {
      TVIEW3D.analogyStep = 2;
      tDraw3d();
    }
  }, 700);
}

// ---------- similarity heatmap ----------
function renderTSimHeatmap() {
  const el = $('tSimHeatmap');
  if (!el || !T_READY) return;
  const We = T.params.We;
  const vecs = HEAT_WORDS.map((w) =>
    Array.from(
      We.slice(tWordToId.get(w) * R.E, tWordToId.get(w) * R.E + R.E)
    )
  );
  let html =
    '<table class="sim-table"><tr><th></th>' +
    HEAT_WORDS.map((w) => '<th>' + esc(w) + '</th>').join('') +
    '</tr>';
  for (let i = 0; i < HEAT_WORDS.length; i++) {
    html += '<tr><th>' + esc(HEAT_WORDS[i]) + '</th>';
    for (let j = 0; j < HEAT_WORDS.length; j++) {
      const c = cosine(vecs[i], vecs[j]);
      const bg =
        c >= 0
          ? 'rgba(123,227,168,' + (0.08 + 0.75 * c) + ')'
          : 'rgba(239,83,80,' + (0.08 + 0.75 * -c) + ')';
      html +=
        '<td style="background:' + bg + '">' + fmt(c, 2) + '</td>';
    }
    html += '</tr>';
  }
  html +=
    '</table><div class="vec-status">Green = arrows point together (similar) · red = arrows point apart. From the ternary vectors.</div>';
  el.innerHTML = html;
}

// ---------- the network: same three layers, ternary weights
// ----------
function renderTModelStats() {
  const el = $('tModelStats');
  if (!el || !T_READY) return;
  const tKB = Math.round(T_JSON_BYTES / 1024);
  const rows = [
    ['Vocabulary', TV.toLocaleString() + ' words'],
    ['Embedding size', R.E + ' numbers'],
    ['Hidden state', R.H + ' numbers'],
    ['Layers', '3'],
    ['Total weights', R.paramCount(TV).toLocaleString()],
    ['Bits per weight', '1.58'],
    ['Weights file', 'about ' + tKB + ' KB']
  ];
  el.innerHTML = rows
    .map(
      ([k, v]) =>
        '<div class="stat"><div class="k">' +
        k +
        '</div><div class="v">' +
        v +
        '</div></div>'
    )
    .join('');
}
function tLayerNumbers() {
  return [
    {
      name: '1 · Embedding',
      what: 'Looks up each word → 64 numbers',
      weights: TV * R.E,
      detail:
        'One row per word: ' +
        TV.toLocaleString() +
        ' rows × ' +
        R.E +
        ' numbers = ' +
        (TV * R.E).toLocaleString() +
        ' ternary weights. Scale α = ' +
        fmt(T.scales[0], 3) +
        '. ' +
        (T.zeroFrac.We * 100).toFixed(1) +
        '% of this table is 0 — those connections are switched off. This table IS the model’s knowledge of what words mean — it starts random and is learned.'
    },
    {
      name: '2 · Recurrent (hidden)',
      what: 'Carries the memory: 64 numbers, updated each word',
      weights: R.E * R.H + R.H * R.H + R.H,
      detail:
        'Word → hidden: ' +
        R.E +
        '×' +
        R.H +
        ' = ' +
        (R.E * R.H).toLocaleString() +
        ' ternary weights (α = ' +
        fmt(T.scales[1], 3) +
        ', ' +
        (T.zeroFrac.Wxh * 100).toFixed(1) +
        '% zero). Hidden → hidden (the memory loop): ' +
        R.H +
        '×' +
        R.H +
        ' = ' +
        (R.H * R.H).toLocaleString() +
        ' ternary weights (α = ' +
        fmt(T.scales[2], 3) +
        ', ' +
        (T.zeroFrac.Whh * 100).toFixed(1) +
        '% zero). Bias: ' +
        R.H +
        ' (plain numbers). Total ' +
        (R.E * R.H + R.H * R.H + R.H).toLocaleString() +
        '.'
    },
    {
      name: '3 · Output',
      what: 'Scores every word as the next word',
      weights: TV,
      detail:
        'The output reuses the embedding table (tied weights — the same table that turns a word into numbers also scores it as a next word), plus one bias per word: ' +
        TV.toLocaleString() +
        ' biases (plain numbers). Total weights in the whole model: ' +
        R.paramCount(TV).toLocaleString() +
        '.'
    }
  ];
}
function buildTLayerList() {
  const layers = tLayerNumbers();
  const el = $('tLayerList');
  if (!el) return;
  el.innerHTML = '';
  layers.forEach((L, i) => {
    const b = document.createElement('button');
    b.textContent = L.name;
    b.addEventListener('click', () => showTLayer(i, b));
    el.appendChild(b);
  });
}
function showTLayer(i, btn) {
  document
    .querySelectorAll('#tLayerList button')
    .forEach((b) => b.classList.remove('active'));
  if (btn) btn.classList.add('active');
  const L = tLayerNumbers()[i];
  $('tLayerDetail').innerHTML =
    '<b>' +
    L.name +
    '</b> — ' +
    esc(L.what) +
    '<div class="row"><span>Weights in this layer</span><b>' +
    L.weights.toLocaleString() +
    '</b></div>' +
    '<div style="margin-top:6px;color:#9aa0b0">' +
    esc(L.detail) +
    '</div>';
}
function renderTFwdDisplay() {
  if (!T_READY) return;
  const prompt = 'the capital of france is';
  const ids = R.tokenizeWords(prompt, tWordToId, 3);
  const { probs, h } = R.nextProbsFull(T, ids);
  const idx = Array.from({ length: probs.length }, (_, i) => i)
    .sort((a, b) => probs[b] - probs[a])
    .slice(0, 5);
  const rows = idx
    .map(
      (i) =>
        '<div class="row"><span>“' +
        esc(TVOCAB[i]) +
        '”</span><b>' +
        (probs[i] * 100).toFixed(1) +
        '%</b></div>'
    )
    .join('');
  $('tFwdDisplay').innerHTML =
    'After reading “' +
    prompt +
    '”, the hidden state’s first 6 numbers are <b>' +
    Array.from(h.slice(0, 6))
      .map((v) => fmt(v, 2))
      .join(', ') +
    '</b> and the top guesses for the next word are:' +
    rows;
}

// ---------- how it was trained ----------
function renderTPreStats() {
  const el = $('tPreStats');
  if (!el || !T_READY) return;
  let html =
    '<div class="row"><span>Method</span><b>STE fine-tuning from the float model</b></div>' +
    '<div class="row"><span>Epochs</span><b>2</b></div>' +
    '<div class="row"><span>Training text</span><b>2,049,748 words of Simple Wikipedia (same as the float model)</b></div>' +
    '<div class="row"><span>Validation loss (true loss, unseen text)</span><b>' +
    fmt(T.valLoss, 2) +
    ' (float model: 4.45)</b></div>' +
    '<div class="row"><span>Perplexity (lower is better)</span><b>~' +
    Math.round(T.ppl) +
    ' (float model: ~86)</b></div>';
  if (
    T_TRAIN_REC &&
    T_TRAIN_REC.valHist &&
    T_TRAIN_REC.valHist.length
  ) {
    // Step 10140 appears twice in the record (6.45, then 6.42 at the
    // resume point) — show each step once, keeping the last value.
    const byStep = new Map();
    T_TRAIN_REC.valHist
      .filter((v) => v.step <= 10140)
      .forEach((v) => byStep.set(v.step, v));
    const vh = [...byStep.values()];
    html +=
      '<div style="color:#9aa0b0;font-size:0.85rem;margin-top:6px">Validation loss during fine-tuning: ' +
      vh
        .map((v) => 'step ' + v.step + ': ' + fmt(v.valLoss, 2))
        .join(' · ') +
      '.</div>' +
      '<div style="color:#9aa0b0;font-size:0.85rem;margin-top:6px">A third epoch was tried at a lower learning rate and made it worse (validation loss above 8) — so the weights on this page are from epoch 2.</div>';
  }
  html +=
    '<div style="color:#9aa0b0;font-size:0.85rem;margin-top:6px">The float model was taken, every weight rounded to −1, 0, or +1, and then retrained for 2 epochs so it could adapt. The validation loss is the honest price of the rounding — compare it with the float model’s 4.45 above.</div>';
  el.innerHTML = html;
}
function renderTPreSamples() {
  const el = $('tPreSamples');
  if (!el || !T_READY) return;
  const grng = R.mulberry32(99);
  let html = '';
  for (const pr of SAMPLE_PROMPTS) {
    const ids = R.tokenizeWords(pr, tWordToId, 3);
    const gen = R.generate(T, ids, TVOCAB, {
      maxNew: 24,
      temp: 0.8,
      topK: 40,
      rng: grng
    });
    html +=
      '<div class="row"><span>“' +
      esc(pr) +
      '”</span></div><div style="color:#c6cad4;margin:2px 0 8px">' +
      esc(pr + ' ' + gen.map((g) => g.word).join(' ')) +
      '</div>';
  }
  el.innerHTML =
    html +
    '<div style="color:#9aa0b0;font-size:0.85rem">Written live in your browser by the ternary model, from its −1/0/1 weights — same prompts as the float model’s samples, so you can compare them directly.</div>';
}

// ---------- how it writes: next-word prediction ----------
let tNextState = { ids: [], words: [], top: undefined };
function tRunNextWord() {
  if (!T_READY) return;
  const text = $('tNextInput').value;
  const ids = R.tokenizeWords(text, tWordToId, 3);
  if (!ids.length) {
    $('tNextStatus').textContent = 'Type a few words first.';
    return;
  }
  tNextState = {
    ids,
    words:
      String(text)
        .toLowerCase()
        .match(/[a-z]+(?:'[a-z]+)?/g) || []
  };
  const { probs } = R.nextProbsFull(T, ids);
  const idx = Array.from({ length: probs.length }, (_, i) => i)
    .sort((a, b) => probs[b] - probs[a])
    .slice(0, 5);
  const top = idx[0];
  $('tTop5').innerHTML = idx
    .map((i) => {
      const pct = probs[i] * 100;
      return (
        '<div class="top5-row"><span class="w">' +
        esc(TVOCAB[i]) +
        '</span><span class="bar"><i style="width:' +
        Math.min(100, pct * 4) +
        '%"></i></span><span class="p">' +
        pct.toFixed(1) +
        '%</span></div>'
      );
    })
    .join('');
  $('tNextStatus').textContent =
    'Top guess: “' +
    TVOCAB[top] +
    '” at ' +
    (probs[top] * 100).toFixed(1) +
    '%.';
  $('tBuiltSentence').innerHTML =
    esc(tNextState.words.join(' ')) + ' <b>…</b>';
  $('tKeepBtn').disabled = false;
  tNextState.top = top;
}
function tKeepWriting() {
  if (!T_READY || tNextState.top === undefined) return;
  tNextState.words.push(TVOCAB[tNextState.top]);
  tNextState.ids.push(tNextState.top);
  $('tNextInput').value = tNextState.words.join(' ');
  $('tBuiltSentence').innerHTML =
    esc(tNextState.words.join(' ')) + ' <b>…</b>';
  tRunNextWord();
}

// ---------- talk to it ----------
let tChatBusy = false;
function tSendChat() {
  if (!T_READY || tChatBusy) return;
  const raw = $('tChatInput').value.trim();
  if (!raw) return;
  const ids = R.tokenizeWords(raw, tWordToId, 3);
  if (!ids.length) {
    $('tChatStatus').textContent = 'Type a few ordinary words first.';
    return;
  }
  tChatBusy = true;
  $('tChatSend').disabled = true;
  const log = $('tChatLog');
  const userDiv = document.createElement('div');
  userDiv.className = 'chat-msg user';
  userDiv.innerHTML = '<b>You:</b> ' + esc(raw);
  log.appendChild(userDiv);
  const modelDiv = document.createElement('div');
  modelDiv.className = 'chat-msg model';
  modelDiv.innerHTML =
    '<b>Model:</b> <span class="chat-out"></span><span class="stream-cursor"></span>';
  log.appendChild(modelDiv);
  const out = modelDiv.querySelector('.chat-out');
  $('tChatInput').value = '';
  $('tChatStatus').textContent = 'Writing…';
  const gen = R.generate(T, ids, TVOCAB, {
    maxNew: 24,
    temp: 0.8,
    topK: 40,
    rng: Math.random
  });
  const words = gen.map((g) => g.word);
  let i = 0;
  const tick = () => {
    if (i < words.length) {
      out.textContent += (i === 0 ? '' : ' ') + words[i];
      i++;
      setTimeout(tick, 90);
    } else {
      const cur = modelDiv.querySelector('.stream-cursor');
      if (cur) cur.remove();
      $('tChatStatus').textContent =
        'Done — it wrote ' +
        words.length +
        ' words from its ternary weights.';
      tChatBusy = false;
      $('tChatSend').disabled = false;
    }
  };
  tick();
  log.scrollTop = log.scrollHeight;
}

// ---------- wiring ----------
function wireTControls() {
  setupTMatrixTap();
  $('tNextBtn').addEventListener('click', tRunNextWord);
  $('tNextInput').addEventListener('keydown', (e) => {
    if (e.key === 'Enter') tRunNextWord();
  });
  $('tKeepBtn').addEventListener('click', tKeepWriting);
  $('tChatSend').addEventListener('click', tSendChat);
  $('tChatInput').addEventListener('keydown', (e) => {
    if (e.key === 'Enter') tSendChat();
  });
  $('tAnalogyBtn').addEventListener('click', tToggleAnalogy);
  tDraw3d(); // draws the "waiting" message until the weights arrive
}
