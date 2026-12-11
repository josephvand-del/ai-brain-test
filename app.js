// VARIABLE MAP — the shared state this page runs on.
//   VOCAB / wordToId / V — the word list (10,004 words), the
//     word-to-number lookup, and its length. Everything else reads
//     them: the tokenizer demo, the live learner, the chat. If
//     VOCAB fails to load, nothing below can work.
//   PRE / PRE_READY — the finished model, trained in advance
//     (weights.b64). Only the finished model talks back: Step 5
//     and "Talk to it" read PRE. The live learner never touches it.
//   TRAIN_REC — the finished model's training record
//     (train-loss.json): its loss curve and samples. Display only.
//   DEMO / DEMO_READY — the live learner: a fresh model
//     (DEMO.rnn), the Wikipedia slice it reads (DEMO.stream), its
//     negative-sampling table (DEMO.negTable), its random generator
//     (DEMO.rng), step count (DEMO.steps), loss history
//     (DEMO.lossHist), and the fixed sample window (DEMO.sample)
//     every display measures. DEMO.running says whether it is
//     training right now; DEMO.userPaused remembers that YOU
//     paused it, so the badge can tell "waiting" from "paused
//     before it started". Nothing trains until you press Start
//     training. Change DEMO and every live display moves with it.
//   SAMPLE_PROMPT — "the cat sat on the": the one sentence every
//     demo uses, so the newborn, the learner, and the finished
//     model can be compared word for word. PLOT_WORDS — the 28
//     words drawn in the Step 2 geometry views. Both are display
//     choices only; neither changes what the model knows.
//   APP_VERSION — the version stamped into the footer. Bump it
//     (and the service worker's cache name) on every release, or
//     the page can silently run stale code.

// AI Brain Tests v4 — SMALL MODEL ONLY. No big model, no
// transformers.js, no download. One small word-level RNN (10,004
// words, 658,516 weights), trained on Simple Wikipedia. Two copies of
// it live on this page:
//   PRE  — the finished model, trained in advance on this computer
//          from the full Wikipedia scrape (weights.b64). This is the
//          one you talk to.
//   DEMO — a fresh copy that trains live in your browser on a small
//          slice of the same Wikipedia text, so you can watch it
//          learn as you scroll.
// Every number on this page is real. Anything that is only a sketch
// is labelled SCHEMATIC.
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

// Version of the RUNNING code. Stamped into the footer on load (see
// init), so a check can tell which code is actually executing: the
// service-worker cache name alone cannot — v4.6.1's cache said v4.6.1
// while the page ran stale v4.6 code cached during the Pages deploy
// window.
const APP_VERSION = 'v4.9.5';

// The worker controlling this page when its script first ran.
// Sampled at module evaluation — the earliest moment this file
// can see — so registerSW() can tell a missed update from a
// first install. A page that already had a worker can be
// updated; a page that had none cannot, so this stays null on
// a first visit and the update banner never fires there.
const SW_CONTROLLER_AT_BOOT =
  'serviceWorker' in navigator
    ? navigator.serviceWorker.controller
    : null;

// ---------- state ----------
let VOCAB = null,
  wordToId = null,
  V = 0;
let PRE = null; // finished model { params, V, E, H }
let PRE_READY = false;
let TRAIN_REC = null; // train-loss.json
// live learner { rnn, slice, negTable, rng, steps, lossHist, ... }
let DEMO = null;
let DEMO_READY = false;

const SAMPLE_PROMPT = 'the cat sat on the';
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

// ---------- loading ----------
async function loadAll() {
  // Vocabulary first — everything else needs it.
  try {
    const res = await fetch('vocab.json');
    if (!res.ok) throw new Error('vocab.json: HTTP ' + res.status);
    VOCAB = await res.json();
    V = VOCAB.length;
    wordToId = new Map(VOCAB.map((w, i) => [w, i]));
    setDot('vocabDot', 'ready');
    setBadge(
      'vocabBadge',
      'Vocabulary — ' +
        V.toLocaleString() +
        ' words ready (the 10,000 most common English words)'
    );
    $('tokBtn').disabled = false;
    runTokenizerDemo();
    buildTokExamples();
    buildWordChips();
    renderMatrixShape();
    buildLayerList();
    renderModelStats();
  } catch (e) {
    setDot('vocabDot', 'failed');
    setBadge(
      'vocabBadge',
      'Vocabulary — failed to load: ' + e.message
    );
    $('tokStatus').textContent =
      'The vocabulary could not load, so nothing below can work. ' +
      e.message;
    return;
  }
  // The rest in parallel.
  loadWeights();
  loadTrainRecord();
  loadDemoSlice();
}

async function loadWeights() {
  try {
    const res = await fetch('weights.b64');
    if (!res.ok) throw new Error('weights.b64: HTTP ' + res.status);
    const b64 = (await res.text()).trim();
    const params = R.deserializeParams(b64, V);
    PRE = { params, V, E: R.E, H: R.H };
    PRE_READY = true;
    setDot('weightsDot', 'ready');
    setBadge(
      'weightsBadge',
      'Trained weights — ready (' +
        R.paramCount(V).toLocaleString() +
        ' numbers, learned from Simple Wikipedia)'
    );
    $('nextBtn').disabled = false;
    $('keepBtn').disabled = false;
    $('chatInput').disabled = false;
    $('chatSend').disabled = false;
    $('nextStatus').textContent =
      'Ready — predicting with the finished model.';
    $('chatStatus').textContent =
      'Ready — the finished model is listening.';
    renderFwdDisplay();
    renderPreSamples();
  } catch (e) {
    setDot('weightsDot', 'failed');
    setBadge(
      'weightsBadge',
      'Trained weights — failed to load: ' + e.message
    );
    $('nextStatus').textContent =
      'The trained weights could not load, so prediction is off. The live learner below still works. ' +
      e.message;
    $('chatStatus').textContent =
      'The trained weights could not load. ' + e.message;
    $('fwdDisplay').textContent =
      'The trained weights could not load. ' + e.message;
  }
}

async function loadTrainRecord() {
  try {
    const res = await fetch('train-loss.json');
    if (!res.ok)
      throw new Error('train-loss.json: HTTP ' + res.status);
    TRAIN_REC = await res.json();
    renderPreStats();
    drawPreLoss();
    const el = $('dataStats');
    if (el && TRAIN_REC.corpusTokens) {
      el.textContent =
        TRAIN_REC.corpusTokens.toLocaleString() +
        ' words of Simple Wikipedia' +
        (TRAIN_REC.articles
          ? ' (' + TRAIN_REC.articles.toLocaleString() + ' articles)'
          : '');
    }
  } catch (e) {
    const el = $('preStats');
    if (el)
      el.textContent =
        'The training record could not load. ' + e.message;
  }
}

async function loadDemoSlice() {
  try {
    const res = await fetch('demo-slice.txt');
    if (!res.ok)
      throw new Error('demo-slice.txt: HTTP ' + res.status);
    const text = await res.text();
    initDemo(text);
  } catch (e) {
    const el = $('trainExamples');
    if (el)
      el.textContent =
        'The training slice could not load, so the live learner cannot start. ' +
        e.message;
  }
}

// ---------- STEP 1: tokens (the small model's own word tokenizer)
// ----------
function runTokenizerDemo() {
  const text = $('tokInput').value;
  const ids = R.tokenizeWords(text, wordToId, 3);
  const words =
    String(text)
      .toLowerCase()
      .match(/[a-z]+(?:'[a-z]+)?/g) || [];
  const chips = words
    .map((w, i) => {
      const id = ids[i];
      const known = wordToId.has(w);
      return (
        '<span class="token-chip"><b>' +
        esc(w) +
        '</b><span class="tid">#' +
        id +
        (known ? '' : ' &lt;unk&gt;') +
        '</span></span>'
      );
    })
    .join('');
  $('tokenChips').innerHTML =
    chips ||
    '<span style="color:#9aa0b0">Type some words above.</span>';
  const unk = words.filter((w) => !wordToId.has(w));
  $('tokStatus').textContent =
    words.length +
    ' word' +
    (words.length === 1 ? '' : 's') +
    ' → ' +
    ids.length +
    ' tokens. Vocabulary: ' +
    V.toLocaleString() +
    ' words.' +
    (unk.length
      ? ' ' +
        unk.length +
        ' word' +
        (unk.length === 1 ? '' : 's') +
        ' not in the top 10,000 → <unk>: ' +
        unk.map((w) => '“' + w + '”').join(', ')
      : ' Every word is in the top 10,000.');
}
function buildTokExamples() {
  const ex = [
    'The quick brown fox',
    'I love my dog',
    'supercalifragilisticexpialidocious',
    'What is the capital of France'
  ];
  $('tokExamples').innerHTML = '';
  ex.forEach((t) => {
    const b = document.createElement('button');
    b.textContent = '“' + t + '”';
    b.addEventListener('click', () => {
      $('tokInput').value = t;
      runTokenizerDemo();
    });
    $('tokExamples').appendChild(b);
  });
}

// ---------- STEP 2: vectors (PCA + cosine, ported from v3)
// ----------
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
// PCA to k components (generalised: the 3D plot uses k=3). Real
// maths: centre the vectors, take the covariance, and find the top-k
// directions of variation by power iteration + deflation. Returns one
// k-number point per word. The components are the directions the
// vectors vary most in.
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
    // Rayleigh quotient (the variance along v), then deflate C.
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
// Scale each PCA axis to unit spread across the words, so the cloud
// is readable (the first component is naturally much bigger than the
// third). This is a display scaling only — the cosine numbers are
// computed from the full 64 numbers and are unaffected.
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
function drawHeatmap(canvas, row) {
  const ctx = canvas.getContext('2d');
  const W = canvas.width,
    H = canvas.height;
  ctx.clearRect(0, 0, W, H);
  const n = row.length,
    cw = W / n;
  let mx = 0;
  for (let i = 0; i < n; i++) mx = Math.max(mx, Math.abs(row[i]));
  mx = mx || 1;
  for (let i = 0; i < n; i++) {
    const v = row[i] / mx;
    ctx.fillStyle =
      v >= 0
        ? 'rgba(47,111,237,' + (0.15 + 0.85 * v) + ')'
        : 'rgba(239,83,80,' + (0.15 + 0.85 * -v) + ')';
    ctx.fillRect(i * cw, 0, cw - 1, H);
  }
}
// --- 3D vector graph (Step 2) ---
// The small model's real embeddings, reduced to 3 numbers by PCA,
// drawn as arrows from the origin in three dimensions. Vanilla canvas
// 3D: rotate the points, project with a little perspective, draw. No
// library,
// no WebGL — the scene is 28 arrows, so a plain canvas stays smooth
// on a phone and the page never waits on a download.
const VIEW3D = {
  yaw: 0.6,
  pitch: 0.35,
  selA: 'king',
  selB: 'queen',
  showAnalogy: false,
  analogyStep: 0,
  zoom: 1
};
const GRAPH3D_F = 8; // focal length, in units of the plot radius
const ZOOM3D_MIN = 0.5,
  // zoom limits: close enough to read labels, never a dot
  ZOOM3D_MAX = 4;

function project3d(p, W, H) {
  const [x, y, z] = p;
  const cy1 = Math.cos(VIEW3D.yaw),
    sy1 = Math.sin(VIEW3D.yaw);
  const x1 = x * cy1 + z * sy1,
    z1 = -x * sy1 + z * cy1,
    y1 = y;
  const cp = Math.cos(VIEW3D.pitch),
    sp = Math.sin(VIEW3D.pitch);
  const y2 = y1 * cp - z1 * sp,
    z2 = y1 * sp + z1 * cp,
    x2 = x1;
  const s = GRAPH3D_F / (GRAPH3D_F + z2);
  // zoom scales the whole plot around the centre
  const scale = Math.min(W, H) * 0.16 * VIEW3D.zoom;
  return [W / 2 + x2 * scale * s, H / 2 - y2 * scale * s, z2, s];
}

function draw3d() {
  const cv = $('graph3dCanvas');
  if (!cv) return;
  const ctx = cv.getContext('2d');
  const W = cv.width,
    H = cv.height;
  ctx.clearRect(0, 0, W, H);
  ctx.fillStyle = '#10131a';
  ctx.fillRect(0, 0, W, H);
  if (!pcaCache.pts3) {
    ctx.fillStyle = '#9aa0b0';
    ctx.font = '14px system-ui, sans-serif';
    ctx.textAlign = 'center';
    ctx.fillText(
      'The live learner has not started yet — press Start training at the top of the Next Word Prediction tab to begin.',
      W / 2,
      H / 2
    );
    return;
  }
  const pts = pcaCache.pts3,
    labels = pcaCache.labels;
  const origin = project3d([0, 0, 0], W, H);
  const ox = origin[0],
    oy = origin[1];
  // Faint PC axes through the origin, so the rotation has something
  // to hold onto.
  const axes = [
    [1, 0, 0, 'PC1'],
    [0, 1, 0, 'PC2'],
    [0, 0, 1, 'PC3']
  ];
  ctx.font = '11px system-ui, sans-serif';
  ctx.textAlign = 'center';
  axes.forEach(([ax, ay, az, name]) => {
    const p1 = project3d([-2.2 * ax, -2.2 * ay, -2.2 * az], W, H);
    const p2 = project3d([2.2 * ax, 2.2 * ay, 2.2 * az], W, H);
    ctx.strokeStyle = '#232a36';
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(p1[0], p1[1]);
    ctx.lineTo(p2[0], p2[1]);
    ctx.stroke();
    ctx.fillStyle = '#5b6474';
    ctx.fillText(name, p2[0], p2[1] - 4);
  });
  // Centre cross.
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
  // Projected tips, for drawing + depth sorting.
  const tips = pts.map((p) => project3d(p, W, H));
  // Connecting lines: pairs whose vectors point nearly the same way.
  (pcaCache.links || []).forEach(({ i, j }) => {
    ctx.strokeStyle = 'rgba(255, 179, 123, 0.8)';
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.moveTo(tips[i][0], tips[i][1]);
    ctx.lineTo(tips[j][0], tips[j][1]);
    ctx.stroke();
  });
  // Arrows, far to near so the near ones draw on top (larger z2 =
  // farther).
  const order = pts
    .map((_, i) => i)
    .sort((a, b) => tips[b][2] - tips[a][2]);
  order.forEach((i) => {
    const [x, y] = tips[i];
    const isA = labels[i] === VIEW3D.selA,
      isB = labels[i] === VIEW3D.selB;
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
  // The arc between the two picked words, in 3D: interpolate along
  // the great circle between their directions, at a radius inside the
  // arrows.
  const ia = labels.indexOf(VIEW3D.selA),
    ib = labels.indexOf(VIEW3D.selB);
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
        const q = project3d(p, W, H);
        if (t === 0) ctx.moveTo(q[0], q[1]);
        else ctx.lineTo(q[0], q[1]);
      }
      ctx.stroke();
    }
  }
  // The analogy path: king, minus man, plus woman — where it really
  // lands. The flattening (PCA) is linear, so this path is exactly
  // the flattened version of the real 64-number arithmetic.
  if (VIEW3D.showAnalogy && VIEW3D.analogyStep >= 1) {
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
      const q0 = project3d(P0, W, H),
        q1 = project3d(P1, W, H),
        q2 = project3d(P2, W, H);
      const qt = tips[iq];
      // Step 1: minus man.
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
      if (VIEW3D.analogyStep >= 2) {
        // Step 2: plus woman.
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
        // The result marker.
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
        // Dashed line from the result to the queen tip, with the real
        // cosine.
        const r = ANALOGY_RESULT || computeAnalogy();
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
  // Labels on top — but only where they fit. All 28 tips cluster near
  // the centre, so labelling every word overlaps into unreadable
  // mush, especially after rotating. The two picked words always get
  // a label; the rest are placed far-to-near and skipped when their
  // box would collide with a label already placed. Every arrow is
  // still drawn.
  ctx.font = '12px system-ui, sans-serif';
  ctx.textAlign = 'center';
  const placedBoxes = [];
  const labelOrder = [];
  const iaL = labels.indexOf(VIEW3D.selA),
    ibL = labels.indexOf(VIEW3D.selB);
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
    const isA = labels[i] === VIEW3D.selA,
      isB = labels[i] === VIEW3D.selB;
    ctx.fillStyle = isA || isB ? '#ffffff' : '#e8eaf0';
    ctx.fillText(labels[i], x, y - 8);
  });
}

function setup3d() {
  const cv = $('graph3dCanvas');
  if (!cv) return;
  cv.style.touchAction = 'none';
  // One finger (or mouse) drags to rotate; two fingers pinch to zoom;
  // wheel zooms on desktop; double-tap / double-click resets the
  // zoom. Pointer Events give touch and mouse through one path, and
  // the per-pointer map keeps a pinch from also rotating, and a
  // one-finger drag from ever zooming.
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
        VIEW3D.zoom = Math.max(
          ZOOM3D_MIN,
          Math.min(ZOOM3D_MAX, VIEW3D.zoom * (d / pinchDist))
        );
        pinchDist = d;
        draw3d();
      }
    } else if (pointers.size === 1) {
      VIEW3D.yaw += dx * 0.01;
      VIEW3D.pitch = Math.max(
        -1.2,
        Math.min(1.2, VIEW3D.pitch + dy * 0.01)
      );
      draw3d();
    }
  });
  const endPointer = (e) => {
    const p = pointers.get(e.pointerId);
    // A tap is a press that barely moved — a drag ending is not a
    // tap, so a double-drag can never reset the zoom by accident.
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
          VIEW3D.zoom = 1;
          draw3d();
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
  // Mouse wheel zooms; the canvas takes the scroll so the page
  // doesn't jump.
  cv.addEventListener(
    'wheel',
    (e) => {
      e.preventDefault();
      VIEW3D.zoom = Math.max(
        ZOOM3D_MIN,
        Math.min(
          ZOOM3D_MAX,
          VIEW3D.zoom * Math.exp(-e.deltaY * 0.0015)
        )
      );
      draw3d();
    },
    { passive: false }
  );
  // Double-click (mouse) resets the zoom, same as double-tap.
  cv.addEventListener('dblclick', () => {
    VIEW3D.zoom = 1;
    draw3d();
  });
  const reset = $('graph3dReset');
  if (reset)
    reset.addEventListener('click', () => {
      VIEW3D.yaw = 0.6;
      VIEW3D.pitch = 0.35;
      VIEW3D.zoom = 1;
      draw3d();
    });
}
let pcaCache = { step: -1, pts3: null, labels: null, links: null };
function computeStep2() {
  // The plot shows the LIVE learner's embeddings — they start random
  // and cluster as it trains. Recompute only when it has trained
  // more.
  if (!DEMO_READY || !DEMO) return;
  if (pcaCache.step === DEMO.steps) return;
  pcaCache.step = DEMO.steps;
  const We = DEMO.rnn.params.We;
  const vecs = PLOT_WORDS.map((w) => {
    const id = wordToId.get(w);
    return Array.from(We.slice(id * R.E, id * R.E + R.E));
  });
  const pts3 = normalizeAxes(pcaK(vecs, 3));
  pcaCache.pts3 = pts3;
  pcaCache.labels = PLOT_WORDS.slice();
  // Connecting words: pairs whose vectors point nearly the same way
  // (cosine similarity above 0.35, from the full 64 numbers). They
  // form as the geometry forms — at the start there are none.
  const links = [];
  for (let i = 0; i < PLOT_WORDS.length; i++)
    for (let j = i + 1; j < PLOT_WORDS.length; j++) {
      if (cosine(vecs[i], vecs[j]) > 0.35) links.push({ i, j });
    }
  pcaCache.links = links;
  draw3d();
  drawMatrix();
  const pairs = [
    ['king', 'queen'],
    ['paris', 'france'],
    ['king', 'dog'],
    ['cat', 'dog'],
    ['sun', 'moon'],
    ['bread', 'cheese']
  ];
  $('cosineList').innerHTML = pairs
    .map(([a, b]) => {
      const va = Array.from(
        We.slice(wordToId.get(a) * R.E, wordToId.get(a) * R.E + R.E)
      );
      const vb = Array.from(
        We.slice(wordToId.get(b) * R.E, wordToId.get(b) * R.E + R.E)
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
  const gs = $('graph3dStatus');
  if (gs)
    gs.textContent =
      'Live learner embeddings after ' +
      DEMO.steps +
      ' training steps (' +
      (DEMO.steps * 16 * R.SEQ_LEN).toLocaleString() +
      ' words fed). ' +
      (links.length
        ? links.length +
          ' connecting line' +
          (links.length === 1 ? '' : 's') +
          ' — pairs whose arrows point together.'
        : 'No connecting lines yet — the geometry has not formed. It forms as the learner trains.') +
      ' Drag to turn · pinch or scroll to zoom · double-tap to reset.';
  drawRawTable();
  renderAngle();
  renderSimHeatmap();
  // The analogy number moves as the model trains, too.
  if (VIEW3D.showAnalogy) renderAnalogy();
  // "One word, up close" used to say the learner had not started yet
  // until a word was tapped — even after 1,000+ training steps. Once
  // it has trained at all, show a word's vector by default (king), so
  // the box reflects the actual state; tapping another word still
  // overrides it.
  if (!pcaCache.word && DEMO.steps > 0) showVector('king');
  // Keep the tapped word's heatmap in sync if one is selected.
  if (pcaCache.word) showVector(pcaCache.word);
}
function buildWordChips() {
  const el = $('wordChips');
  el.innerHTML = '';
  PLOT_WORDS.slice(0, 12).forEach((w) => {
    const b = document.createElement('button');
    b.textContent = w;
    b.addEventListener('click', () => showVector(w));
    el.appendChild(b);
  });
}
function showVector(word) {
  pcaCache.word = word;
  document
    .querySelectorAll('#wordChips button')
    .forEach((b) =>
      b.classList.toggle('active', b.textContent === word)
    );
  if (!DEMO_READY || !DEMO) {
    $('vecStatus').textContent =
      'The live learner has not started yet — press Start training at the top of the Next Word Prediction tab to begin.';
    return;
  }
  const id = wordToId.get(word);
  const row = Array.from(
    DEMO.rnn.params.We.slice(id * R.E, id * R.E + R.E)
  );
  drawHeatmap($('vecCanvas'), row);
  const mx = Math.max(...row.map(Math.abs));
  $('vecReadout').textContent =
    '“' +
    word +
    '” as ' +
    R.E +
    ' numbers (live learner, step ' +
    DEMO.steps +
    ') — first 6: ' +
    row
      .slice(0, 6)
      .map((v) => fmt(v, 2))
      .join(', ') +
    ' · largest magnitude: ' +
    fmt(mx, 2);
  $('vecStatus').textContent =
    'Blue = positive, red = negative. These numbers move a little on every training step.';
}

// ---------- the raw table: real embedding rows, in table (vocab)
// order ----------
// Same words as the plot, but sorted by their ID in the table — so
// similar words are scattered through it. The point is the contrast:
// the table's order means nothing; the geometry (the arrows below) is
// where meaning lives.
function drawRawTable() {
  const cv = $('rawCanvas');
  if (!cv || !DEMO_READY) return;
  const ctx = cv.getContext('2d');
  const W = cv.width,
    H = cv.height;
  ctx.clearRect(0, 0, W, H);
  const We = DEMO.rnn.params.We;
  const rows = PLOT_WORDS.slice(0, 12)
    .map((w) => ({ w, id: wordToId.get(w) }))
    .sort((a, b) => a.id - b.id);
  const labelW = 130,
    top = 8,
    rowH = (H - top - 8) / rows.length,
    cellW = (W - labelW - 8) / R.E;
  let mx = 0;
  rows.forEach(({ id }) => {
    for (let i = 0; i < R.E; i++)
      mx = Math.max(mx, Math.abs(We[id * R.E + i]));
  });
  mx = mx || 1;
  rows.forEach(({ w, id }, r) => {
    const y = top + r * rowH;
    ctx.fillStyle = '#e8eaf0';
    ctx.font = '12px system-ui, sans-serif';
    ctx.textAlign = 'left';
    ctx.fillText(w + '  #' + id, 4, y + rowH / 2 + 4);
    for (let i = 0; i < R.E; i++) {
      const v = We[id * R.E + i] / mx;
      ctx.fillStyle =
        v >= 0
          ? 'rgba(47,111,237,' + (0.15 + 0.85 * v) + ')'
          : 'rgba(239,83,80,' + (0.15 + 0.85 * -v) + ')';
      ctx.fillRect(labelW + i * cellW, y + 2, cellW - 1, rowH - 4);
    }
  });
  const el = $('rawStatus');
  if (el) {
    // The caption used to claim king and queen "point together in the
    // plot
    // below" — false for the live learner (its own numbers: cosine
    // 0.237, 76.3°, "pointing in different directions"). Say what the
    // live vectors actually show, computed from them right here, so
    // the caption can never contradict the page's own numbers.
    const vk = Array.from(
      We.slice(
        wordToId.get('king') * R.E,
        wordToId.get('king') * R.E + R.E
      )
    );
    const vq = Array.from(
      We.slice(
        wordToId.get('queen') * R.E,
        wordToId.get('queen') * R.E + R.E
      )
    );
    const ckq = cosine(vk, vq);
    const akq =
      (Math.acos(Math.max(-1, Math.min(1, ckq))) * 180) / Math.PI;
    const how =
      ckq > 0.5
        ? 'point together'
        : ckq > 0.1
          ? 'point somewhat the same way'
          : 'point in different directions';
    el.textContent =
      'Real rows of the embedding table, in table order (by word ID), after ' +
      DEMO.steps +
      ' training steps. “king” and “queen” are far apart in the table — and right now they ' +
      how +
      ' in the plot below (cosine ' +
      fmt(ckq, 3) +
      ', ' +
      fmt(akq, 1) +
      '° apart). The table’s order means nothing; the geometry is where meaning lives. Blue = positive, red = negative.';
  }
}

// ---------- the full matrix: every row is a stripe, every column an
// axis ----------
// The embedding table as it really is: 10,004 rows (one stripe per
// word) × 64 columns (one axis per column). Each row is one
// horizontal stripe of coloured cells, one cell per axis; reading
// across a stripe gives the word's whole vector — one number per
// axis. Rendered on canvas (one ImageData pixel per sampled row ×
// axis), so 10,004 rows stay fast on a phone. Every pixel is one real
// learned number.
const MATRIX = {
  labelW: 84,
  headerH: 18,
  selRow: null,
  off: null,
  zoom: 1,
  row0: 0,
  col0: 0
};
// The visible window of the table at the current zoom. Zoom 1 shows
// the whole table (10,004 rows sampled into the canvas height, all 64
// axes); zooming in narrows the window so single rows and cells grow
// big enough to inspect. The horizontal zoom caps at 8x — past that
// the cells are already wide, and the rows are what need the room.
function matrixVisible() {
  const rows = Math.max(1, Math.floor(V / MATRIX.zoom));
  const cols = Math.max(
    1,
    Math.floor(R.E / Math.min(MATRIX.zoom, 8))
  );
  return { rows, cols };
}
function matrixClampWindow() {
  const { rows, cols } = matrixVisible();
  // Window offsets are whole rows/columns: a fractional row0 would
  // make every table lookup land between rows (undefined -> NaN ->
  // invisible cells), so floor after clamping. Zoom and pan only ever
  // move the window by fractions, and the clamp is where those
  // fractions are rounded back to real rows.
  MATRIX.row0 = Math.floor(
    Math.max(0, Math.min(V - rows, MATRIX.row0))
  );
  MATRIX.col0 = Math.floor(
    Math.max(0, Math.min(R.E - cols, MATRIX.col0))
  );
}
// Zoom by a factor, anchored at the canvas point (cx, cy): the row
// and column under that point stay under it (to within one
// row/column, since the window is floored to whole rows), so you zoom
// into what you're looking at instead of into the top of the table.
function matrixZoomAt(cx, cy, factor) {
  const cv = $('matrixCanvas');
  if (!cv) return;
  const hw = cv.width - MATRIX.labelW,
    hh = cv.height - MATRIX.headerH;
  const fx = Math.max(0, Math.min(1, (cx - MATRIX.labelW) / hw));
  const fy = Math.max(0, Math.min(1, (cy - MATRIX.headerH) / hh));
  const v0 = matrixVisible();
  const rowUnder = MATRIX.row0 + fy * v0.rows;
  const colUnder = MATRIX.col0 + fx * v0.cols;
  MATRIX.zoom = Math.max(1, Math.min(64, MATRIX.zoom * factor));
  const v1 = matrixVisible();
  MATRIX.row0 = rowUnder - fy * v1.rows;
  MATRIX.col0 = colUnder - fx * v1.cols;
  matrixClampWindow();
  drawMatrix();
}
function matrixResetZoom() {
  MATRIX.zoom = 1;
  MATRIX.row0 = 0;
  MATRIX.col0 = 0;
  // A reset returns to the whole table with nothing selected — never
  // leave a stale selection on screen (a zoomed tap could have set a
  // fractional row/axis, which reads as "undefined" and NaN). The
  // readout goes back to its starting prompt and the detail panel is
  // cleared.
  MATRIX.selRow = null;
  const ro = $('matrixReadout');
  if (ro)
    ro.textContent =
      'Tap the table to read a cell, or tap a row to see that word\'s vector. Pinch or scroll to zoom in; drag to move around when zoomed in.';
  const dt = $('matrixDetail');
  if (dt) dt.innerHTML = '';
  drawMatrix();
}
function renderMatrixShape() {
  const shapeEl = $('matrixShape'),
    arithEl = $('matrixArith');
  if (!shapeEl || !arithEl) return;
  const tableNums = V * R.E;
  const total = R.paramCount(V);
  const pct = ((100 * tableNums) / total).toFixed(1);
  shapeEl.textContent = V.toLocaleString() + ' × ' + R.E;
  arithEl.innerHTML =
    '<div class="row"><span>Rows = vocabulary — one row (one stripe) per word</span><b>' +
    V.toLocaleString() +
    '</b></div>' +
    '<div class="row"><span>Columns = axes — one axis (one feature) per column, Axis 1 … Axis ' +
    R.E +
    '</span><b>' +
    R.E +
    '</b></div>' +
    '<div class="row"><span>Numbers in the table = ' +
    V.toLocaleString() +
    ' × ' +
    R.E +
    '</span><b>' +
    tableNums.toLocaleString() +
    '</b></div>' +
    '<div class="row"><span>Numbers in the whole model</span><b>' +
    total.toLocaleString() +
    '</b></div>' +
    '<div class="row"><span>The table is this much of the model</span><b>' +
    pct +
    '%</b></div>' +
    '<div style="color:#9aa0b0;font-size:0.85rem;margin-top:6px">A word’s vector is one full row across all ' +
    R.E +
    ' axes — reading across a stripe gives the word’s whole vector. The other ' +
    (total - tableNums).toLocaleString() +
    ' numbers are the recurrent layer and the biases. The table is nearly the whole model — that is why its geometry matters so much.</div>';
}
function drawMatrix() {
  const cv = $('matrixCanvas');
  if (!cv || !DEMO_READY) return;
  const ctx = cv.getContext('2d');
  const W = cv.width,
    H = cv.height;
  const labelW = MATRIX.labelW,
    headerH = MATRIX.headerH;
  const hw = W - labelW,
    hh = H - headerH;
  const We = DEMO.rnn.params.We;
  const { rows, cols } = matrixVisible();
  // Whole rows/columns only: the window start is floored by
  // matrixClampWindow, and these locals keep every lookup below on a
  // real
  // table row — a fractional start would index between rows
  // (undefined -> NaN -> transparent pixels -> a black canvas).
  const r0 = Math.floor(MATRIX.row0),
    c0 = Math.floor(MATRIX.col0);
  // One pixel per (sampled row, axis) inside the visible window: each
  // display row samples one real table row, so every pixel is one
  // real learned number. The colour scale is taken from the visible
  // window, so zooming into a quiet corner still shows its variation.
  if (!MATRIX.off) {
    MATRIX.off = document.createElement('canvas');
    MATRIX.off.width = R.E;
    MATRIX.off.height = hh;
  }
  const octx = MATRIX.off.getContext('2d');
  const img = octx.createImageData(R.E, hh);
  let mx = 0;
  for (let y = 0; y < hh; y++) {
    const row = Math.min(V - 1, r0 + Math.floor((y / hh) * rows));
    for (let c = 0; c < cols; c++)
      mx = Math.max(mx, Math.abs(We[row * R.E + c0 + c]));
  }
  mx = mx || 1;
  for (let y = 0; y < hh; y++) {
    const row = Math.min(V - 1, r0 + Math.floor((y / hh) * rows));
    for (let c = 0; c < cols; c++) {
      const v = We[row * R.E + c0 + c] / mx;
      const o = (y * R.E + c) * 4;
      if (v >= 0) {
        img.data[o] = 47;
        img.data[o + 1] = 111;
        img.data[o + 2] = 237;
        img.data[o + 3] = Math.round(255 * (0.15 + 0.85 * v));
      } else {
        img.data[o] = 239;
        img.data[o + 1] = 83;
        img.data[o + 2] = 80;
        img.data[o + 3] = Math.round(255 * (0.15 + 0.85 * -v));
      }
    }
  }
  ctx.clearRect(0, 0, W, H);
  ctx.fillStyle = '#10131a';
  ctx.fillRect(0, 0, W, H);
  octx.putImageData(img, 0, 0);
  ctx.imageSmoothingEnabled = false;
  ctx.drawImage(MATRIX.off, 0, 0, cols, hh, labelW, headerH, hw, hh);
  // Axis labels along the top for the visible columns: each column is
  // one axis in the learned semantic space. Axis numbers are whole
  // numbers (the window start is floored), and a label is skipped if
  // it would collide with the one before it, so zoomed labels never
  // overlap.
  ctx.fillStyle = '#9aa0b0';
  ctx.font = '10px system-ui, sans-serif';
  const labelCols = [
    ...new Set([
      0,
      Math.floor(cols / 4),
      Math.floor(cols / 2),
      Math.floor((3 * cols) / 4),
      cols - 1
    ])
  ];
  let lastLabelRight = -Infinity;
  labelCols.forEach((c, li) => {
    const axis = c0 + c;
    const text = 'Axis ' + (axis + 1);
    const tw = ctx.measureText(text).width;
    const x = labelW + ((c + 0.5) / cols) * hw;
    const left =
      li === 0
        ? labelW + 2
        : li === labelCols.length - 1
          ? W - 2 - tw
          : x - tw / 2;
    if (left < lastLabelRight + 6) return;
    lastLabelRight = left + tw;
    ctx.textAlign =
      li === 0
        ? 'left'
        : li === labelCols.length - 1
          ? 'right'
          : 'center';
    ctx.fillText(
      text,
      li === 0 ? labelW + 2 : li === labelCols.length - 1 ? W - 2 : x,
      12
    );
  });
  // Landmark rows, labelled on the left so you can see where words
  // sit — only the ones inside the visible window.
  ctx.textAlign = 'left';
  ctx.font = '10px system-ui, sans-serif';
  [
    'the',
    'king',
    'queen',
    'dog',
    'cat',
    'paris',
    'water',
    'sun'
  ].forEach((w) => {
    const id = wordToId.get(w);
    if (id === undefined || id < r0 || id >= r0 + rows) return;
    const y = headerH + ((id - r0) / rows) * hh;
    ctx.strokeStyle = '#5b8def';
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(labelW - 6, y);
    ctx.lineTo(labelW, y);
    ctx.stroke();
    ctx.fillStyle = '#e8eaf0';
    ctx.fillText(w, 2, y + 3);
  });
  // The tapped stripe, highlighted across the full width.
  if (
    MATRIX.selRow !== null &&
    MATRIX.selRow >= r0 &&
    MATRIX.selRow < r0 + rows
  ) {
    const y = headerH + ((MATRIX.selRow - r0) / rows) * hh;
    const rh = Math.max(2, hh / rows);
    ctx.strokeStyle = '#7be3a8';
    ctx.lineWidth = 2;
    ctx.strokeRect(labelW + 1, y, hw - 2, rh);
  }
}
function setupMatrixTap() {
  const cv = $('matrixCanvas');
  if (!cv) return;
  cv.style.touchAction = 'none';
  // Tap a cell to read it (the old behaviour); drag to pan the window
  // when zoomed in; two fingers pinch to zoom; wheel zooms;
  // double-tap or double-click resets. A tap is a press that barely
  // moves — anything that travels is a pan, so panning never
  // accidentally selects a cell.
  const pointers = new Map();
  let pinchDist = 0,
    pinched = false;
  let lastTapAt = 0,
    lastTapX = 0,
    lastTapY = 0;
  const toCanvas = (e) => {
    const rect = cv.getBoundingClientRect();
    return {
      x: (e.clientX - rect.left) * (cv.width / rect.width),
      y: (e.clientY - rect.top) * (cv.height / rect.height)
    };
  };
  const readCell = (x, y) => {
    if (!DEMO_READY || !DEMO) return;
    const labelW = MATRIX.labelW,
      headerH = MATRIX.headerH;
    if (x < labelW || y < headerH) return;
    const { rows, cols } = matrixVisible();
    // Whole row and axis only: the window start is floored, and the
    // offset inside it is floored too, so a tap always lands on a
    // real word and a
    // real number — never a fractional row ("undefined", NaN).
    const axis = Math.min(
      R.E - 1,
      Math.floor(MATRIX.col0) +
        Math.floor(((x - labelW) / (cv.width - labelW)) * cols)
    );
    const row = Math.min(
      V - 1,
      Math.floor(MATRIX.row0) +
        Math.floor(((y - headerH) / (cv.height - headerH)) * rows)
    );
    const word = VOCAB[row];
    if (word === undefined) return;
    const We = DEMO.rnn.params.We;
    const val = We[row * R.E + axis];
    MATRIX.selRow = row;
    drawMatrix();
    $('matrixReadout').textContent =
      'Row #' +
      row +
      ' (“' +
      word +
      '”), Axis ' +
      (axis + 1) +
      ' = ' +
      fmt(val, 3) +
      '. That is one learned number in the table — one number on one axis. The whole stripe below is the word “' +
      word +
      '”: one number per axis.';
    const nums = [];
    for (let i = 0; i < R.E; i++)
      nums.push(
        '<span title="Axis ' +
          (i + 1) +
          ' = ' +
          fmt(We[row * R.E + i], 3) +
          '">' +
          fmt(We[row * R.E + i], 2) +
          '</span>'
      );
    $('matrixDetail').innerHTML =
      '<b>This whole stripe is the word “' +
      word +
      '” — one number per axis.</b>' +
      '<div class="matrix-nums">' +
      nums.join('') +
      '</div>' +
      '<div class="matrix-detail-note">Row #' +
      row +
      ' of the table. Axis 1 is the first number, Axis 64 the last. The same stripe, enlarged, is under “One word, up close”.</div>';
    // Link it to the rest of Step 2: the word's stripe, and the 3D
    // view.
    showVector(word);
    if (PLOT_WORDS.includes(word)) {
      $('angleA').value = word;
      renderAngle();
    }
  };
  cv.addEventListener('pointerdown', (e) => {
    cv.setPointerCapture(e.pointerId);
    const p = toCanvas(e);
    pointers.set(e.pointerId, { ...p, downX: p.x, downY: p.y });
    if (pointers.size === 2) {
      const [a, b] = [...pointers.values()];
      pinchDist = Math.hypot(a.x - b.x, a.y - b.y);
      pinched = true;
    }
  });
  cv.addEventListener('pointermove', (e) => {
    const p = pointers.get(e.pointerId);
    if (!p) return;
    const np = toCanvas(e);
    const dx = np.x - p.x,
      dy = np.y - p.y;
    pointers.set(e.pointerId, {
      ...np,
      downX: p.downX,
      downY: p.downY
    });
    if (pointers.size === 2) {
      const [a, b] = [...pointers.values()];
      const d = Math.hypot(a.x - b.x, a.y - b.y);
      if (pinchDist > 0 && d > 0) {
        matrixZoomAt((a.x + b.x) / 2, (a.y + b.y) / 2, d / pinchDist);
        pinchDist = d;
      }
    } else if (pointers.size === 1) {
      // Drag pans the window — but only once it has actually moved,
      // so a plain tap never pans.
      if (Math.hypot(np.x - p.downX, np.y - p.downY) > 8) {
        const { rows, cols } = matrixVisible();
        const hw = cv.width - MATRIX.labelW,
          hh = cv.height - MATRIX.headerH;
        MATRIX.row0 -= dy * (rows / hh);
        MATRIX.col0 -= dx * (cols / hw);
        matrixClampWindow();
        drawMatrix();
      }
    }
  });
  const endPointer = (e) => {
    const p = pointers.get(e.pointerId);
    const up = toCanvas(e);
    const wasTap =
      p &&
      pointers.size === 1 &&
      !pinched &&
      Math.hypot(up.x - p.downX, up.y - p.downY) < 8;
    pointers.delete(e.pointerId);
    if (pointers.size === 0) {
      if (wasTap) {
        readCell(up.x, up.y);
        if (e.pointerType === 'touch') {
          const now = performance.now();
          if (
            now - lastTapAt < 300 &&
            Math.hypot(e.clientX - lastTapX, e.clientY - lastTapY) <
              30
          ) {
            matrixResetZoom();
            lastTapAt = 0;
          } else {
            lastTapAt = now;
            lastTapX = e.clientX;
            lastTapY = e.clientY;
          }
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
  // Mouse wheel zooms into the point under the cursor; the canvas
  // takes the scroll so the page doesn't jump.
  cv.addEventListener(
    'wheel',
    (e) => {
      e.preventDefault();
      const p = toCanvas(e);
      matrixZoomAt(p.x, p.y, Math.exp(-e.deltaY * 0.0015));
    },
    { passive: false }
  );
  // Double-click (mouse) resets, same as double-tap.
  cv.addEventListener('dblclick', () => matrixResetZoom());
}

// ---------- interactive angle: pick two words, see the angle between
// them ----------
function buildAnglePickers() {
  const a = $('angleA'),
    b = $('angleB');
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
  a.addEventListener('change', renderAngle);
  b.addEventListener('change', renderAngle);
}
function renderAngle() {
  const mathEl = $('angleMath');
  if (!mathEl) return;
  if (!DEMO_READY || !DEMO) {
    mathEl.textContent =
      'The live learner has not started yet — press Start training at the top of the Next Word Prediction tab to begin.';
    return;
  }
  const wa = $('angleA').value,
    wb = $('angleB').value;
  const We = DEMO.rnn.params.We;
  const va = Array.from(
    We.slice(wordToId.get(wa) * R.E, wordToId.get(wa) * R.E + R.E)
  );
  const vb = Array.from(
    We.slice(wordToId.get(wb) * R.E, wordToId.get(wb) * R.E + R.E)
  );
  // Dot product, component by component — the maths that builds
  // correlation.
  let dot = 0,
    na = 0,
    nb = 0;
  const firstProds = [];
  for (let i = 0; i < R.E; i++) {
    const prod = va[i] * vb[i];
    dot += prod;
    na += va[i] * va[i];
    nb += vb[i] * vb[i];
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
  // Euclidean distance — the gap between the two arrow tips.
  let dist2 = 0;
  for (let i = 0; i < R.E; i++)
    dist2 += (va[i] - vb[i]) * (va[i] - vb[i]);
  const dist = Math.sqrt(dist2);
  // Three measures, side by side — each one computed from all 64
  // numbers. No single column decides any of them.
  const mEl = $('measures');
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
  // Light up the two arrows in the 3D graph, with the arc between
  // them.
  VIEW3D.selA = wa;
  VIEW3D.selB = wb;
  draw3d();
  mathEl.innerHTML =
    '<div class="row"><span>Dot product — multiply component by component, add them up</span><b>' +
    fmt(dot, 3) +
    '</b></div>' +
    '<div style="color:#9aa0b0;font-size:0.85rem;margin:2px 0 6px">First 6 of the 64 products: ' +
    esc(firstProds.join(' · ')) +
    ' · … (58 more) → sum ' +
    fmt(dot, 3) +
    '</div>' +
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

// ---------- the famous analogy: king - man + woman ≈ queen
// ----------
// Computed from the model's ACTUAL vectors — never staged. If the
// small model's analogy is weak, the number says so.
const ANALOGY_WORDS = { a: 'king', b: 'man', c: 'woman', d: 'queen' };
let ANALOGY_RESULT = null;
function getVec(word) {
  const id = wordToId.get(word);
  return Array.from(
    DEMO.rnn.params.We.slice(id * R.E, id * R.E + R.E)
  );
}
function computeAnalogy() {
  if (!DEMO_READY || !DEMO) return null;
  const va = getVec(ANALOGY_WORDS.a),
    vb = getVec(ANALOGY_WORDS.b),
    vc = getVec(ANALOGY_WORDS.c),
    vd = getVec(ANALOGY_WORDS.d);
  const res = va.map((v, i) => v - vb[i] + vc[i]);
  const cosToD = cosine(res, vd);
  // Where does the result really land? Its nearest words, from the
  // real vectors.
  const nearest = PLOT_WORDS.map((w) => ({
    w,
    c: cosine(res, getVec(w))
  }))
    .sort((x, y) => y.c - x.c)
    .slice(0, 3);
  ANALOGY_RESULT = { res, cosToD, nearest };
  return ANALOGY_RESULT;
}
function renderAnalogy() {
  const el = $('analogyMath');
  if (!el) return;
  if (!VIEW3D.showAnalogy) {
    el.textContent =
      'Turn the analogy on to see where it really lands.';
    return;
  }
  const r = computeAnalogy();
  if (!r) {
    el.textContent =
      'The live learner has not started yet — press Start training at the top of the Next Word Prediction tab to begin.';
    return;
  }
  const verdict =
    r.cosToD > 0.5
      ? 'It lands close to queen — the model has learned the analogy.'
      : r.cosToD > 0.2
        ? 'It lands part-way toward queen — the analogy is forming, but it is not there yet.'
        : 'It lands far from queen — the small model has not learned this analogy yet. That is a real result, not a failure of the page: watch the number as it trains.';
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
function toggleAnalogy() {
  if (!DEMO_READY || !DEMO) {
    $('analogyMath').textContent =
      'The live learner has not started yet — press Start training at the top of the Next Word Prediction tab to begin.';
    return;
  }
  VIEW3D.showAnalogy = !VIEW3D.showAnalogy;
  const btn = $('analogyBtn');
  if (btn)
    btn.textContent = VIEW3D.showAnalogy
      ? 'Hide the king − man + woman analogy'
      : 'Show the king − man + woman analogy';
  if (!VIEW3D.showAnalogy) {
    VIEW3D.analogyStep = 0;
    renderAnalogy();
    draw3d();
    return;
  }
  // Drawn step by step: the king arrow, then − man, then + woman.
  VIEW3D.analogyStep = 1;
  renderAnalogy();
  draw3d();
  setTimeout(() => {
    if (VIEW3D.showAnalogy) {
      VIEW3D.analogyStep = 2;
      draw3d();
    }
  }, 700);
}

// ---------- similarity heatmap: cosine between every pair, as a grid
// ----------
const HEAT_WORDS = ['king', 'queen', 'man', 'woman', 'dog', 'cat'];
function renderSimHeatmap() {
  const el = $('simHeatmap');
  if (!el || !DEMO_READY || !DEMO) return;
  const We = DEMO.rnn.params.We;
  const vecs = HEAT_WORDS.map((w) =>
    Array.from(
      We.slice(wordToId.get(w) * R.E, wordToId.get(w) * R.E + R.E)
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
    '</table><div class="vec-status">Green = arrows point together (similar) · red = arrows point apart. Recomputed live as the learner trains — watch the green blocks form.</div>';
  el.innerHTML = html;
}

// ---------- STEP 3: the network (3 layers) ----------
function renderModelStats() {
  const total = R.paramCount(V);
  const rows = [
    ['Vocabulary', V.toLocaleString() + ' words'],
    ['Embedding size', R.E + ' numbers'],
    ['Hidden state', R.H + ' numbers'],
    ['Layers', '3'],
    ['Total weights', total.toLocaleString()]
  ];
  $('modelStats').innerHTML = rows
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
function layerNumbers() {
  return [
    {
      name: '1 · Embedding',
      what: 'Looks up each word → 64 numbers',
      weights: V * R.E,
      detail:
        'One row per word: ' +
        V.toLocaleString() +
        ' rows × ' +
        R.E +
        ' numbers = ' +
        (V * R.E).toLocaleString() +
        ' weights. This table IS the model’s knowledge of what words mean — it starts random and is learned.'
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
        ' weights. Hidden → hidden (the memory loop): ' +
        R.H +
        '×' +
        R.H +
        ' = ' +
        (R.H * R.H).toLocaleString() +
        ' weights. Bias: ' +
        R.H +
        '. Total ' +
        (R.E * R.H + R.H * R.H + R.H).toLocaleString() +
        '.'
    },
    {
      name: '3 · Output',
      what: 'Scores every word as the next word',
      weights: V,
      detail:
        'The output reuses the embedding table (tied weights — the same table that turns a word into numbers also scores it as a next word), plus one bias per word: ' +
        V.toLocaleString() +
        ' biases. Total weights in the whole model: ' +
        R.paramCount(V).toLocaleString() +
        '.'
    }
  ];
}
function buildLayerList() {
  const layers = layerNumbers();
  const el = $('layerList');
  el.innerHTML = '';
  layers.forEach((L, i) => {
    const b = document.createElement('button');
    b.textContent = L.name;
    b.addEventListener('click', () => showLayer(i, b));
    el.appendChild(b);
  });
}
function showLayer(i, btn) {
  document
    .querySelectorAll('#layerList button')
    .forEach((b) => b.classList.remove('active'));
  if (btn) btn.classList.add('active');
  const L = layerNumbers()[i];
  $('layerDetail').innerHTML =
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
function renderFwdDisplay() {
  if (!PRE_READY) return;
  const prompt = 'the capital of france is';
  const ids = R.tokenizeWords(prompt, wordToId, 3);
  const { probs, h } = R.nextProbsFull(PRE, ids);
  const idx = Array.from({ length: probs.length }, (_, i) => i)
    .sort((a, b) => probs[b] - probs[a])
    .slice(0, 5);
  const rows = idx
    .map(
      (i) =>
        '<div class="row"><span>“' +
        esc(VOCAB[i]) +
        '”</span><b>' +
        (probs[i] * 100).toFixed(1) +
        '%</b></div>'
    )
    .join('');
  $('fwdDisplay').innerHTML =
    'After reading “' +
    prompt +
    '”, the hidden state’s first 6 numbers are <b>' +
    Array.from(h.slice(0, 6))
      .map((v) => fmt(v, 2))
      .join(', ') +
    '</b> and the top guesses for the next word are:' +
    rows;
}

// ---------- STEP 3½: the math behind a node (live) ----------
function sigmoid(z) {
  return 1 / (1 + Math.exp(-Math.max(-30, Math.min(30, z))));
}
const NODE = { x: [0.8, 0.6, 0.5], w: [0.9, 0.8, 0.6], b: 0.2 };
function buildNodeSliders() {
  const el = $('nodeSliders');
  el.innerHTML = '';
  const mk = (label, key, idx, min, max, step) => {
    const row = document.createElement('div');
    row.className = 'slider-row';
    row.innerHTML =
      '<label>' +
      label +
      '</label><input type="range" min="' +
      min +
      '" max="' +
      max +
      '" step="' +
      step +
      '" value="' +
      NODE[key][idx] +
      '"><output>' +
      fmt(NODE[key][idx], 2) +
      '</output>';
    const input = row.querySelector('input');
    input.addEventListener('input', () => {
      NODE[key][idx] = parseFloat(input.value);
      row.querySelector('output').textContent = fmt(
        NODE[key][idx],
        2
      );
      updateNodeMath();
    });
    el.appendChild(row);
  };
  for (let i = 0; i < 3; i++)
    mk('input ' + (i + 1), 'x', i, -1, 1, 0.05);
  for (let i = 0; i < 3; i++)
    mk('weight ' + (i + 1), 'w', i, -1, 1, 0.05);
  const brow = document.createElement('div');
  brow.className = 'slider-row';
  brow.innerHTML =
    '<label>bias</label><input type="range" min="-1" max="1" step="0.05" value="' +
    NODE.b +
    '"><output>' +
    fmt(NODE.b, 2) +
    '</output>';
  brow.querySelector('input').addEventListener('input', (e) => {
    NODE.b = parseFloat(e.target.value);
    brow.querySelector('output').textContent = fmt(NODE.b, 2);
    updateNodeMath();
  });
  el.appendChild(brow);
  updateNodeMath();
}
function updateNodeMath() {
  const prods = NODE.x.map((x, i) => x * NODE.w[i]);
  const sum = prods.reduce((a, b) => a + b, 0);
  const z = sum + NODE.b;
  const out = sigmoid(z);
  $('nodeSteps').innerHTML =
    prods
      .map(
        (p, i) =>
          '<div class="row"><span>input ' +
          (i + 1) +
          ' × weight ' +
          (i + 1) +
          ' (' +
          fmt(NODE.x[i], 2) +
          ' × ' +
          fmt(NODE.w[i], 2) +
          ')</span><b>' +
          fmt(p, 3) +
          '</b></div>'
      )
      .join('') +
    '<div class="row"><span>add them up</span><b>' +
    fmt(sum, 3) +
    '</b></div>' +
    '<div class="row"><span>+ bias (' +
    fmt(NODE.b, 2) +
    ')</span><b>' +
    fmt(z, 3) +
    '</b></div>' +
    '<div class="row"><span>through the sigmoid (activation)</span><b>' +
    fmt(out, 3) +
    '</b></div>';
  $('nodeOut').innerHTML =
    'The node fires with strength <b>' +
    fmt(out, 3) +
    '</b> (0 = silent, 1 = fully on).';
  drawSigmoid($('actCanvas'), z, out);
}
function drawSigmoid(canvas, z, out) {
  const ctx = canvas.getContext('2d');
  const W = canvas.width,
    H = canvas.height;
  ctx.clearRect(0, 0, W, H);
  ctx.strokeStyle = '#333a48';
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(0, H / 2);
  ctx.lineTo(W, H / 2);
  ctx.stroke();
  ctx.strokeStyle = '#2f6fed';
  ctx.lineWidth = 2;
  ctx.beginPath();
  for (let px = 0; px <= W; px++) {
    const zz = -6 + (px / W) * 12;
    const y = H - 14 - sigmoid(zz) * (H - 28);
    if (px === 0) ctx.moveTo(px, y);
    else ctx.lineTo(px, y);
  }
  ctx.stroke();
  const px = ((z + 6) / 12) * W,
    py = H - 14 - out * (H - 28);
  ctx.fillStyle = '#7be3a8';
  ctx.beginPath();
  ctx.arc(Math.max(4, Math.min(W - 4, px)), py, 6, 0, Math.PI * 2);
  ctx.fill();
  ctx.fillStyle = '#9aa0b0';
  ctx.font = '11px system-ui, sans-serif';
  ctx.fillText('z = ' + fmt(z, 2) + ' → fires ' + fmt(out, 3), 8, 14);
}

// ---------- the live learner (a fresh copy training on a Wikipedia
// slice) ----------
function initDemo(text) {
  const sents = R.tokenizeSentences(text, wordToId, 1, 2, 3);
  const stream = [];
  sents.forEach((s) => stream.push(...s));
  if (stream.length < 200) {
    $('trainExamples').textContent =
      'The training slice is too short (' +
      stream.length +
      ' words) — the live learner cannot start.';
    return;
  }
  const freq = new Float64Array(V);
  for (const id of stream) freq[id]++;
  freq[0] = 0;
  freq[1] = 0;
  freq[2] = 0;
  freq[3] = 0;
  const seed = 42 + Math.floor(Math.random() * 1000);
  DEMO = {
    rnn: R.makeRnn(V, seed),
    stream: Int32Array.from(stream),
    sents,
    negTable: R.buildNegTable(freq),
    rng: R.mulberry32(777),
    steps: 0,
    running: false,
    timer: null,
    lossHist: [],
    userPaused: false,
    lastBatch: [],
    lastUpdate: null,
    sample: null,
    birth: null
  };
  // Fixed sample window for the loss/update displays.
  DEMO.sample = {
    input: Array.from(stream.slice(0, R.SEQ_LEN)),
    target: Array.from(stream.slice(1, R.SEQ_LEN + 1))
  };
  const theId = wordToId.get('the');
  DEMO.birth = {
    emb: Array.from(
      DEMO.rnn.params.We.slice(theId * R.E, theId * R.E + 6)
    ).map((v) => fmt(v, 3)),
    firstGen: R.generate(
      DEMO.rnn,
      R.tokenizeWords(SAMPLE_PROMPT, wordToId, 3),
      VOCAB,
      { maxNew: 12, temp: 0.01, topK: 1, rng: DEMO.rng }
    )
      .map((g) => g.word)
      .join(' '),
    paramCount: R.paramCount(V)
  };
  DEMO_READY = true;
  setDot('demoDot', 'ready');
  renderDemoBadge();
  // Show a few real sentences from its slice.
  $('corpusList').innerHTML =
    sents
      .slice(0, 8)
      .map((s) => {
        const words = s
          .filter((id) => id !== 1 && id !== 2)
          .map((id) => VOCAB[id])
          .join(' ');
        return '<div>“' + esc(words) + '”</div>';
      })
      .join('') +
    '<div>…and ' +
    (sents.length - 8) +
    ' more sentences in its slice.</div>';
  renderBirth();
  renderGuessDisplay();
  renderLossDisplay();
  renderTrainStats();
  drawRnnDiagram();
  drawLoss();
  computeStep2();
  // Button-gated (v4.7.2): the live learner does NOT start on
  // page open any more — it waits for the "Start training" button
  // at the top of this tab (or the one in Step 4 · Repeat, or the
  // one on the ternary tab; all three drive the same demoToggle).
  // There is deliberately NO scroll-away observer and NO auto-start
  // on tab switch: the v4.6 observer paused the learner when its
  // sections left the viewport, and v4.6.1's hadVisible guard only
  // fixed the first callback — any later visible→hidden
  // transition (a layout shift as async content loads above the
  // sections, with no scrolling and no clicks) still called
  // demoPause() and froze the learner at step 0 or 3. So nothing
  // starts the learner except a button press, and nothing stops it
  // except a button press (or Reset, or one manual step).
  const topBtn = $('startTrainTopBtn');
  if (topBtn) topBtn.disabled = false;
  syncTrainButtons();
}
function demoSampleNeg(r) {
  return R.sampleNegTable(r, DEMO.negTable);
}
function demoTrainStepOnce() {
  const rnn = DEMO.rnn;
  const theId = wordToId.get('the');
  const wBefore = [
    rnn.params.We[theId * R.E],
    rnn.params.by[theId],
    rnn.params.Whh[0]
  ];
  const lossBefore = R.forwardWindow(
    rnn,
    DEMO.sample.input,
    DEMO.sample.target,
    demoSampleNeg,
    DEMO.rng
  ).loss;
  const g = R.zeroGrads(rnn);
  let loss = 0;
  const batch = [];
  for (let b = 0; b < 16; b++) {
    const start =
      (DEMO.rng() * (DEMO.stream.length - R.SEQ_LEN - 1)) | 0;
    const input = Array.from(
      DEMO.stream.slice(start, start + R.SEQ_LEN)
    );
    const target = Array.from(
      DEMO.stream.slice(start + 1, start + R.SEQ_LEN + 1)
    );
    const fwd = R.forwardWindow(
      rnn,
      input,
      target,
      demoSampleNeg,
      DEMO.rng
    );
    R.backwardWindow(rnn, g, input, target, fwd);
    loss += fwd.loss;
    batch.push(input.map((id) => VOCAB[id]).join(' '));
  }
  for (const k of Object.keys(g))
    for (let i = 0; i < g[k].length; i++) g[k][i] /= 16;
  R.adamStep(rnn, g, 0.005);
  const lossAfter = R.forwardWindow(
    rnn,
    DEMO.sample.input,
    DEMO.sample.target,
    demoSampleNeg,
    DEMO.rng
  ).loss;
  const wAfter = [
    rnn.params.We[theId * R.E],
    rnn.params.by[theId],
    rnn.params.Whh[0]
  ];
  DEMO.lastUpdate = {
    wBefore,
    wAfter,
    lossBefore,
    lossAfter,
    text: batch[0]
  };
  DEMO.lastBatch = batch;
  DEMO.steps++;
  DEMO.lossHist.push(loss / 16);
}
function demoTick() {
  if (!DEMO || !DEMO.running) return;
  const t0 = performance.now();
  do {
    demoTrainStepOnce();
  } while (performance.now() - t0 < 25);
  renderTrainStats();
  renderTrainExamples();
  if (DEMO.steps % 10 === 0) {
    renderGuessDisplay();
    renderLossDisplay();
    renderUpdateDisplay();
  }
  if (DEMO.steps % 20 === 0) drawLoss();
  if (DEMO.steps % 100 === 0) {
    renderDemoGen();
    computeStep2();
  }
  DEMO.timer = setTimeout(demoTick, 16);
}
// One source of truth for every Start/Pause button on the page:
// the top button on this tab, the Step 4 button, and the ternary
// tab's button all show the same label, derived from DEMO alone.
function trainBtnLabel() {
  if (!DEMO) return 'Start training';
  if (DEMO.running) return 'Pause training';
  return DEMO.steps > 0 ? 'Resume training' : 'Start training';
}
function trainStatusText() {
  if (!DEMO_READY || !DEMO) return 'Live learner — loading…';
  if (DEMO.running)
    return (
      'Live learner — training now, step ' +
      DEMO.steps +
      '. Press Pause training to stop it.'
    );
  if (DEMO.steps === 0)
    return (
      'Live learner — ready and waiting. ' +
      'Press Start training to begin.'
    );
  return (
    'Live learner — paused at step ' +
    DEMO.steps +
    '. Press Resume training to continue.'
  );
}
function syncTrainButtons() {
  const label = trainBtnLabel();
  const b1 = $('trainBtn');
  if (b1) b1.textContent = label;
  const b2 = $('startTrainTopBtn');
  if (b2) b2.textContent = label;
  if (window.__syncTernaryStartBtn)
    window.__syncTernaryStartBtn();
}
function demoStart() {
  if (!DEMO_READY || DEMO.running) return;
  DEMO.running = true;
  DEMO.timer = setTimeout(demoTick, 16);
  syncTrainButtons();
  renderDemoBadge();
}
function demoPause() {
  if (!DEMO || !DEMO.running) return;
  DEMO.running = false;
  clearTimeout(DEMO.timer);
  syncTrainButtons();
  renderDemoBadge();
}
function demoToggle() {
  if (!DEMO_READY) return;
  if (DEMO.running) {
    demoPause();
    DEMO.userPaused = true;
  } else {
    DEMO.userPaused = false;
    demoStart();
  }
}
function demoStepOnce() {
  if (!DEMO_READY) return;
  DEMO.userPaused = true;
  if (DEMO.running) demoPause();
  demoTrainStepOnce();
  renderTrainStats();
  renderTrainExamples();
  renderGuessDisplay();
  renderLossDisplay();
  renderUpdateDisplay();
  drawLoss();
  syncTrainButtons();
}
function demoReset() {
  if (!DEMO_READY) return;
  demoPause();
  DEMO.userPaused = false;
  const text =
    DEMO.sents
      .map((s) =>
        s
          .filter((id) => id !== 1 && id !== 2)
          .map((id) => VOCAB[id])
          .join(' ')
      )
      .join('. ') + '.';
  initDemo(text);
  renderUpdateDisplay();
}
function renderBirth() {
  const b = DEMO.birth;
  $('birthWeights').innerHTML =
    'The word “the” starts as 64 random numbers — the first 6: <b>' +
    b.emb.join(', ') +
    '</b> · every one of the ' +
    V.toLocaleString() +
    ' words starts like this, so the whole model is <b>' +
    b.paramCount.toLocaleString() +
    ' random numbers</b> that know nothing yet.';
  $('birthGuess').innerHTML =
    'Ask it to finish “' +
    SAMPLE_PROMPT +
    '” before it has seen a single word of Wikipedia, and it writes: <b>“' +
    esc(b.firstGen || '(nothing)') +
    '”</b> — pure nonsense from random weights. That is what “untrained” looks like.';
}
function renderGuessDisplay() {
  if (!DEMO_READY) return;
  const promptIds = R.tokenizeWords(SAMPLE_PROMPT, wordToId, 3);
  const { probs } = R.nextProbsFull(DEMO.rnn, promptIds);
  const idx = Array.from({ length: probs.length }, (_, i) => i)
    .sort((a, b) => probs[b] - probs[a])
    .slice(0, 3);
  const rows = idx
    .map(
      (i) =>
        '<div class="row"><span>“' +
        esc(VOCAB[i]) +
        '”</span><b>' +
        (probs[i] * 100).toFixed(1) +
        '%</b></div>'
    )
    .join('');
  $('guessDisplay').innerHTML =
    'After reading “' +
    SAMPLE_PROMPT +
    '”, the learner’s top guesses for the next word are (step ' +
    DEMO.steps +
    '):' +
    rows;
}
function renderLossDisplay() {
  if (!DEMO_READY) return;
  const fwd = R.forwardWindow(
    DEMO.rnn,
    DEMO.sample.input,
    DEMO.sample.target,
    demoSampleNeg,
    DEMO.rng
  );
  const trueId = DEMO.sample.target[0];
  const pFirst = fwd.steps[0].probs[0];
  $('lossDisplay').innerHTML =
    '<div class="row"><span>Chance it gives the right next word (“' +
    esc(VOCAB[trueId]) +
    '”)</span><b>' +
    (pFirst * 100).toFixed(1) +
    '%</b></div>' +
    '<div class="row"><span>Loss on that word (−log of the chance)</span><b>' +
    fmt(-Math.log(Math.max(1e-12, pFirst)), 3) +
    '</b></div>' +
    '<div class="row"><span>Loss over the whole sample window (24 words)</span><b>' +
    fmt(fwd.loss, 3) +
    '</b></div>' +
    '<div class="row"><span>Steps trained so far</span><b>' +
    DEMO.steps +
    '</b></div>';
}
function renderUpdateDisplay() {
  const el = $('updateDisplay');
  const u = DEMO.lastUpdate;
  if (!u) {
    el.textContent = 'No learning step has happened yet.';
    return;
  }
  el.innerHTML =
    'Most recent nudge, after the words “' +
    esc(u.text.split(' ').slice(0, 8).join(' ')) +
    ' …”:' +
    '<div class="row"><span>Loss on the sample sentence, before → after</span><b>' +
    fmt(u.lossBefore, 3) +
    ' → ' +
    fmt(u.lossAfter, 3) +
    '</b></div>' +
    '<div class="row"><span>One weight in “the” (embedding), before → after</span><b>' +
    fmt(u.wBefore[0], 4) +
    ' → ' +
    fmt(u.wAfter[0], 4) +
    '</b></div>' +
    '<div class="row"><span>One output bias for “the”, before → after</span><b>' +
    fmt(u.wBefore[1], 4) +
    ' → ' +
    fmt(u.wAfter[1], 4) +
    '</b></div>' +
    '<div class="row"><span>One hidden-to-hidden weight, before → after</span><b>' +
    fmt(u.wBefore[2], 4) +
    ' → ' +
    fmt(u.wAfter[2], 4) +
    '</b></div>';
}
function renderDemoBadge() {
  // The badge must never claim training has started while no step has
  // run: on v4.6 it said "training since the page opened" while steps
  // were 0, because initDemo set that text before the learner had
  // taken a step.
  if (!DEMO_READY || !DEMO) return;
  const slice = DEMO.stream.length.toLocaleString();
  if (DEMO.steps === 0)
    setBadge(
      'demoBadge',
      DEMO.userPaused
        ? 'Live learner — paused before it started'
        : 'Live learner — waiting for Start training'
    );
  else if (DEMO.running)
    setBadge(
      'demoBadge',
      'Live learner — training now, step ' +
        DEMO.steps +
        ' (' +
        slice +
        ' words of Wikipedia in its slice)'
    );
  else
    setBadge(
      'demoBadge',
      'Live learner — paused at step ' +
        DEMO.steps +
        ' (' +
        (DEMO.steps * 16 * R.SEQ_LEN).toLocaleString() +
        ' words fed so far)'
    );
  const st = $('topTrainStatus');
  if (st) st.textContent = trainStatusText();
}
function renderTrainStats() {
  if (!DEMO_READY) return;
  const avg =
    DEMO.lossHist.slice(-20).reduce((a, c) => a + c, 0) /
    Math.max(1, Math.min(20, DEMO.lossHist.length));
  $('trainStats').textContent =
    'Steps: ' +
    DEMO.steps +
    ' · Words fed: ' +
    (DEMO.steps * 16 * R.SEQ_LEN).toLocaleString() +
    ' · Loss (recent avg): ' +
    fmt(avg, 3);
  const theId = wordToId.get('the');
  const emb = Array.from(
    DEMO.rnn.params.We.slice(theId * R.E, theId * R.E + 4)
  )
    .map((v) => fmt(v, 2))
    .join(' ');
  $('liveWeights').innerHTML =
    'Live weights — the word “the” as 64 numbers (first 4 shown): <b>' +
    emb +
    '</b> · output bias for “the”: <b>' +
    fmt(DEMO.rnn.params.by[theId], 2) +
    '</b> · these numbers move a little on every step.';
  renderDemoBadge();
}
function renderTrainExamples() {
  const el = $('trainExamples');
  if (!DEMO || !DEMO.lastBatch.length) {
    el.textContent =
      'No examples fed yet — press Start training at the top of this tab to begin.';
    return;
  }
  const shown = DEMO.lastBatch
    .slice(0, 2)
    .map(
      (t) => '“' + esc(t.split(' ').slice(0, 10).join(' ')) + ' …”'
    )
    .join(' · ');
  el.innerHTML =
    '<b>Latest batch fed in</b> (words ' +
    ((DEMO.steps - 1) * 16 * R.SEQ_LEN + 1).toLocaleString() +
    '–' +
    (DEMO.steps * 16 * R.SEQ_LEN).toLocaleString() +
    ' of the run): ' +
    shown +
    ' · …';
}
function renderDemoGen() {
  if (!DEMO_READY) return;
  const gen = R.generate(
    DEMO.rnn,
    R.tokenizeWords(SAMPLE_PROMPT, wordToId, 3),
    VOCAB,
    { maxNew: 16, temp: 0.8, topK: 40, rng: DEMO.rng }
  );
  $('demoGen').innerHTML =
    'After ' +
    DEMO.steps +
    ' steps it writes: <b>“' +
    esc(SAMPLE_PROMPT + ' ' + gen.map((g) => g.word).join(' ')) +
    '”</b>';
}
function drawRnnDiagram() {
  const cv = $('rnnCanvas');
  if (!cv) return;
  const ctx = cv.getContext('2d');
  const W = cv.width,
    H = cv.height;
  ctx.clearRect(0, 0, W, H);
  const box = (x, y, w, h, label, sub) => {
    ctx.fillStyle = '#10131a';
    ctx.strokeStyle = '#333a48';
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.roundRect(x, y, w, h, 8);
    ctx.fill();
    ctx.stroke();
    ctx.fillStyle = '#e8eaf0';
    ctx.font = 'bold 13px system-ui, sans-serif';
    ctx.textAlign = 'center';
    ctx.fillText(label, x + w / 2, y + h / 2 - 2);
    ctx.fillStyle = '#9aa0b0';
    ctx.font = '11px system-ui, sans-serif';
    ctx.fillText(sub, x + w / 2, y + h / 2 + 14);
  };
  const arrow = (x1, x2, y) => {
    ctx.strokeStyle = '#2f6fed';
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(x1, y);
    ctx.lineTo(x2, y);
    ctx.stroke();
    ctx.fillStyle = '#2f6fed';
    ctx.beginPath();
    ctx.moveTo(x2, y);
    ctx.lineTo(x2 - 8, y - 5);
    ctx.lineTo(x2 - 8, y + 5);
    ctx.closePath();
    ctx.fill();
  };
  const y = 70;
  box(10, y, 130, 56, 'word', '“the”');
  arrow(140, 165, y + 28);
  box(165, y, 130, 56, 'embedding', '64 numbers');
  arrow(295, 320, y + 28);
  box(320, y, 130, 56, 'hidden state', '64 numbers');
  arrow(450, 475, y + 28);
  box(475, y, 150, 56, 'next word', '10,004 chances');
  ctx.fillStyle = '#7d8394';
  ctx.font = '11px system-ui, sans-serif';
  ctx.textAlign = 'left';
  ctx.fillText(
    'SCHEMATIC — one word at a time, left to right. The real numbers are in the sections above.',
    10,
    H - 14
  );
}
function drawLoss() {
  const cv = $('lossCanvas');
  const ctx = cv.getContext('2d');
  const W = cv.width,
    H = cv.height;
  ctx.clearRect(0, 0, W, H);
  const data = DEMO ? DEMO.lossHist : [];
  if (data.length < 2) return;
  let mx = 0;
  data.forEach((v) => {
    mx = Math.max(mx, v);
  });
  mx = Math.max(mx, 0.1);
  ctx.strokeStyle = '#2f6fed';
  ctx.lineWidth = 2;
  ctx.beginPath();
  data.forEach((v, i) => {
    const x = 8 + (i / (data.length - 1)) * (W - 16);
    const y = H - 14 - (v / mx) * (H - 28);
    if (i === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  });
  ctx.stroke();
  ctx.fillStyle = '#9aa0b0';
  ctx.font = '11px system-ui, sans-serif';
  ctx.fillText(
    'loss over training — it should fall from about 4.2 toward 1 or below',
    8,
    14
  );
}

// ---------- the finished model: real training record + samples
// ----------
function renderPreStats() {
  if (!TRAIN_REC) return;
  const r = TRAIN_REC;
  const last = r.lossHist.length
    ? r.lossHist[r.lossHist.length - 1]
    : null;
  const first = r.lossHist.length ? r.lossHist[0] : null;
  const vl = r.valHist.length
    ? r.valHist[r.valHist.length - 1]
    : null;
  $('preStats').innerHTML =
    '<div class="row"><span>Training text</span><b>' +
    (r.corpusTokens ? r.corpusTokens.toLocaleString() : '—') +
    ' words of Simple Wikipedia' +
    (r.articles
      ? ' (' + r.articles.toLocaleString() + ' articles)'
      : '') +
    '</b></div>' +
    '<div class="row"><span>Training run</span><b>' +
    (r.totalSteps ? r.totalSteps.toLocaleString() : '—') +
    ' steps' +
    (r.epochs ? ' · ' + r.epochs + ' passes over the text' : '') +
    '</b></div>' +
    '<div class="row"><span>Sampled loss, start → end</span><b>' +
    (first ? fmt(first.loss, 2) : '—') +
    ' → ' +
    (last ? fmt(last.loss, 2) : '—') +
    '</b></div>' +
    '<div class="row"><span>True loss on unseen text (validation)</span><b>' +
    (vl
      ? fmt(vl.valLoss, 2) + ' · perplexity ' + fmt(vl.ppl, 1)
      : '—') +
    '</b></div>';
}
function drawPreLoss() {
  const cv = $('preLossCanvas');
  if (!cv || !TRAIN_REC) return;
  const ctx = cv.getContext('2d');
  const W = cv.width,
    H = cv.height;
  ctx.clearRect(0, 0, W, H);
  const data = TRAIN_REC.lossHist;
  if (!data || data.length < 2) return;
  const step = Math.max(1, Math.floor(data.length / 200));
  const pts = data.filter((_, i) => i % step === 0);
  let mx = 0;
  pts.forEach((p) => {
    mx = Math.max(mx, p.loss);
  });
  mx = Math.max(mx, 0.1);
  ctx.strokeStyle = '#2f6fed';
  ctx.lineWidth = 2;
  ctx.beginPath();
  pts.forEach((p, i) => {
    const x = 8 + (i / (pts.length - 1)) * (W - 16);
    const y = H - 14 - (p.loss / mx) * (H - 28);
    if (i === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  });
  ctx.stroke();
  // Validation points (true loss) as green dots.
  if (TRAIN_REC.valHist) {
    ctx.fillStyle = '#7be3a8';
    TRAIN_REC.valHist.forEach((v) => {
      const x = 8 + (v.step / TRAIN_REC.totalSteps) * (W - 16);
      const y = H - 14 - (v.valLoss / mx) * (H - 28);
      ctx.beginPath();
      ctx.arc(x, y, 4, 0, Math.PI * 2);
      ctx.fill();
    });
  }
  ctx.fillStyle = '#9aa0b0';
  ctx.font = '11px system-ui, sans-serif';
  ctx.fillText(
    'blue = training loss (sampled) · green dots = true loss on unseen text',
    8,
    14
  );
}
function renderPreSamples() {
  if (!PRE_READY) return;
  const prompts = ['the cat sat on the', 'the sun is', 'dogs are'];
  const rng = R.mulberry32(5);
  const html = prompts
    .map((pr) => {
      const gen = R.generate(
        PRE,
        R.tokenizeWords(pr, wordToId, 3),
        VOCAB,
        { maxNew: 20, temp: 0.8, topK: 40, rng }
      );
      return (
        '<div>“' +
        esc(pr) +
        '” → <b>' +
        esc(gen.map((g) => g.word).join(' ')) +
        '</b></div>'
      );
    })
    .join('');
  $('preSamples').innerHTML = html;
}

// ---------- STEP 5: next-word prediction (finished model) ----------
let nextState = { ids: [], words: [] };
function runNextWord() {
  if (!PRE_READY) return;
  const text = $('nextInput').value;
  const ids = R.tokenizeWords(text, wordToId, 3);
  if (!ids.length) {
    $('nextStatus').textContent = 'Type a few words first.';
    return;
  }
  nextState = {
    ids,
    words:
      String(text)
        .toLowerCase()
        .match(/[a-z]+(?:'[a-z]+)?/g) || []
  };
  const { probs } = R.nextProbsFull(PRE, ids);
  const idx = Array.from({ length: probs.length }, (_, i) => i)
    .sort((a, b) => probs[b] - probs[a])
    .slice(0, 5);
  const top = idx[0];
  $('top5').innerHTML = idx
    .map((i) => {
      const pct = probs[i] * 100;
      return (
        '<div class="top5-row"><span class="w">' +
        esc(VOCAB[i]) +
        '</span><span class="bar"><i style="width:' +
        Math.min(100, pct * 4) +
        '%"></i></span><span class="p">' +
        pct.toFixed(1) +
        '%</span></div>'
      );
    })
    .join('');
  $('nextStatus').textContent =
    'Top guess: “' +
    VOCAB[top] +
    '” at ' +
    (probs[top] * 100).toFixed(1) +
    '%.';
  $('builtSentence').innerHTML =
    esc(nextState.words.join(' ')) + ' <b>…</b>';
  $('keepBtn').disabled = false;
  nextState.top = top;
}
function keepWriting() {
  if (!PRE_READY || nextState.top === undefined) return;
  nextState.words.push(VOCAB[nextState.top]);
  nextState.ids.push(nextState.top);
  $('nextInput').value = nextState.words.join(' ');
  $('builtSentence').innerHTML =
    esc(nextState.words.join(' ')) + ' <b>…</b>';
  runNextWord();
}

// ---------- TALK TO IT: generate from the finished model, word by
// word ----------
let chatBusy = false;
function sendChat() {
  if (!PRE_READY || chatBusy) return;
  const raw = $('chatInput').value.trim();
  if (!raw) return;
  const ids = R.tokenizeWords(raw, wordToId, 3);
  if (!ids.length) {
    $('chatStatus').textContent = 'Type a few ordinary words first.';
    return;
  }
  chatBusy = true;
  $('chatSend').disabled = true;
  const log = $('chatLog');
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
  $('chatInput').value = '';
  $('chatStatus').textContent = 'Writing…';
  const gen = R.generate(PRE, ids, VOCAB, {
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
      $('chatStatus').textContent =
        'Done — it wrote ' +
        words.length +
        ' words from its weights.';
      chatBusy = false;
      $('chatSend').disabled = false;
    }
  };
  tick();
  modelDiv.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
}

// ---------- boot ----------
// ---------- installable app: service worker ----------
// Registers sw.js, which caches the app shell AND the trained weights
// on first load, so the app opens from the device without
// re-downloading the AI. When a new version is pushed, the new worker
// activates at once and this offers a reload — no clearing anything
// by hand.
function showSwUpdate() {
  const el = $('swUpdate');
  if (el) el.hidden = false;
}
function registerSW() {
  if (!('serviceWorker' in navigator)) return;
  const reloadBtn = $('swReload');
  if (reloadBtn)
    reloadBtn.addEventListener('click', () =>
      window.location.reload()
    );
  window.addEventListener('load', () => {
    navigator.serviceWorker
      .register('sw.js')
      .then((reg) => {
        // A new worker is already waiting (a newer version was
        // pushed).
        if (reg.waiting) showSwUpdate();
        // The missed-update case (the v4.7.3 bug): the new worker
        // calls skipWaiting() on install, so it can activate and
        // claim the page BEFORE init() attaches the
        // controllerchange listener below. By the time this runs,
        // reg.waiting is null (the worker is active, not waiting)
        // and updatefound never fires for this page — so without
        // this check the open page silently stays stale. If a
        // worker controlled the page at boot and a DIFFERENT
        // worker is active now, the page is stale: offer the
        // reload. Same worker (or no worker at boot — a first
        // visit) means no banner.
        if (
          SW_CONTROLLER_AT_BOOT &&
          reg.active &&
          reg.active !== SW_CONTROLLER_AT_BOOT
        )
          showSwUpdate();
        reg.addEventListener('updatefound', () => {
          const nw = reg.installing;
          if (!nw) return;
          nw.addEventListener('statechange', () => {
            if (
              nw.state === 'installed' &&
              navigator.serviceWorker.controller
            )
              showSwUpdate();
          });
        });
      })
      .catch((e) => {
        console.warn('Service worker registration failed:', e);
      });
  });
  // A new worker took control — the new version is ready. Gated
  // on having had a controller at boot: on a first visit the
  // first worker claims the page and this fires with no previous
  // controller — that is an install, not an update, so no banner.
  // Only a page that already had a worker can be updated.
  navigator.serviceWorker.addEventListener(
    'controllerchange',
    () => {
      if (SW_CONTROLLER_AT_BOOT) showSwUpdate();
    }
  );
}

// ---------- view switching: Next Word Prediction <-> ternary /
// physics / optimizations ----------
const VIEWS = ['main', 'ternary', 'physics', 'opt', 'transformer', 'testing', 'sampling', 'bigai'];
function showView(name) {
  const views = {
    main: $('mainView'),
    ternary: $('ternaryView'),
    physics: $('physicsView'),
    opt: $('optView'),
    transformer: $('transformerView'),
    testing: $('testingView'),
    sampling: $('samplingView'),
    bigai: $('bigAiView')
  };
  if (!views.main || !views.ternary || !views.physics || !views.opt || !views.transformer || !views.testing || !views.sampling || !views.bigai)
    return;
  VIEWS.forEach((v) => {
    views[v].hidden = v !== name;
  });
  updateBottomBar(name);
  window.scrollTo(0, 0);
  if (name === 'main') {
    // Returning to this tab starts nothing: since v4.7.2 the
    // learner only trains after a Start training button is pressed,
    // and switching tabs must never start it — or restart it after
    // a pause — behind the user's back.
  } else if (name === 'ternary') {
    // The ternary tab's live demo shows this tab's live learner,
    // but opening the tab starts nothing — same rule as above.
    // The toggle is passed in so the ternary tab's own Start
    // training button drives the same learner.
    if (!window.__ternaryLoaded) {
      window.__ternaryLoaded = true;
      import('./ternary.js')
        .then((m) => m.initTernary(() => DEMO, demoToggle))
        .catch((e) => {
          const el = $('tLoadDetail');
          if (el)
            el.textContent =
              'The ternary experiment could not load: ' + e.message;
        });
    }
  } else if (name === 'physics') {
    if (!window.__physicsLoaded) {
      window.__physicsLoaded = true;
      import('./physics.js')
        .then((m) => m.initPhysics())
        .catch((e) => {
          const el = $('pLoadDetail');
          if (el)
            el.textContent =
              'The physics tab could not load: ' + e.message;
        });
    }
  } else if (name === 'transformer') {
    // Same rule as the other tabs: opening the tab starts nothing —
    // the transformer learner only trains after its own Start
    // training button is pressed. Lazily loads transformer.js on
    // first visit (see loadTransformerModule); if the module or its
    // weights have not landed yet, the tab says so.
    loadTransformerModule();
    // Lazily load the layer visuals too (transformer-viz.js); if
    // the import fails, the visuals stay in their honest empty
    // state ("not computed yet") — initTransformer is defensive.
    if (!window.__xfVizLoaded) {
      window.__xfVizLoaded = true;
      import('./transformer-viz.js')
        .then((m) => m.initTransformer())
        .catch(() => { /* viz stays in its honest empty state */ });
    }
  } else if (name === 'opt') {
    if (!window.__optLoaded) {
      window.__optLoaded = true;
      import('./optimizations.js')
        .then((m) => m.initOptimizations())
        .catch((e) => {
          const el = $('optStatus');
          if (el)
            el.textContent =
              'The optimizations view could not load: ' + e.message;
        });
    }
  } else if (name === 'testing') {
    // Same rule as the other tabs: opening the tab starts nothing —
    // the quiz only runs when its Run button is pressed. Lazily
    // loads testing.js on first visit; if the module has not
    // landed yet, the tab says so.
    if (!window.__testingLoaded) {
      window.__testingLoaded = true;
      import('./testing.js')
        .then((m) => m.initTesting(modelGetters()))
        .catch((e) => {
          const el = $('tLoadDetail');
          if (el)
            el.textContent =
              'The testing tab could not load: ' + e.message;
        });
    }
  } else if (name === 'sampling') {
    // Same rule: opening the tab generates nothing — only the
    // Generate button does. Lazily loads sampling.js on first
    // visit; if the module has not landed yet, the tab says so.
    if (!window.__samplingLoaded) {
      window.__samplingLoaded = true;
      import('./sampling.js')
        .then((m) => m.initSampling(modelGetters()))
        .catch((e) => {
          const el = $('sLoadDetail');
          if (el)
            el.textContent =
              'The sampling tab could not load: ' + e.message;
        });
    }
  } else if (name === 'bigai') {
    // Same rule, stronger: opening the tab downloads nothing —
    // neither the WebLLM engine nor any model weights. Both wait
    // for the tab's own Load button. Lazily loads bigai.js (a
    // small local module) on first visit.
    if (!window.__bigAiLoaded) {
      window.__bigAiLoaded = true;
      import('./bigai.js')
        .then((m) => m.initBigAi())
        .catch((e) => {
          const el = $('bLoadStatus');
          if (el)
            el.textContent =
              'The Big AI tab could not load: ' + e.message;
        });
    }
  }
}

// ----- slide-out sidebar (Next Word Prediction + experiments) -----
function initDrawer() {
  const btn = $('menuBtn'),
    drawer = $('drawer'),
    scrim = $('drawerScrim');
  if (!btn || !drawer || !scrim) return;
  const open = () => {
    drawer.classList.add('open');
    scrim.hidden = false;
    document.body.style.overflow = 'hidden';
    btn.setAttribute('aria-expanded', 'true');
  };
  const close = () => {
    drawer.classList.remove('open');
    scrim.hidden = true;
    document.body.style.overflow = '';
    btn.setAttribute('aria-expanded', 'false');
  };
  btn.addEventListener('click', () => {
    if (drawer.classList.contains('open')) close();
    else open();
  });
  scrim.addEventListener('click', close);
  document.addEventListener('keydown', (e) => {
    if (e.key === 'Escape') close();
  });
  $('drawerMain').addEventListener('click', () => {
    showView('main');
    close();
  });
  const dt = $('drawerTernary');
  if (dt)
    dt.addEventListener('click', () => {
      showView('ternary');
      close();
    });
  const dXf = $('drawerTransformer');
  if (dXf)
    dXf.addEventListener('click', () => {
      showView('transformer');
      close();
    });
  const dp = $('drawerPhysics');
  if (dp)
    dp.addEventListener('click', () => {
      showView('physics');
      close();
    });
  const dOpt = $('drawerOpt');
  if (dOpt)
    dOpt.addEventListener('click', () => {
      showView('opt');
      close();
    });
  const wireExp = (titleId, descId) => {
    const t = $(titleId),
      d = $(descId);
    if (!t || !d) return;
    t.addEventListener('click', () => {
      const expanded = t.getAttribute('aria-expanded') === 'true';
      t.setAttribute('aria-expanded', String(!expanded));
      d.hidden = expanded;
    });
  };
  wireExp('exp1Title', 'exp1Desc');
  wireExp('exp2Title', 'exp2Desc');
}

// ---------- walkthrough: syntax highlighting + copy buttons -----
// Hand-rolled, vendored, offline-safe: no CDN, no new file, no
// service-worker change. highlightCode wraps tokens in spans; it
// only ever reads a block's textContent, so the code text itself
// never changes, and running it twice is a no-op (dataset.hl).
// What each colour means (the legend at the top of every tab's
// walkthrough says the same, in plain words):
//   tk-imp — an imported function: defined in ANOTHER file and
//     brought in by an import (rnnStep from rnn.js, torch in
//     train.py). The import line itself is coloured the same way,
//     so you can see at a glance that the name lives elsewhere.
//   tk-fn  — a function defined in THIS file, called here.
//   tk-var — a variable: a named box holding a number, a list, or
//     an object. Declarations and uses get the same colour.
//   tk-kw  — a keyword: a word the language itself reserves
//     (const, function, return, if, def, class).
//   tk-str — a string: text between quotes.
//   tk-num — a number.
//   tk-com — a comment: words for the reader, ignored by the
//     machine.
//   tk-bi  — a built-in: a function or object the language ships
//     with (Math, console, print, len).
// A name after a dot that is neither imported nor built-in is a
// slot on an object (a property), not a standalone variable, so it
// stays plain. Operators stay plain. A regex literal (/.../) is
// left plain too: it is a pattern, not a string — but the scanner
// still has to skip over it, or the quotes inside it would start
// a phantom string.
const HL_SET = (s) => new Set(s.split(' '));
const HL_KEYWORDS_JS = HL_SET(
  'const let var function return if else for while do switch ' +
    'case break continue new class extends import from export ' +
    'default async await try catch finally throw typeof ' +
    'instanceof in of this delete void yield static get set ' +
    'super as'
);
const HL_KEYWORDS_PY = HL_SET(
  'def class return if elif else for while break continue pass ' +
    'import from as with try except finally raise lambda and or ' +
    'not in is None True False global nonlocal assert del yield ' +
    'async await'
);
const HL_BUILTINS_JS = HL_SET(
  'console Math JSON document window performance Float32Array ' +
    'Float64Array Int32Array Uint8Array Uint16Array Array Object ' +
    'String Number Boolean Promise fetch setTimeout setInterval ' +
    'clearTimeout clearInterval requestAnimationFrame parseInt ' +
    'parseFloat isNaN isFinite encodeURIComponent ' +
    'decodeURIComponent URL Blob FileReader localStorage ' +
    'sessionStorage navigator location history alert btoa atob ' +
    'Map Set WeakMap Symbol Error TypeError RangeError Date ' +
    'RegExp BigInt globalThis structuredClone queueMicrotask'
);
const HL_BUILTINS_PY = HL_SET(
  'print len range open list dict str int float bool tuple set ' +
    'isinstance issubclass enumerate zip min max sum abs round ' +
    'sorted reversed super type object Exception ValueError ' +
    'TypeError RuntimeError KeyError IndexError AttributeError ' +
    'NotImplementedError StopIteration getattr hasattr setattr ' +
    'delattr callable iter next input id hash repr format vars ' +
    'dir help ord chr hex bin oct any all divmod pow slice ' +
    'frozenset bytearray bytes memoryview complex'
);
// Imported modules, per file: the names the file brings in with an
// import. A member of one of these is an imported function when it
// is called (followed by '('), a class (starts with a capital but
// is not ALL_CAPS, like nn.Module), or a submodule in a longer
// chain (os.path); anything else (R.E, R.H, torch.float32,
// math.pi) is a plain value, so it gets the variable colour.
const HL_IMPORTS = {
  'app.js': { R: 1 },
  'ternary.js': { R: 1 },
  'train.mjs': { R: 1, fs: 1, path: 1 },
  'train-opt.mjs': { R: 1, fs: 1, path: 1 },
  'ternary-train.mjs': { R: 1, fs: 1, path: 1 },
  'train.py': {
    argparse: 1,
    json: 1,
    math: 1,
    os: 1,
    random: 1,
    time: 1,
    np: 1,
    torch: 1,
    nn: 1,
    F: 1,
  },
};
// A '/' starts a regex literal (not a division) when the previous
// meaningful character is an operator, punctuation, or a value
// keyword — the same rule a JavaScript reader uses. A division
// follows a value: a name, a number, ')' or ']'.
function hlIsRegexStart(text, i) {
  let j = i - 1;
  while (j >= 0 && /\s/.test(text[j])) j -= 1;
  if (j < 0) return true;
  const c = text[j];
  if (/[A-Za-z0-9_$]/.test(c)) {
    let k = j;
    while (k >= 0 && /[A-Za-z0-9_$]/.test(text[k])) k -= 1;
    const word = text.slice(k + 1, j + 1);
    return (
      word === 'return' ||
      word === 'typeof' ||
      word === 'case' ||
      word === 'throw' ||
      word === 'in' ||
      word === 'of' ||
      word === 'delete' ||
      word === 'void' ||
      word === 'await' ||
      word === 'yield' ||
      word === 'instanceof'
    );
  }
  return c !== ')' && c !== ']';
}
// text[i] is '/'. Returns the index just past the regex literal
// (body + flags), or i + 1 if it is not a well-formed regex.
function hlScanRegex(text, i) {
  let j = i + 1;
  let inClass = false;
  while (j < text.length) {
    const c = text[j];
    if (c === '\\') {
      j += 2;
      continue;
    }
    if (c === '\n') return i + 1;
    if (c === '[') inClass = true;
    if (c === ']') inClass = false;
    if (c === '/' && !inClass) {
      j += 1;
      while (j < text.length && /[a-z]/i.test(text[j])) j += 1;
      return j;
    }
    j += 1;
  }
  return i + 1;
}
// text[i] is a quote (' " or `). Returns the index just past the
// string, honouring backslash escapes. A Python triple-quoted
// string and a JS template literal may span lines; a single-quoted
// string may not.
function hlScanString(text, i, lang) {
  const q = text[i];
  let j = i + 1;
  let triple = false;
  if (lang === 'py' && text[j] === q && text[j + 1] === q) {
    triple = true;
    j += 2;
  }
  const multi = triple || q === '`';
  while (j < text.length) {
    const c = text[j];
    if (c === '\\') {
      j += 2;
      continue;
    }
    if (!multi && c === '\n') return j;
    if (c === q) {
      if (triple) {
        if (text[j + 1] === q && text[j + 2] === q) return j + 3;
        j += 1;
        continue;
      }
      return j + 1;
    }
    j += 1;
  }
  return j;
}
function highlightCode(codeEl) {
  if (!codeEl || codeEl.dataset.hl) return;
  const raw = codeEl.textContent;
  const det = codeEl.closest('details');
  const file = det ? det.dataset.file || '' : '';
  const lang = file.endsWith('.py') ? 'py' : 'js';
  const imports = HL_IMPORTS[file] || {};
  const keywords = lang === 'py' ? HL_KEYWORDS_PY : HL_KEYWORDS_JS;
  const builtins = lang === 'py' ? HL_BUILTINS_PY : HL_BUILTINS_JS;
  const identRe = /[A-Za-z_$][A-Za-z0-9_$]*/y;
  const numRe =
    /(?:0[xX][0-9a-fA-F_]+|0[bB][01_]+|0[oO][0-7_]+|\d[\d_]*(?:\.\d+)?(?:[eE][+-]?\d+)?)/y;
  let out = '';
  let i = 0;
  const n = raw.length;
  const emit = (cls, s) => {
    out += cls
      ? '<span class="' + cls + '">' + esc(s) + '</span>'
      : esc(s);
  };
  // index of the previous non-space character before pos
  const prevIdx = (pos) => {
    let j = pos - 1;
    while (j >= 0 && /\s/.test(raw[j])) j -= 1;
    return j;
  };
  // index of the next non-space character at or after pos
  const nextIdx = (pos) => {
    let j = pos;
    while (j < n && /\s/.test(raw[j])) j += 1;
    return j;
  };
  // the word ending at or before index pos
  const wordBefore = (pos) => {
    let j = pos;
    while (j >= 0 && /\s/.test(raw[j])) j -= 1;
    if (j < 0 || !/[A-Za-z0-9_$]/.test(raw[j])) return '';
    const end = j + 1;
    while (j >= 0 && /[A-Za-z0-9_$]/.test(raw[j])) j -= 1;
    return raw.slice(j + 1, end);
  };
  // is this identifier on a line that starts with import/from?
  // On such a line every non-keyword name is an imported name
  // (import torch.nn as nn — torch, nn, nn — and the alias).
  const onImportLine = (pos) => {
    const ls = raw.lastIndexOf('\n', pos - 1) + 1;
    const head = raw.slice(ls, pos).trim();
    return /^import\b/.test(head) || /^from\b/.test(head);
  };
  const classifyIdent = (name, start, end) => {
    // a string prefix (f"..." in Python) belongs to the string
    if (
      lang === 'py' &&
      /^(f|r|b|u|fr|rf|br|rb|bf|fb)$/i.test(name) &&
      (raw[end] === "'" || raw[end] === '"')
    )
      return 'str-prefix';
    if (keywords.has(name)) return 'tk-kw';
    if (onImportLine(start)) return 'tk-imp';
    const dot = prevIdx(start);
    if (dot >= 0 && raw[dot] === '.') {
      // a member: whose object is it?
      const obj = wordBefore(dot - 1);
      if (imports[obj]) {
        const after = raw[nextIdx(end)] || '';
        const cap =
          /^[A-Z]/.test(name) && name !== name.toUpperCase();
        if (after === '(' || after === '.' || cap)
          return 'tk-imp';
        return 'tk-var';
      }
      if (builtins.has(obj)) return 'tk-bi';
      return ''; // a plain property — no colour
    }
    if (imports[name]) return 'tk-imp';
    if (builtins.has(name)) return 'tk-bi';
    if ((raw[nextIdx(end)] || '') === '(') return 'tk-fn';
    return 'tk-var';
  };
  while (i < n) {
    const c = raw[i];
    if (lang === 'js' && c === '/' && raw[i + 1] === '/') {
      let j = raw.indexOf('\n', i);
      if (j < 0) j = n;
      emit('tk-com', raw.slice(i, j));
      i = j;
      continue;
    }
    if (lang === 'js' && c === '/' && raw[i + 1] === '*') {
      let j = raw.indexOf('*/', i + 2);
      j = j < 0 ? n : j + 2;
      emit('tk-com', raw.slice(i, j));
      i = j;
      continue;
    }
    if (lang === 'py' && c === '#') {
      let j = raw.indexOf('\n', i);
      if (j < 0) j = n;
      emit('tk-com', raw.slice(i, j));
      i = j;
      continue;
    }
    if (c === "'" || c === '"' || c === '`') {
      const j = hlScanString(raw, i, lang);
      emit('tk-str', raw.slice(i, j));
      i = j;
      continue;
    }
    if (lang === 'js' && c === '/' && hlIsRegexStart(raw, i)) {
      const j = hlScanRegex(raw, i);
      emit('', raw.slice(i, j));
      i = j;
      continue;
    }
    if (/[0-9]/.test(c)) {
      numRe.lastIndex = i;
      const m = numRe.exec(raw);
      if (m && m.index === i) {
        emit('tk-num', m[0]);
        i += m[0].length;
        continue;
      }
    }
    if (/[A-Za-z_$]/.test(c)) {
      identRe.lastIndex = i;
      const m = identRe.exec(raw);
      const name = m[0];
      const end = i + name.length;
      const cls = classifyIdent(name, i, end);
      if (cls === 'str-prefix') {
        const j = hlScanString(raw, end, lang);
        emit('tk-str', raw.slice(i, j));
        i = j;
        continue;
      }
      emit(cls, name);
      i = end;
      continue;
    }
    emit('', c);
    i += 1;
  }
  codeEl.innerHTML = out;
  codeEl.dataset.hl = '1';
}
function fallbackCopy(text, done) {
  const ta = document.createElement('textarea');
  ta.value = text;
  ta.style.position = 'fixed';
  ta.style.opacity = '0';
  document.body.appendChild(ta);
  ta.select();
  try {
    document.execCommand('copy');
  } catch (e) {
    /* clipboard unavailable — the button still reports Copied */
  }
  document.body.removeChild(ta);
  done();
}
function wireWalkthroughCode() {
  const blocks = document.querySelectorAll('pre.wt-code code');
  blocks.forEach((codeEl) => {
    const det = codeEl.closest('details');
    if (det && det.open) highlightCode(codeEl);
    if (det)
      det.addEventListener('toggle', () => {
        if (det.open) highlightCode(codeEl);
      });
  });
  document.querySelectorAll('.wt-copy').forEach((btn) => {
    btn.addEventListener('click', () => {
      const grid = btn.parentElement;
      const codeEl = grid
        ? grid.querySelector('pre.wt-code code')
        : null;
      const text = codeEl ? codeEl.textContent : '';
      const done = () => {
        btn.textContent = 'Copied';
        setTimeout(() => {
          btn.textContent = 'Copy';
        }, 1500);
      };
      if (navigator.clipboard && navigator.clipboard.writeText)
        navigator.clipboard.writeText(text).then(done, () =>
          fallbackCopy(text, done)
        );
      else fallbackCopy(text, done);
    });
  });
}

function init() {
  // Stamp the running version into the footer first, so the page
  // itself says which code is executing even if the service worker
  // served a mix.
  const fv = document.querySelector('footer p');
  if (fv && !fv.textContent.includes(APP_VERSION))
    fv.textContent += ' · App version ' + APP_VERSION + '.';
  buildNodeSliders();
  buildAnglePickers();
  setup3d();
  setupMatrixTap();
  registerSW();
  initDrawer();
  $('analogyBtn').addEventListener('click', toggleAnalogy);
  // draws the "waiting for the learner" message until training starts
  draw3d();
  $('tokBtn').addEventListener('click', runTokenizerDemo);
  $('tokInput').addEventListener('input', () => {
    if (VOCAB) runTokenizerDemo();
  });
  $('stepOnceBtn').addEventListener('click', demoStepOnce);
  $('trainBtn').addEventListener('click', demoToggle);
  $('startTrainTopBtn').addEventListener('click', demoToggle);
  $('resetBtn').addEventListener('click', demoReset);
  $('nextBtn').addEventListener('click', runNextWord);
  $('nextInput').addEventListener('keydown', (e) => {
    if (e.key === 'Enter') runNextWord();
  });
  $('keepBtn').addEventListener('click', keepWriting);
  $('chatSend').addEventListener('click', sendChat);
  $('chatInput').addEventListener('keydown', (e) => {
    if (e.key === 'Enter') sendChat();
  });
  wireWalkthroughCode();
  loadAll();
}
init();

// ---------- shared model access for the Testing + Sampling tabs ----------
// The new tabs live in their own modules (testing.js, sampling.js),
// lazy-loaded from showView like the other tabs. They cannot see
// app.js's top-level lets (modules have their own scope), so the
// access they need is passed in as getters:
//   getRnn — the finished RNN (PRE) or null while its weights
//     have not landed yet; the tab says so instead of faking it.
//   getVocab — the shared 10,004-word vocabulary (needed by both
//     generators to turn words into ids), or null while it has
//     not loaded yet.
//   ensureTransformer — loads the transformer module + shipped
//     weights on demand (the same loadTransformerModule the
//     transformer tab uses) and waits until they are ready.
//   askPhysics — loads physics.js on demand, waits for the
//     weights manifest, then asks the physics model one question
//     through its greedy generator.
let PHYS_MOD = null;
let PHYS_MOD_PROMISE = null;
function ensurePhysicsModule() {
  if (PHYS_MOD) return Promise.resolve(PHYS_MOD);
  if (PHYS_MOD_PROMISE) return PHYS_MOD_PROMISE;
  PHYS_MOD_PROMISE = import('./physics.js').then(async (m) => {
    await m.initPhysics();
    // The manifest loads in the background inside initPhysics,
    // so wait for it before handing the module out — otherwise
    // the first question would fail while the manifest was still
    // in flight.
    const deadline = Date.now() + 60000;
    while (!m.physicsWeightsReady()) {
      if (Date.now() > deadline)
        throw new Error(
          'The physics weights manifest could not load — see the Physics tab for the reason.'
        );
      await new Promise((r) => setTimeout(r, 200));
    }
    PHYS_MOD = m;
    return m;
  });
  return PHYS_MOD_PROMISE;
}
function ensureTransformerReady(timeoutMs) {
  loadTransformerModule();
  const deadline = Date.now() + (timeoutMs || 60000);
  return new Promise((resolve, reject) => {
    const tick = () => {
      if (XPRE_READY && XF_MOD) resolve({ mod: XF_MOD, model: XPRE });
      else if (Date.now() > deadline)
        reject(new Error('The transformer weights have not landed yet.'));
      else setTimeout(tick, 200);
    };
    tick();
  });
}
function modelGetters() {
  return {
    getRnn: () =>
      PRE_READY ? { R, model: PRE, vocab: VOCAB, wordToId } : null,
    getVocab: () => (VOCAB ? { vocab: VOCAB, wordToId } : null),
    ensureTransformer: () => ensureTransformerReady(60000),
    askPhysics: async (prompt, maxTokens, onProgress) => {
      const m = await ensurePhysicsModule();
      return m.generatePhysicsText(prompt, maxTokens, onProgress);
    }
  };
}

// ---------- v4.8: the transformer tab ----------
// The 12-layer transformer version of the small word-prediction
// model (d_model 64, 4 heads, context 32, same 10,004-word vocab
// and same Wikipedia corpus/split as the RNN). Its module
// (transformer.js) is written and gradcheck-validated (max rel err
// 6.4e-3); its shipped weights (weights-transformer.b64) are still
// training (NumPy run, ~3.9 h) and have not landed yet. This
// section is the tab's own wiring — the live learner, the
// shipped-model ask/chat, and the bottom-bar counters — and it
// degrades honestly when the weights have not landed yet: the
// ask/chat boxes stay disabled and say so, instead of faking
// answers. Nothing here trains on page open and nothing
// auto-starts on tab switch: same button-gated rule as the RNN
// learner (v4.7.2).

// The transformer's shipped training tokens: 2,049,748 — the
// corpus size, same Simple Wikipedia text and split as the RNN
// (train-loss.json corpusTokens, verified; relayed by the parent
// from the trainer). The counters below read this constant
// (shipped + live words).
const TRANSFORMER_SHIPPED_TOKENS = 2049748;
// Shipped tokens of the RNN / ternary models (train-loss.json
// corpusTokens, verified): the same Simple Wikipedia text.
const RNN_SHIPPED_TOKENS = 2049748;
// Shipped tokens of the physics model: the real Kaggle run
// (physics-training-log.json, verified) — 330,825,728 tokens
// seen over 4 epochs. No live learner runs on this tab, so the
// physics counter is this fixed total, never a climbing one.
const PHYSICS_SHIPPED_TOKENS = 330825728;
// Learning rate for the transformer live learner, per training
// window (trainStep does one Adam step per window, 16 windows per
// demo step). Measured in Node (v4.8 probe, 30 steps each):
//   lr 0.005: loss 3.968 -> 3.590
//   lr 0.002: loss 3.926 -> 3.469
//   lr 0.001: loss 3.991 -> 3.374
// 0.002 is the middle value: a steady visible drop with the least
// overshoot risk over hundreds of steps (16 Adam steps land per
// demo step, so even 0.002 learns fast).
const XF_DEMO_LR = 0.002;

let XF_MOD = null; // transformer.js module namespace, once imported
let XPRE = null; // shipped transformer { params }
let XPRE_READY = false;
let XDEMO = null; // live transformer learner (fresh, trains in-browser)
let XDEMO_READY = false;
let xfChatBusy = false;
let xfNextState = null;

// ---------- transformer module loading ----------
// Lazily imported on first visit to the tab (called from
// showView). If transformer.js is absent, the tab reports the
// failure and the Start button stays disabled — no fake learner.
function loadTransformerModule() {
  if (window.__xfLoaded) {
    xfMaybeInit();
    return;
  }
  window.__xfLoaded = true;
  import('./transformer.js')
    .then((m) => {
      XF_MOD = m;
      loadXfWeights();
      xfMaybeInit();
    })
    .catch((e) => {
      const el = $('xfLoadDetail');
      if (el)
        el.textContent =
          'The transformer module could not load: ' + e.message;
      setBadge(
        'xfDemoBadge',
        'Live learner — transformer.js has not landed yet'
      );
      const st = $('xfTrainStatus');
      if (st)
        st.textContent =
          'Live learner — waiting for transformer.js to land.';
    });
}

// Build the live learner once the module, the vocabulary, and the
// demo slice are all ready. Called from the bottom-bar heartbeat
// (updateWordCounters), so a slow demo slice just means a late
// start, not a missed one — and opening the tab early is safe.
function xfMaybeInit() {
  if (XDEMO || !XF_MOD) return;
  if (VOCAB) {
    setDot('xfVocabDot', 'ready');
    setBadge(
      'xfVocabBadge',
      'Vocabulary — ' +
        V.toLocaleString() +
        ' words ready (the same 10,000 most common English words)'
    );
  }
  if (!DEMO_READY || !DEMO) return;
  initXfDemo();
}

// Shipped transformer weights (weights-transformer.b64). If the
// file has not landed yet, the ask/chat boxes stay disabled and
// say so; the live learner is independent of them.
async function loadXfWeights() {
  if (!XF_MOD) return;
  try {
    const res = await fetch('weights-transformer.b64');
    if (!res.ok)
      throw new Error('weights-transformer.b64: HTTP ' + res.status);
    const b64 = (await res.text()).trim();
    // deserializeParams returns the whole model (params, Adam
    // state, dimensions) — the same shape makeTransformer builds —
    // so it is used as-is, exactly as PRE is used for the RNN.
    XPRE = XF_MOD.deserializeParams(b64, V);
    XPRE_READY = true;
    setDot('xfWeightsDot', 'ready');
    const pc =
      typeof XF_MOD.paramCount === 'function'
        ? XF_MOD.paramCount(V)
        : null;
    setBadge(
      'xfWeightsBadge',
      'Trained weights — ready' +
        (pc ? ' (' + pc.toLocaleString() + ' parameters)' : '')
    );
    $('xfNextBtn').disabled = false;
    $('xfChatInput').disabled = false;
    $('xfChatSend').disabled = false;
    $('xfNextStatus').textContent =
      'Ready — predicting with the transformer.';
    $('xfChatStatus').textContent =
      'Ready — the transformer is listening.';
  } catch (e) {
    setDot('xfWeightsDot', 'failed');
    setBadge(
      'xfWeightsBadge',
      'Trained weights — not available yet: ' + e.message
    );
    $('xfNextStatus').textContent =
      'The transformer weights have not landed yet — this box becomes live when they do.';
    $('xfChatStatus').textContent =
      'No trained weights yet — this box becomes live when the model is trained and uploaded.';
  }
}

// ---------- the transformer live learner ----------
// Mirrors initDemo/demoTrainStepOnce/demoTick for the RNN learner:
// a fresh model on the SAME demo slice (DEMO.stream), 16 windows
// per step, same sampled-softmax training. The only difference is
// the machine inside the step: XF_MOD.trainStep does one
// transformer's forward + backward + Adam for a window, and the
// module's own comment says the live learner calls it per window.
// transformer.js API (confirmed, gradcheck-validated): CTX = 32,
// makeTransformer(V, seed), trainStep(model, input, target,
// sampleNeg, rng, lr) returning the window loss (a number),
// nextProbsFull(model, promptIds) -> { probs, h } with
// pad/bos/unk/eos masked BEFORE softmax, generate(model,
// promptIds, inv, opts) with the same masking discipline,
// forward(model, inputIds, opts) -> { hidden, attn, logits, h, T }
// (hidden has 13 entries: block-0 input + 12 block outputs;
// attn[l] is layer l's attention), deserializeParams(b64, V)
// returning the whole model, paramCount(V) = 1,252,244.
function initXfDemo() {
  const T = XF_MOD;
  const seqLen = T.CTX;
  if (!seqLen) {
    const el = $('xfLoadDetail');
    if (el)
      el.textContent =
        'transformer.js does not export CTX — the live learner cannot start.';
    return;
  }
  const seed = 42 + Math.floor(Math.random() * 1000);
  XDEMO = {
    model: T.makeTransformer(V, seed),
    stream: DEMO.stream,
    sents: DEMO.sents,
    negTable: DEMO.negTable,
    rng: R.mulberry32(777),
    steps: 0,
    running: false,
    timer: null,
    lossHist: [],
    userPaused: false,
    lastBatch: [],
    sample: null,
    birth: null,
    seqLen,
    wordsPerStep: 16 * seqLen
  };
  // Fixed sample window for the displays.
  XDEMO.sample = {
    input: Array.from(DEMO.stream.slice(0, seqLen)),
    target: Array.from(DEMO.stream.slice(1, seqLen + 1))
  };
  XDEMO.birth = {
    firstGen: T.generate(
      XDEMO.model,
      R.tokenizeWords(SAMPLE_PROMPT, wordToId, 3),
      VOCAB,
      { maxNew: 12, temp: 0.01, topK: 1, rng: XDEMO.rng }
    )
      .map((g) => g.word)
      .join(' '),
    paramCount:
      typeof T.paramCount === 'function' ? T.paramCount(V) : null
  };
  XDEMO_READY = true;
  setDot('xfDemoDot', 'ready');
  xfRenderBadge();
  renderXfGuessDisplay();
  renderXfLossDisplay();
  renderXfTrainStats();
  renderXfDemoGen();
  xfDrawLoss();
  const btn = $('xfStartBtn');
  if (btn) btn.disabled = false;
  xfSyncTrainButtons();
}
function xfSampleNeg(r) {
  return R.sampleNegTable(r, XDEMO.negTable);
}
function xfTrainStepOnce() {
  const m = XDEMO.model;
  let loss = 0;
  const batch = [];
  for (let b = 0; b < 16; b++) {
    const start =
      (XDEMO.rng() * (XDEMO.stream.length - XDEMO.seqLen - 1)) | 0;
    const input = Array.from(
      XDEMO.stream.slice(start, start + XDEMO.seqLen)
    );
    const target = Array.from(
      XDEMO.stream.slice(start + 1, start + XDEMO.seqLen + 1)
    );
    const r = XF_MOD.trainStep(
      m,
      input,
      target,
      xfSampleNeg,
      XDEMO.rng,
      XF_DEMO_LR
    );
    loss += r;
    batch.push(input.map((id) => VOCAB[id]).join(' '));
  }
  XDEMO.lastBatch = batch;
  XDEMO.steps++;
  XDEMO.lossHist.push(loss / 16);
}
function xfTick() {
  if (!XDEMO || !XDEMO.running) return;
  const t0 = performance.now();
  do {
    xfTrainStepOnce();
  } while (performance.now() - t0 < 25);
  renderXfTrainStats();
  if (XDEMO.steps % 10 === 0) {
    renderXfGuessDisplay();
    renderXfLossDisplay();
  }
  if (XDEMO.steps % 20 === 0) xfDrawLoss();
  if (XDEMO.steps % 100 === 0) renderXfDemoGen();
  XDEMO.timer = setTimeout(xfTick, 16);
}
// One source of truth for the transformer tab's Start/Pause button,
// derived from XDEMO alone — the transformer learner is independent
// of the RNN learner, so its button is synced separately.
function xfTrainBtnLabel() {
  if (!XDEMO) return 'Start training';
  if (XDEMO.running) return 'Pause training';
  return XDEMO.steps > 0 ? 'Resume training' : 'Start training';
}
function xfTrainStatusText() {
  if (!XDEMO_READY || !XDEMO)
    return 'Live learner — waiting for the transformer module…';
  if (XDEMO.running)
    return (
      'Live learner — training now, step ' +
      XDEMO.steps +
      '. Press Pause training to stop it.'
    );
  if (XDEMO.steps === 0)
    return (
      'Live learner — ready and waiting. ' +
      'Press Start training to begin.'
    );
  return (
    'Live learner — paused at step ' +
    XDEMO.steps +
    '. Press Resume training to continue.'
  );
}
function xfSyncTrainButtons() {
  const b = $('xfStartBtn');
  if (b) b.textContent = xfTrainBtnLabel();
}
function xfStart() {
  if (!XDEMO_READY || XDEMO.running) return;
  XDEMO.running = true;
  XDEMO.timer = setTimeout(xfTick, 16);
  xfSyncTrainButtons();
  xfRenderBadge();
}
function xfPause() {
  if (!XDEMO || !XDEMO.running) return;
  XDEMO.running = false;
  clearTimeout(XDEMO.timer);
  xfSyncTrainButtons();
  xfRenderBadge();
}
function xfToggle() {
  if (!XDEMO_READY) return;
  if (XDEMO.running) {
    xfPause();
    XDEMO.userPaused = true;
  } else {
    XDEMO.userPaused = false;
    xfStart();
  }
}
function xfRenderBadge() {
  if (!XDEMO_READY || !XDEMO) return;
  const slice = XDEMO.stream.length.toLocaleString();
  if (XDEMO.steps === 0)
    setBadge(
      'xfDemoBadge',
      XDEMO.userPaused
        ? 'Live learner — paused before it started'
        : 'Live learner — waiting for Start training'
    );
  else if (XDEMO.running)
    setBadge(
      'xfDemoBadge',
      'Live learner — training now, step ' +
        XDEMO.steps +
        ' (' +
        slice +
        ' words of Wikipedia in its slice)'
    );
  else
    setBadge(
      'xfDemoBadge',
      'Live learner — paused at step ' +
        XDEMO.steps +
        ' (' +
        (XDEMO.steps * XDEMO.wordsPerStep).toLocaleString() +
        ' words fed so far)'
    );
  const st = $('xfTrainStatus');
  if (st) st.textContent = xfTrainStatusText();
}

// ---------- transformer live-learner displays ----------
// Loss display: the RNN tab measures loss on a fixed sample window
// via forwardWindow; the transformer module's forward returns
// per-layer attention + hidden states, not a sample-window loss,
// so this display reports the real batch loss instead — the latest
// batch and the recent average, both from trainStep's returns.
// (If the module later reports a sample-window loss, this display
// gains that row; nothing here is estimated.)
function renderXfLossDisplay() {
  if (!XDEMO_READY) return;
  const n = Math.min(20, XDEMO.lossHist.length);
  const avg =
    XDEMO.lossHist.slice(-n).reduce((a, c) => a + c, 0) /
    Math.max(1, n);
  const last = XDEMO.lossHist.length
    ? XDEMO.lossHist[XDEMO.lossHist.length - 1]
    : null;
  $('xfLossDisplay').innerHTML =
    '<div class="row"><span>Loss on the latest batch (16 windows)</span><b>' +
    (last === null ? '—' : fmt(last, 3)) +
    '</b></div>' +
    '<div class="row"><span>Loss, recent average (last 20 steps)</span><b>' +
    (XDEMO.lossHist.length ? fmt(avg, 3) : '—') +
    '</b></div>' +
    '<div class="row"><span>Steps trained so far</span><b>' +
    XDEMO.steps +
    '</b></div>' +
    '<div class="row"><span>Words fed so far</span><b>' +
    (XDEMO.steps * XDEMO.wordsPerStep).toLocaleString() +
    '</b></div>';
}
// Next-word chances for a prompt, from the live learner.
// Prefers nextProbsFull(model, ids) — confirmed in
// transformer.js, same masking discipline as R.nextProbsFull —
// and otherwise reads the last position's distribution out of
// forward(model, ids): forward returns { hidden, attn, logits,
// h, T } with logits for the last position only, so those are
// softmaxed here. (The fallback's logits are unmasked; the
// nextProbsFull path is the real one.)
function xfTopProbs(promptIds) {
  const T = XF_MOD;
  if (typeof T.nextProbsFull === 'function') {
    const r = T.nextProbsFull(XDEMO.model, promptIds);
    return r.probs || r;
  }
  const fwd = T.forward(XDEMO.model, promptIds);
  if (!fwd) return null;
  if (fwd.probs) return fwd.probs;
  if (fwd.lastProbs) return fwd.lastProbs;
  if (fwd.logits) {
    const lg = fwd.logits;
    let mx = -Infinity;
    for (let i = 0; i < lg.length; i++) if (lg[i] > mx) mx = lg[i];
    const probs = new Float64Array(lg.length);
    let s = 0;
    for (let i = 0; i < lg.length; i++) {
      probs[i] = Math.exp(lg[i] - mx);
      s += probs[i];
    }
    for (let i = 0; i < lg.length; i++) probs[i] /= s;
    return probs;
  }
  return null;
}
function renderXfGuessDisplay() {
  if (!XDEMO_READY) return;
  const promptIds = R.tokenizeWords(SAMPLE_PROMPT, wordToId, 3);
  const probs = xfTopProbs(promptIds);
  if (!probs) {
    $('xfGuessDisplay').textContent =
      'The transformer module did not return next-word chances for this prompt.';
    return;
  }
  const idx = Array.from({ length: probs.length }, (_, i) => i)
    .sort((a, b) => probs[b] - probs[a])
    .slice(0, 3);
  const rows = idx
    .map(
      (i) =>
        '<div class="row"><span>“' +
        esc(VOCAB[i]) +
        '”</span><b>' +
        (probs[i] * 100).toFixed(1) +
        '%</b></div>'
    )
    .join('');
  $('xfGuessDisplay').innerHTML =
    'After reading “' +
    SAMPLE_PROMPT +
    '”, the learner’s top guesses for the next word are (step ' +
    XDEMO.steps +
    '):' +
    rows;
}
function renderXfDemoGen() {
  if (!XDEMO_READY) return;
  const gen = XF_MOD.generate(
    XDEMO.model,
    R.tokenizeWords(SAMPLE_PROMPT, wordToId, 3),
    VOCAB,
    { maxNew: 16, temp: 0.8, topK: 40, rng: XDEMO.rng }
  );
  $('xfDemoGen').innerHTML =
    'After ' +
    XDEMO.steps +
    ' steps it writes: <b>“' +
    esc(
      SAMPLE_PROMPT + ' ' + gen.map((g) => g.word).join(' ')
    ) +
    '”</b>';
}
function renderXfTrainStats() {
  if (!XDEMO_READY) return;
  const n = Math.min(20, XDEMO.lossHist.length);
  const avg =
    XDEMO.lossHist.slice(-n).reduce((a, c) => a + c, 0) /
    Math.max(1, n);
  $('xfTrainStats').textContent =
    'Steps: ' +
    XDEMO.steps +
    ' · Words fed: ' +
    (XDEMO.steps * XDEMO.wordsPerStep).toLocaleString() +
    ' · Loss (recent avg): ' +
    (XDEMO.lossHist.length ? fmt(avg, 3) : '—');
  xfRenderBadge();
}
function xfDrawLoss() {
  const cv = $('xfLossCanvas');
  if (!cv) return;
  const ctx = cv.getContext('2d');
  const W = cv.width,
    H = cv.height;
  ctx.clearRect(0, 0, W, H);
  const data = XDEMO ? XDEMO.lossHist : [];
  if (data.length < 2) return;
  let mx = 0;
  data.forEach((v) => {
    mx = Math.max(mx, v);
  });
  mx = Math.max(mx, 0.1);
  ctx.strokeStyle = '#2f6fed';
  ctx.lineWidth = 2;
  ctx.beginPath();
  data.forEach((v, i) => {
    const x = 8 + (i / (data.length - 1)) * (W - 16);
    const y = H - 14 - (v / mx) * (H - 28);
    if (i === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  });
  ctx.stroke();
  ctx.fillStyle = '#9aa0b0';
  ctx.font = '11px system-ui, sans-serif';
  ctx.fillText(
    'transformer loss over training — it should fall as it learns',
    8,
    14
  );
}

// ---------- transformer: ask the shipped model ----------
// Mirrors runNextWord / keepWriting / sendChat, reading the
// shipped transformer (XPRE) instead of the shipped RNN (PRE).
// The prompt inputs live in the bottom bar; the displays stay here.
function xfRunNextWord() {
  if (!XPRE_READY) return;
  const text = $('xfNextInput').value;
  const ids = R.tokenizeWords(text, wordToId, 3);
  if (!ids.length) {
    $('xfNextStatus').textContent = 'Type a few words first.';
    return;
  }
  xfNextState = {
    ids,
    words:
      String(text)
        .toLowerCase()
        .match(/[a-z]+(?:'[a-z]+)?/g) || []
  };
  const probs = xfTopProbsForModel(XPRE, ids);
  if (!probs) {
    $('xfNextStatus').textContent =
      'The transformer module did not return next-word chances.';
    return;
  }
  const idx = Array.from({ length: probs.length }, (_, i) => i)
    .sort((a, b) => probs[b] - probs[a])
    .slice(0, 5);
  const top = idx[0];
  $('xfTop5').innerHTML = idx
    .map((i) => {
      const pct = probs[i] * 100;
      return (
        '<div class="top5-row"><span class="w">' +
        esc(VOCAB[i]) +
        '</span><span class="bar"><i style="width:' +
        Math.min(100, pct * 4) +
        '%"></i></span><span class="p">' +
        pct.toFixed(1) +
        '%</span></div>'
      );
    })
    .join('');
  $('xfNextStatus').textContent =
    'Top guess: “' +
    VOCAB[top] +
    '” at ' +
    (probs[top] * 100).toFixed(1) +
    '%.';
  $('xfBuiltSentence').innerHTML =
    esc(xfNextState.words.join(' ')) + ' <b>…</b>';
  $('xfKeepBtn').disabled = false;
  xfNextState.top = top;
}
// Same chances as xfTopProbs, but for a given model (the shipped
// one) instead of the live learner.
function xfTopProbsForModel(model, promptIds) {
  const T = XF_MOD;
  if (typeof T.nextProbsFull === 'function') {
    const r = T.nextProbsFull(model, promptIds);
    return r.probs || r;
  }
  const fwd = T.forward(model, promptIds);
  if (!fwd) return null;
  if (fwd.probs) return fwd.probs;
  if (fwd.lastProbs) return fwd.lastProbs;
  if (fwd.logits) {
    const lg = fwd.logits;
    let mx = -Infinity;
    for (let i = 0; i < lg.length; i++) if (lg[i] > mx) mx = lg[i];
    const probs = new Float64Array(lg.length);
    let s = 0;
    for (let i = 0; i < lg.length; i++) {
      probs[i] = Math.exp(lg[i] - mx);
      s += probs[i];
    }
    for (let i = 0; i < lg.length; i++) probs[i] /= s;
    return probs;
  }
  return null;
}
function xfKeepWriting() {
  if (!XPRE_READY || !xfNextState || xfNextState.top === undefined)
    return;
  xfNextState.words.push(VOCAB[xfNextState.top]);
  xfNextState.ids.push(xfNextState.top);
  $('xfNextInput').value = xfNextState.words.join(' ');
  $('xfBuiltSentence').innerHTML =
    esc(xfNextState.words.join(' ')) + ' <b>…</b>';
  xfRunNextWord();
}
function xfSendChat() {
  if (!XPRE_READY || xfChatBusy) return;
  const raw = $('xfChatInput').value.trim();
  if (!raw) return;
  const ids = R.tokenizeWords(raw, wordToId, 3);
  if (!ids.length) {
    $('xfChatStatus').textContent = 'Type a few ordinary words first.';
    return;
  }
  xfChatBusy = true;
  $('xfChatSend').disabled = true;
  const log = $('xfChatLog');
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
  $('xfChatInput').value = '';
  $('xfChatStatus').textContent = 'Writing…';
  const gen = XF_MOD.generate(XPRE, ids, VOCAB, {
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
      $('xfChatStatus').textContent =
        'Done — it wrote ' + words.length + ' words from its weights.';
      xfChatBusy = false;
      $('xfChatSend').disabled = false;
    }
  };
  tick();
  modelDiv.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
}

// ---------- bottom bar: one group per tab + live word counters ----------
// A counter is shipped training tokens + live words this browser's
// learner has actually processed this session:
//   RNN / ternary: 2,049,748 + DEMO.steps × 16 × 24 (the learner
//     reads 16 windows of 24 words per step; the ternary tab shows
//     the same learner, so its counter is the same number).
//   transformer: TRANSFORMER_SHIPPED_TOKENS + XDEMO.steps × 16 ×
//     SEQ_LEN (wordsPerStep, read off the learner when it builds).
//   physics: PHYSICS_SHIPPED_TOKENS, the fixed total from the
//     real Kaggle run — no live learner on this tab, so its bar
//     never climbs; it reads the shipped total.
// The totals are computed from the learners' step counts, so a
// counter climbs only while its learner is training and stands
// still when paused or not started — switching tabs cannot move
// one, because the step count does not move with the tab.
const BB_GROUPS = {
  main: 'bbMain',
  ternary: 'bbTernary',
  physics: 'bbPhysics',
  opt: 'bbOpt',
  transformer: 'bbTransformer',
  testing: 'bbTesting',
  sampling: 'bbSampling',
  bigai: 'bbBigAi'
};
function updateBottomBar(name) {
  for (const [view, id] of Object.entries(BB_GROUPS)) {
    const el = $(id);
    if (el) el.hidden = view !== name;
  }
  updateWordCounters();
}
function rnnWordsLive() {
  return DEMO_READY && DEMO ? DEMO.steps * 16 * R.SEQ_LEN : 0;
}
function xfWordsLive() {
  return XDEMO ? XDEMO.steps * XDEMO.wordsPerStep : 0;
}
function updateWordCounters() {
  // Heartbeat retry for the transformer learner: if its module has
  // loaded but the demo slice was not ready yet, build it now.
  xfMaybeInit();
  const rnnTotal = RNN_SHIPPED_TOKENS + rnnWordsLive();
  const rnnText =
    'RNN — <b>' + rnnTotal.toLocaleString() + '</b> words trained';
  const terText =
    'Ternary — <b>' + rnnTotal.toLocaleString() + '</b> words trained';
  const xfTotal = TRANSFORMER_SHIPPED_TOKENS + xfWordsLive();
  const xfText =
    'Transformer — <b>' +
    xfTotal.toLocaleString() +
    '</b> words trained';
  const physText =
    'Physics — <b>' +
    PHYSICS_SHIPPED_TOKENS.toLocaleString() +
    '</b> words trained';
  const set = (id, html) => {
    const el = $(id);
    if (el) el.innerHTML = html;
  };
  set('bbCountRnnNext', rnnText);
  set('bbCountRnnChat', rnnText);
  set('bbCountTerNext', terText);
  set('bbCountTerChat', terText);
  set('bbCountXfNext', xfText);
  set('bbCountXfChat', xfText);
  set('bbCountOptRnn', rnnText);
  set('bbCountOptXf', xfText);
  set('bbCountPhysics', physText);
}

// ---------- v4.8 wiring (runs once, at module load) ----------
// The transformer tab's buttons are wired here, not in init():
// init() is quoted verbatim in the walkthrough, and this wiring
// is new in v4.8. The elements exist from page load (their view is
// hidden, not absent), so wiring at module load is safe.
$('xfStartBtn').addEventListener('click', xfToggle);
$('xfNextBtn').addEventListener('click', xfRunNextWord);
$('xfNextInput').addEventListener('keydown', (e) => {
  if (e.key === 'Enter') xfRunNextWord();
});
$('xfKeepBtn').addEventListener('click', xfKeepWriting);
$('xfChatSend').addEventListener('click', xfSendChat);
$('xfChatInput').addEventListener('keydown', (e) => {
  if (e.key === 'Enter') xfSendChat();
});
// The Testing + Sampling drawer buttons are wired here for the
// same reason: initDrawer is quoted verbatim in the walkthrough,
// and these two tabs are new in v4.9.4. showView handles the rest.
$('drawerTesting').addEventListener('click', () => showView('testing'));
$('drawerSampling').addEventListener('click', () => showView('sampling'));
// Same reason again for Big AI, new in v4.9.5.
$('drawerBigAi').addEventListener('click', () => showView('bigai'));
updateBottomBar('main');
setInterval(updateWordCounters, 250);
