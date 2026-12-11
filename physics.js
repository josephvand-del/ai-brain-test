// VARIABLE MAP — the state this tab runs on.
//   P_READY — true once initPhysics has run (the module loaded).
//     The tab's sections check it before drawing anything.
//   P_STATS — the measured corpus counts (corpus-stats.json):
//     articles and tokens per source (physics, astronomy,
//     mathematics, OpenStax). Feeds the corpus table and the
//     parameter arithmetic. If it fails to load, the table says so.
//   P_TOK — the real BPE tokenizer: { vocab, merges,
//     byteEncoder }. Powers the live "try the tokenizer" demo.
//     Built from tokenizer.json; BPE_PATTERN splits text first,
//     then bpeEncodeWord merges pairs by rank, lowest first.
//   P_TRAIN_LOG — the real training record, fetched from
//     physics-training-log.json: the 7 logged loss points, the
//     verbatim sample at each one, and the story of each epoch.
//     Feeds the loss curve and the timeline. If it fails to
//     load, the curve and the timeline say so.
//   P_MANIFEST — the weights manifest, fetched from
//     physics-weights-manifest.json: where the trained model
//     file lives (in the repo, served by the site itself) and its final numbers.
//   P_WEIGHTS_READY — true once a manifest reports the trained
//     weights are ready. The ~50M model IS trained now (Kaggle,
//     Dec 3, 2026): 631 steps, 4 epochs, final val loss 3.917.
//   P_SESSION — the loaded onnxruntime-web session, once the
//     model file has downloaded. Null until the first question.
//   P_ORT — true once the onnxruntime-web library has loaded
//     from its CDN. The library is the engine that runs the
//     model in the browser; it is fetched lazily, on the first
//     question, so the page itself stays light.
//   P_ASK_BUSY — true while the model is answering, so a second
//     click cannot start a second generation on top of the first.
//   P_EPOCH — which epoch the timeline detail panel shows: 1-4.
//   BPE_PATTERN — the regex that chops text into pre-tokens
//     before merging. Change it and the tokenizer splits words
//     differently, so the demo's pieces stop matching tokenizer.json.

// AI Brain Tests v4.9.2 — "Physics Condensed". The ~50M-weight
// transformer, trained from scratch on physics text only, on a
// free Kaggle GPU (Dec 3, 2026): 631 steps, 4 epochs, 330.8
// million tokens seen, final validation loss 3.917. The trained
// weights live in one file (model_quantized.onnx, 63,604,869
// bytes) in the repo, served by the site itself — same origin,
// so the browser can fetch it with no cross-origin problem. The
// ask box at the top of the tab loads that file into the browser
// and really generates from it. Nothing here is faked: the loss
// curve, the timeline samples, and the answers all come from
// the real run and the real weights.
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

let P_READY = false;
let P_STATS = null;
let P_TOK = null; // { vocab, merges, byteEncoder }
// set once the manifest reports the trained weights are ready
let P_WEIGHTS_READY = false;
let P_TRAIN_LOG = null; // the real training record (see above)
let P_MANIFEST = null; // the weights manifest (see above)
let P_SESSION = null; // the loaded onnxruntime-web session
let P_ORT = false; // true once the onnxruntime-web library loads
let P_ASK_BUSY = false; // true while the model is answering
let P_EPOCH = 1; // which epoch the timeline detail panel shows

// ---------- the measured corpus ----------
async function loadCorpusStats() {
  try {
    const res = await fetch('corpus-stats.json');
    if (!res.ok)
      throw new Error('corpus-stats.json: HTTP ' + res.status);
    P_STATS = await res.json();
    setDot('pCorpusDot', 'ready');
    setBadge(
      'pCorpusBadge',
      'Corpus — measured: ' +
        P_STATS.totals.articles.toLocaleString() +
        ' articles, ' +
        P_STATS.totals.tokens.toLocaleString() +
        ' tokens'
    );
    renderCorpusStats();
  } catch (e) {
    setDot('pCorpusDot', 'failed');
    setBadge('pCorpusBadge', 'Corpus — could not load: ' + e.message);
    const el = $('pCorpusStats');
    if (el)
      el.textContent =
        'The corpus counts could not load. ' + e.message;
  }
}

function renderCorpusStats() {
  const el = $('pCorpusStats');
  if (!el || !P_STATS) return;
  const s = P_STATS.sources,
    t = P_STATS.totals;
  const rows = [
    [
      'Physics (Wikipedia)',
      s.physics.articles,
      s.physics.tokens,
      '24.1%'
    ],
    [
      'Astronomy (Wikipedia)',
      s.astronomy.articles,
      s.astronomy.tokens,
      '50.5%'
    ],
    [
      'Mathematics (Wikipedia)',
      s.mathematics.articles,
      s.mathematics.tokens,
      '23.5%'
    ],
    [
      'OpenStax textbooks',
      s.openstax.articles + ' books',
      s.openstax.tokens,
      '1.8%'
    ]
  ];
  el.innerHTML =
    '<table class="sim-table"><tr><th>Source</th><th>Articles</th><th>Tokens</th><th>Share</th></tr>' +
    rows
      .map(
        ([k, a, tk, sh]) =>
          '<tr><th>' +
          k +
          '</th><td>' +
          (typeof a === 'number' ? a.toLocaleString() : a) +
          '</td><td>' +
          tk.toLocaleString() +
          '</td><td>' +
          sh +
          '</td></tr>'
      )
      .join('') +
    '<tr><th>Total</th><td><b>' +
    t.articles.toLocaleString() +
    '</b></td><td><b>' +
    t.tokens.toLocaleString() +
    '</b></td><td><b>100%</b></td></tr></table>' +
    '<div style="color:#9aa0b0;font-size:0.85rem;margin-top:6px">Split for training: train.bin ' +
    t.train_tokens.toLocaleString() +
    ' tokens · val.bin ' +
    t.val_tokens.toLocaleString() +
    ' tokens (' +
    P_STATS.split.val_bin.articles +
    ' whole held-out physics articles, chosen by sha1 order — ' +
    'so the test measures new articles, not memorised ones).</div>';
}

// ---------- the trained-weights loader ----------
// The manifest says where the trained model file lives and what
// the run measured. A 404 here means the manifest is missing —
// an error state now, not a normal one: the model is trained and
// its manifest ships with the page.
async function loadWeightsManifest() {
  try {
    const res = await fetch('physics-weights-manifest.json');
    if (!res.ok) {
      setWeightsNotReady(
        'No manifest found (HTTP ' +
          res.status +
          ') — the page cannot find where the trained weights live.'
      );
      return;
    }
    const m = await res.json();
    if (m && m.status === 'ready' && m.files && m.model_url) {
      P_MANIFEST = m;
      P_WEIGHTS_READY = true;
      setDot('pWeightsDot', 'ready');
      setBadge(
        'pWeightsBadge',
        'Trained weights — ready (' + esc(String(m.files)) + ')'
      );
      $('pLoadDetail').textContent =
        'Trained on Kaggle, Dec 3, 2026: ' +
        m.steps +
        ' steps, ' +
        m.epochs +
        ' epochs, ' +
        Number(m.tokens_seen).toLocaleString() +
        ' tokens seen in ' +
        m.minutes +
        ' minutes. Final validation loss ' +
        m.val_loss +
        ' (perplexity about ' +
        m.perplexity +
        '). The model file is ' +
        (m.model_bytes / 1000000).toFixed(1) +
        ' MB on ' +
        m.host +
        ' — it downloads on your first question, then stays cached in this browser.';
      $('pAskStatus').textContent =
        'Trained weights ready — type a question at the top of the tab. Your first question downloads the 63.6 MB model file (once), then the model answers from its own weights, in your browser.';
    } else {
      setWeightsNotReady(
        'Manifest found but it does not point at a model file.'
      );
    }
  } catch (e) {
    // Network failure (offline, etc.) — same honest state, no console
    // noise.
    setWeightsNotReady(
      'Could not reach the weights manifest — the trained weights cannot be found right now.'
    );
  }
}
function setWeightsNotReady(detail) {
  setDot('pWeightsDot', '');
  setBadge('pWeightsBadge', 'Trained weights — not uploaded yet');
  const el = $('pLoadDetail');
  if (el)
    el.textContent =
      detail +
      ' The model itself is trained — this is a loading problem, not a missing model.';
}

// ---------- the BPE tokenizer (real — the same tokenizer.json the
// run uses) ----------
// Byte-level BPE, GPT-2 style. Verified in Node against the Python
// `tokenizers` library on 12 sentences (plain, physics, unicode,
// maths): identical pieces and ids on every one.
function bytesToUnicode() {
  const bs = [];
  for (let i = 33; i <= 126; i++) bs.push(i);
  for (let i = 161; i <= 172; i++) bs.push(i);
  for (let i = 174; i <= 255; i++) bs.push(i);
  const cs = bs.slice();
  let n = 0;
  for (let b = 0; b < 256; b++) {
    if (!bs.includes(b)) {
      bs.push(b);
      cs.push(256 + n);
      n++;
    }
  }
  const map = new Map();
  bs.forEach((b, i) => map.set(b, String.fromCodePoint(cs[i])));
  return map;
}
const BPE_PATTERN =
  /'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+/gu;

function bpeEncodeWord(word, merges) {
  let symbols = [...word];
  while (symbols.length > 1) {
    let bestRank = Infinity,
      bestIdx = -1;
    for (let i = 0; i < symbols.length - 1; i++) {
      const rank = merges.get(symbols[i] + '\u0001' + symbols[i + 1]);
      if (rank !== undefined && rank < bestRank) {
        bestRank = rank;
        bestIdx = i;
      }
    }
    if (bestIdx === -1) break;
    symbols.splice(
      bestIdx,
      2,
      symbols[bestIdx] + symbols[bestIdx + 1]
    );
  }
  return symbols;
}

function tokenizePhysics(text) {
  const out = [];
  const pretokens = text.match(BPE_PATTERN) || [];
  for (const pt of pretokens) {
    const bytes = new TextEncoder().encode(pt);
    const word = [...bytes]
      .map((b) => P_TOK.byteEncoder.get(b))
      .join('');
    for (const p of bpeEncodeWord(word, P_TOK.merges))
      out.push({ text: p, id: P_TOK.vocab[p] });
  }
  return out;
}

async function loadTokenizer() {
  try {
    const res = await fetch('tokenizer.json');
    if (!res.ok)
      throw new Error('tokenizer.json: HTTP ' + res.status);
    const j = await res.json();
    const merges = new Map();
    j.model.merges.forEach(([a, b], i) =>
      merges.set(a + '\u0001' + b, i)
    );
    P_TOK = {
      vocab: j.model.vocab,
      merges,
      byteEncoder: bytesToUnicode()
    };
    $('pTokBtn').disabled = false;
    $('pTokStatus').textContent =
      'Ready — this is the real tokenizer the training run will use: byte-level BPE, ' +
      Object.keys(P_TOK.vocab).length.toLocaleString() +
      ' pieces, trained on this corpus.';
    runPhysicsTokenizer();
    buildTokExamples();
  } catch (e) {
    $('pTokStatus').textContent =
      'The tokenizer could not load, so the live demo is off. ' +
      e.message;
  }
}

// The tokenizer's vocab strings are byte-level code points (GPT-2
// style): a piece like 'Ã¶' is really the two UTF-8 bytes of 'ö'. Map
// each code point back to its byte and decode the bytes as UTF-8, or
// 'ö' renders as mojibake ('rÃ¶'). One exception: BPE sometimes
// splits one character across two pieces (e.g. '½' as lone bytes 0xC2
// and 0xBD), and a lone byte is not valid UTF-8 on its own — those
// pieces fall back to their raw byte-level glyphs ('Â', '½'), the
// same convention GPT-2's own vocab uses. 'Ġ' is the byte for a space
// — show it as ␣ so the word boundaries are visible.
function decodePiece(p) {
  if (!P_TOK.byteDecoder) {
    P_TOK.byteDecoder = new Map();
    P_TOK.byteEncoder.forEach((ch, b) =>
      P_TOK.byteDecoder.set(ch, b)
    );
  }
  const bytes = [];
  const enc = new TextEncoder();
  for (const ch of p) {
    const b = P_TOK.byteDecoder.get(ch);
    if (b === undefined) bytes.push(...enc.encode(ch));
    else bytes.push(b);
  }
  const decoded = new TextDecoder('utf-8').decode(
    new Uint8Array(bytes)
  );
  return decoded.includes('\uFFFD') ? p : decoded;
}
function showPiece(p) {
  return decodePiece(p).replace(/Ġ/g, '␣').replace(/ /g, '␣');
}

function runPhysicsTokenizer() {
  if (!P_TOK) return;
  const text = $('pTokInput').value;
  const toks = tokenizePhysics(text);
  $('pTokenChips').innerHTML = toks
    .map(
      (t) =>
        '<span class="token-chip"><b>' +
        esc(showPiece(t.text)) +
        '</b><span class="tid">#' +
        t.id +
        '</span></span>'
    )
    .join('');
  $('pTokStatus').textContent =
    toks.length +
    ' piece' +
    (toks.length === 1 ? '' : 's') +
    ' — split live by the real BPE tokenizer (merges learned from the physics corpus). ' +
    'A piece like "quantum" survives whole because it appears so often in physics text; rare words get split into smaller pieces.';
}

function buildTokExamples() {
  const el = $('pTokExamples');
  if (!el) return;
  const ex = [
    'The photon has energy',
    'What is entropy?',
    'F = ma',
    'An electron orbits the nucleus',
    'The speed of light is 299792458 metres per second'
  ];
  el.innerHTML = '';
  ex.forEach((s) => {
    const b = document.createElement('button');
    b.type = 'button';
    b.textContent = '“' + s + '”';
    b.addEventListener('click', () => {
      $('pTokInput').value = s;
      runPhysicsTokenizer();
    });
    el.appendChild(b);
  });
}

// ---------- the ask box (answers from the real model) ----------
// One question = one continuation: the model was trained to
// guess the next piece, not to answer questions, so it continues
// your words the way it continued its training text. It will
// sound like physics and it will sometimes be wrong — a 50M
// model on 330M tokens learned the pattern, not the knowledge.
// Your question is never sent anywhere: the model runs in this
// browser, on your device.
//
// The download UI lives in the ask section (#pDlWrap): the
// progress bar shows the real download while the first question
// fetches the 63.6 MB file, and the spinner stays on while the
// model loads. If the download or the model load fails, the
// failure is written on the page — never silent.
function wireAskBox() {
  const btn = $('pAskBtn'),
    input = $('pAskInput'),
    out = $('pAskOut');
  if (!btn || !input || !out) return;
  // The download UI (progress bar + spinner) in the ask section.
  // The bar fills from the streaming download; the spinner stays
  // on while the model loads. Hidden again once the answer is in.
  const wrap = $('pDlWrap'),
    fill = $('pDlFill'),
    dlText = $('pDlText'),
    spinText = $('pDlSpinText');
  const mb = (n) => (n / 1000000).toFixed(1) + ' MB';
  const etaText = (s) => {
    if (s === null || s === undefined) return '';
    if (s >= 60) {
      const m = Math.round(s / 60);
      return ' — about ' + m + ' minute' + (m === 1 ? '' : 's') + ' left';
    }
    return ' — about ' + s + ' seconds left';
  };
  const onProgress = (p) => {
    if (!wrap) return;
    if (p.phase === 'cached') {
      wrap.hidden = false;
      if (fill) fill.style.width = '100%';
      if (dlText)
        dlText.textContent = 'Already downloaded — saved in this browser.';
      if (spinText) spinText.textContent = 'Loading the model…';
    } else if (p.phase === 'downloading') {
      wrap.hidden = false;
      const pct = p.total ? Math.round((100 * p.downloaded) / p.total) : 0;
      if (fill) fill.style.width = pct + '%';
      if (dlText)
        dlText.textContent =
          mb(p.downloaded) +
          ' of ' +
          mb(p.total) +
          ' — ' +
          pct +
          '%' +
          etaText(p.etaSecs);
      if (spinText) spinText.textContent = 'Downloading the model…';
    } else if (p.phase === 'downloaded') {
      wrap.hidden = false;
      if (fill) fill.style.width = '100%';
      if (dlText)
        dlText.textContent =
          mb(p.downloaded) + ' downloaded — saved in this browser.';
      if (spinText) spinText.textContent = 'Loading the model…';
    } else if (p.phase === 'loading') {
      wrap.hidden = false;
      if (spinText) spinText.textContent = 'Loading the model…';
    }
  };
  const hideDl = () => {
    if (wrap) wrap.hidden = true;
  };
  const ask = async () => {
    const q = input.value.trim();
    if (!q) {
      out.innerHTML =
        '<b>Type a question first.</b> Try “The force of gravity is” — a physics sentence the model has seen a thousand variations of.';
      return;
    }
    if (!P_WEIGHTS_READY || !P_MANIFEST) {
      out.innerHTML =
        '<b>No trained weights to answer with.</b> The model file could not be found — the page cannot reach its manifest. Your question was not sent anywhere.';
      return;
    }
    if (P_ASK_BUSY) return;
    P_ASK_BUSY = true;
    btn.disabled = true;
    out.innerHTML =
      '<b>Working…</b> ' +
      (P_SESSION
        ? 'The model is already loaded — generating now.'
        : 'Getting the model ready — the bar above shows the download or the loading. This happens once; later questions reuse the saved copy.');
    try {
      const text = await generatePhysics(q, 40, onProgress);
      hideDl();
      out.innerHTML =
        '<b>Model:</b> ' +
        esc(text) +
        '<div class="math-note" style="margin-top:8px">Generated live from the trained weights, in your browser — nothing was sent anywhere. The model continues text; it does not know facts. Check anything it says.</div>';
    } catch (e) {
      hideDl();
      out.innerHTML =
        '<b>Could not answer.</b> ' +
        esc(e.message) +
        ' Your question was not sent anywhere.';
      const st = $('pAskStatus');
      if (st) st.textContent = 'Could not answer: ' + e.message;
    }
    P_ASK_BUSY = false;
    btn.disabled = false;
  };
  btn.addEventListener('click', ask);
  input.addEventListener('keydown', (e) => {
    if (e.key === 'Enter') ask();
  });
}

// ---------- the loss curve: the real run, drawn from its log ----------
// Two lines from physics-training-log.json (7 logged points):
// validation loss (blue) is the honest score — measured on 63
// held-out physics articles the model never trained on — and
// training loss (orange) is the training signal. Both fell the
// whole run: validation 5.97 down to 3.92, training 4.38 down to
// 2.89. If the log file has not loaded, the chart says so
// instead of drawing a made-up curve.
function drawLossCurve() {
  const cv = $('pLossCanvas');
  if (!cv) return;
  const ctx = cv.getContext('2d');
  const W = cv.width,
    H = cv.height;
  ctx.clearRect(0, 0, W, H);
  const pts =
    (P_TRAIN_LOG && P_TRAIN_LOG.logged_points) || [];
  if (!pts.length) {
    ctx.strokeStyle = '#262b36';
    ctx.lineWidth = 1;
    ctx.strokeRect(8.5, 8.5, W - 17, H - 17);
    ctx.fillStyle = '#9aa0b0';
    ctx.font = '14px system-ui, sans-serif';
    ctx.textAlign = 'center';
    ctx.fillText(
      'The training log has not loaded — no curve to draw yet.',
      W / 2,
      H / 2 - 6
    );
    ctx.font = '12px system-ui, sans-serif';
    ctx.fillText(
      'Validation loss on the 63 held-out physics articles, once per 100 steps.',
      W / 2,
      H / 2 + 16
    );
    ctx.textAlign = 'left';
    return;
  }
  const lo =
    Math.min(...pts.map((p) => p.val_loss)) - 0.3;
  const hi =
    Math.max(...pts.map((p) => p.val_loss)) + 0.3;
  const maxStep = pts[pts.length - 1].step;
  const X = (s) => 44 + (s / maxStep) * (W - 54);
  const Y = (v) => 12 + ((hi - v) / (hi - lo)) * (H - 36);
  ctx.strokeStyle = '#262b36';
  ctx.lineWidth = 1;
  ctx.strokeRect(44.5, 11.5, W - 54, H - 34);
  ctx.fillStyle = '#9aa0b0';
  ctx.font = '11px system-ui, sans-serif';
  ctx.textAlign = 'right';
  for (let i = 0; i <= 4; i++) {
    const v = lo + ((hi - lo) * i) / 4;
    ctx.fillText(fmt(v, 1), 40, Y(v) + 4);
  }
  ctx.textAlign = 'left';
  const line = (key, color) => {
    ctx.strokeStyle = color;
    ctx.lineWidth = 2;
    ctx.beginPath();
    pts.forEach((p, i) => {
      if (i === 0) ctx.moveTo(X(p.step), Y(p[key]));
      else ctx.lineTo(X(p.step), Y(p[key]));
    });
    ctx.stroke();
    ctx.lineWidth = 1;
    ctx.fillStyle = color;
    pts.forEach((p) => {
      ctx.beginPath();
      ctx.arc(X(p.step), Y(p[key]), 3, 0, Math.PI * 2);
      ctx.fill();
    });
  };
  line('val_loss', '#5b8def');
  line('train_loss', '#e07a5f');
  ctx.fillStyle = '#5b8def';
  ctx.font = '13px system-ui, sans-serif';
  ctx.fillText('— Validation loss (held-out articles)', 52, H - 6);
  ctx.fillStyle = '#e07a5f';
  ctx.fillText('— Training loss', 280, H - 6);
  const last = pts[pts.length - 1];
  ctx.fillStyle = '#e8eaf0';
  ctx.font = '12px system-ui, sans-serif';
  ctx.fillText(
    'Final: val ' + fmt(last.val_loss, 3) + ' at step ' + last.step,
    X(last.step) - 120,
    Y(last.val_loss) - 10
  );
}

export async function initPhysics() {
  if (P_READY) return;
  P_READY = true;
  drawLossCurve();
  wireAskBox();
  loadTrainingLog();
  $('pTokInput').addEventListener('input', () => {
    if (P_TOK) runPhysicsTokenizer();
  });
  $('pTokBtn').addEventListener('click', runPhysicsTokenizer);
  loadCorpusStats();
  loadTokenizer();
  loadWeightsManifest();
}

// ---------- the training log: the real run, point by point ----------
// Fetches physics-training-log.json (verbatim from the Kaggle
// training_log.jsonl) and hands it to the loss curve and the
// timeline. The file is small — 7 logged points — so the whole
// run's numbers arrive in one fetch.
async function loadTrainingLog() {
  try {
    const res = await fetch('physics-training-log.json');
    if (!res.ok)
      throw new Error(
        'physics-training-log.json: HTTP ' + res.status
      );
    P_TRAIN_LOG = await res.json();
    drawLossCurve();
    renderTimeline();
  } catch (e) {
    const el = $('pTimelineDetail');
    if (el)
      el.innerHTML =
        '<p class="math-note">The training log could not load: ' +
        esc(e.message) +
        ' — the timeline and the loss curve cannot draw without it.</p>';
    drawLossCurve();
  }
}

// ---------- the timeline: four epoch cards + one detail panel ----------
// One card per epoch. Each card shows the step range and the
// validation-loss range inside that epoch, computed from the
// logged points — never typed in by hand. Clicking a card fills
// the detail panel below it: the story of that epoch, the logged
// points inside it, and the exact words the model wrote then.
function renderTimeline() {
  const cards = $('pTimelineCards');
  const detail = $('pTimelineDetail');
  if (!cards || !detail || !P_TRAIN_LOG) return;
  const log = P_TRAIN_LOG;
  cards.innerHTML = '';
  for (let e = 1; e <= 4; e++) {
    const pts = log.logged_points.filter(
      (p) => p.epoch === e
    );
    const vals = pts.map((p) => p.val_loss);
    const range =
      vals.length > 1
        ? fmt(Math.max(...vals), 2) +
          ' → ' +
          fmt(Math.min(...vals), 2)
        : fmt(vals[0], 2);
    const b = document.createElement('button');
    b.type = 'button';
    b.className =
      'p-epoch-card' + (e === P_EPOCH ? ' primary' : '');
    b.innerHTML =
      '<b>Epoch ' + e + '</b><span>' +
      esc(log.epoch_boundaries['epoch_' + e]) +
      '</span><span>Val loss ' + range + '</span>';
    b.addEventListener('click', () => selectEpoch(e));
    cards.appendChild(b);
  }
  selectEpoch(P_EPOCH);
}

function selectEpoch(e) {
  P_EPOCH = e;
  const log = P_TRAIN_LOG;
  const detail = $('pTimelineDetail');
  const cards = $('pTimelineCards');
  if (!log || !detail) return;
  if (cards) {
    cards.querySelectorAll('button').forEach((b, i) => {
      b.classList.toggle('primary', i + 1 === e);
    });
  }
  const pts = log.logged_points.filter((p) => p.epoch === e);
  const samples = log.samples_verbatim.filter(
    (s) => s.epoch === e
  );
  const story = log.story_per_epoch['epoch_' + e];
  let html =
    '<h4>Epoch ' +
    e +
    ' — ' +
    esc(log.epoch_boundaries['epoch_' + e]) +
    '</h4>' +
    '<p>' +
    esc(story) +
    '</p>' +
    '<table class="sim-table"><tr><th>Step</th><th>Minutes</th>' +
    '<th>Tokens seen</th><th>Learning rate</th>' +
    '<th>Train loss</th><th>Val loss</th></tr>';
  pts.forEach((p) => {
    html +=
      '<tr><th>' +
      p.step +
      '</th><td>' +
      p.elapsed_min +
      '</td><td>' +
      (p.tokens_seen_m * 1000000).toLocaleString() +
      '</td><td>' +
      p.lr +
      '</td><td>' +
      fmt(p.train_loss, 4) +
      '</td><td><b>' +
      fmt(p.val_loss, 4) +
      '</b></td></tr>';
  });
  html += '</table><h4>What it actually wrote</h4>';
  samples.forEach((s) => {
    html +=
      '<p class="p-sample">Step ' +
      s.step +
      ': “' +
      esc(s.sample) +
      '”</p>';
  });
  html +=
    '<p class="math-note">Verbatim from the training log — ' +
    'including the broken bits. Nothing here is cleaned up ' +
    'or reworded.</p>';
  detail.innerHTML = html;
}

// ---------- decode a list of piece ids back to text ----------
// The reverse of tokenizePhysics: look each id up in the
// vocabulary, join the pieces, then run the same byte-decode
// as decodePiece so 'Ġ' becomes a space and maths symbols come
// back whole.
function decodePhysicsIds(ids) {
  if (!P_TOK) return '';
  if (!P_TOK.idToPiece) {
    P_TOK.idToPiece = {};
    for (const [piece, id] of Object.entries(P_TOK.vocab))
      P_TOK.idToPiece[id] = piece;
  }
  const joined = ids
    .map((id) => P_TOK.idToPiece[id] || '')
    .join('');
  return decodePiece(joined);
}

// ---------- load onnxruntime-web, lazily, from its CDN ----------
// Why not transformers.js: that library loads a model from a
// Hugging Face-style folder (config.json, tokenizer.json, and
// an onnx/ subfolder all at one address). Our model is one file
// in the repo, served by the site itself, not a folder — so we call the engine underneath
// transformers.js directly. onnxruntime-web is that engine: the
// same library, without the folder assumption.
// One thread on purpose: the threaded build needs special
// headers (COOP/COEP) that GitHub Pages does not send, so it
// cannot run here. One thread with SIMD (single-instruction,
// multiple-data — one CPU step doing several numbers at once)
// works everywhere, just slower.
const ORT_URL =
  'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.17.3/dist/ort.min.js';
const ORT_WASM_PATH =
  'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.17.3/dist/';
function loadOrtScript() {
  if (P_ORT) return Promise.resolve();
  if (window.ort) {
    P_ORT = true;
    return Promise.resolve();
  }
  return new Promise((resolve, reject) => {
    const s = document.createElement('script');
    s.src = ORT_URL;
    s.onload = () => {
      const ort = window.ort;
      ort.env.wasm.wasmPaths = ORT_WASM_PATH;
      ort.env.wasm.numThreads = 1;
      ort.env.wasm.simd = true;
      P_ORT = true;
      resolve();
    };
    s.onerror = () =>
      reject(
        new Error(
          'The onnxruntime-web library could not be loaded ' +
            'from its CDN — check the connection and try again.'
        )
      );
    document.head.appendChild(s);
  });
}

// ---------- fetch the model file, caching it in the browser ----------
// The file is 63.6 MB — too big to re-download on every visit.
// The first fetch stores a copy in the browser's own cache
// (ai-brain-physics-model), so later questions reuse it. If the
// cache is unavailable (private mode, storage full), the plain
// fetch still works — it just downloads again next time.
//
// Two traps the v4.9 code hit, both fixed here:
//   1. The old host was a GitHub release asset, then a Dropbox
//      share. A release asset's redirect lands on a host that
//      sends no CORS headers, so a browser fetch can never read
//      it; the Dropbox share worked but needed a public link.
//      Since v4.9.2 the file lives in the repo itself, served
//      by the site — same origin, no cross-origin problem.
//   2. cache.put() of a redirected response throws (the stored
//      response's URL is not the requested one), and the old
//      code swallowed that error — so even a successful fetch
//      never stuck. The bytes are now stored as a fresh Response
//      built from the downloaded bytes, which the cache accepts,
//      and a failed store is ignored (the next question just
//      downloads again).
// The download streams (ReadableStream reader) so the progress
// bar shows real bytes. onProgress is called with phases:
//   {phase:'cached'} — served from the browser cache
//   {phase:'downloading', downloaded, total, etaSecs} — streaming
//   {phase:'downloaded', downloaded, total} — stored in the cache
//   {phase:'loading'} — the model session is being built
async function fetchModelBytes(onProgress) {
  const url = P_MANIFEST.model_url;
  const total = P_MANIFEST.model_bytes || 0;
  const report = (p) => {
    if (onProgress) onProgress(p);
  };
  // 1. The browser cache first — the usual path after the first
  //    question.
  try {
    const cache = await caches.open('ai-brain-physics-model');
    const hit = await cache.match(url);
    if (hit) {
      report({ phase: 'cached' });
      return new Uint8Array(await hit.arrayBuffer());
    }
  } catch (e) {
    // Cache unavailable — fall through to a plain download.
  }
  // 2. Streaming download with real progress.
  let res;
  try {
    res = await fetch(url);
  } catch (e) {
    // A fetch() throw is a blocked request (offline, or the file
    // is missing from the site) — the response never arrived.
    // Name it plainly so the page can say so instead of going quiet.
    throw new Error(
      'The model file could not be downloaded — the browser blocked the request (' +
        e.message +
        '). The file lives at ' +
        url +
        ' — check the connection and try again.'
    );
  }
  if (!res.ok) {
    if (res.status === 403)
      throw new Error(
        'The model file refused the download (HTTP 403). The file lives with the site itself, so this usually means it is missing from the repo — try reloading, and if it keeps failing the file needs to be put back.'
      );
    throw new Error(
      'The model file could not be downloaded (HTTP ' + res.status + ').'
    );
  }
  const len =
    Number(
      (res.headers && res.headers.get('content-length')) || total
    ) || total;
  if (res.body && typeof res.body.getReader === 'function') {
    const reader = res.body.getReader();
    const chunks = [];
    let got = 0;
    const t0 = Date.now();
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      chunks.push(value);
      got += value.byteLength;
      let etaSecs = null;
      const secs = (Date.now() - t0) / 1000;
      if (secs > 1 && got > 0 && len > got)
        etaSecs = Math.round(((len - got) / got) * secs);
      report({
        phase: 'downloading',
        downloaded: got,
        total: len,
        etaSecs
      });
    }
    const all = new Uint8Array(got);
    let off = 0;
    for (const c of chunks) {
      all.set(c, off);
      off += c.byteLength;
    }
    try {
      const cache = await caches.open('ai-brain-physics-model');
      await cache.put(url, new Response(all));
    } catch (e) {
      // The store failed — the model still works this once.
    }
    report({ phase: 'downloaded', downloaded: got, total: len });
    return all;
  }
  // No stream (an old browser): one-shot download, same store.
  const buf = await res.arrayBuffer();
  try {
    const cache = await caches.open('ai-brain-physics-model');
    await cache.put(url, new Response(new Uint8Array(buf)));
  } catch (e) {}
  report({ phase: 'downloaded', downloaded: buf.byteLength, total: len });
  return new Uint8Array(buf);
}

// ---------- the loaded model session (built once, reused) ----------
// The file's one Trilu node was replaced with Range + LessOrEqual
// before upload (weights untouched) because onnxruntime-web's
// WASM backend has no Trilu kernel — the Python verifier runs
// it fine, the browser could not even build a session.
async function ensurePhysicsSession(onProgress) {
  if (P_SESSION) return P_SESSION;
  await loadOrtScript();
  const bytes = await fetchModelBytes(onProgress);
  if (onProgress) onProgress({ phase: 'loading' });
  try {
    P_SESSION = await window.ort.InferenceSession.create(bytes, {
      executionProviders: ['wasm']
    });
  } catch (e) {
    throw new Error(
      'The model file downloaded but the browser could not load it as a model (' +
        e.message +
        '). The file may be damaged — try again, and if it keeps failing the model file needs re-uploading.'
    );
  }
  return P_SESSION;
}

// ---------- generate: the model continues your words ----------
// The same feed pattern the Python verifier proved
// (verify-model.py): first step feeds the whole prompt with an
// empty key/value cache; later steps feed only the newest token
// and the cache from the step before. Greedy decoding — always
// the most likely next piece — up to 40 new pieces, stopping
// early on <|endoftext|> (id 0). int64 tensors need BigInt
// values, hence BigInt64Array.
async function generatePhysics(prompt, maxTokens, onProgress) {
  const session = await ensurePhysicsSession(onProgress);
  const ort = window.ort;
  const ids = tokenizePhysics(prompt).map((t) => t.id);
  if (!ids.length)
    throw new Error('The prompt split into no pieces.');
  let past = {};
  for (let i = 0; i < 12; i++) {
    past['past_key_values.' + i + '.key'] = new ort.Tensor(
      'float32',
      new Float32Array(0),
      [1, 8, 0, 64]
    );
    past['past_key_values.' + i + '.value'] = new ort.Tensor(
      'float32',
      new Float32Array(0),
      [1, 8, 0, 64]
    );
  }
  const outIds = ids.slice();
  const VOCAB = 24576;
  for (let step = 0; step < maxTokens; step++) {
    const cur = step === 0 ? ids : [outIds[outIds.length - 1]];
    const feed = {
      input_ids: new ort.Tensor(
        'int64',
        BigInt64Array.from(cur.map((v) => BigInt(v))),
        [1, cur.length]
      ),
      attention_mask: new ort.Tensor(
        'int64',
        BigInt64Array.from(cur.map(() => 1n)),
        [1, cur.length]
      ),
      ...past
    };
    const out = await session.run(feed);
    const logits = out.logits.data;
    const last = logits.slice(
      (cur.length - 1) * VOCAB
    );
    let best = 0;
    let bestV = -Infinity;
    for (let v = 0; v < VOCAB; v++) {
      if (last[v] > bestV) {
        bestV = last[v];
        best = v;
      }
    }
    outIds.push(best);
    if (best === 0) break;
    past = {};
    for (let i = 0; i < 12; i++) {
      past['past_key_values.' + i + '.key'] =
        out['present.' + i + '.key'];
      past['past_key_values.' + i + '.value'] =
        out['present.' + i + '.value'];
    }
  }
  return decodePhysicsIds(outIds);
}

// ---------- one-question ask for the Testing + Sampling tabs ----------
// The same greedy generator the ask box uses, exposed so the new
// tabs can ask the physics model without driving the ask box's
// buttons. Returns the full generated text (the question echoed,
// then the model's continuation). Throws with a plain message
// when the weights are not available or the model fails — never
// a made-up answer. The download (63.6 MB) happens on the first
// call, with progress reported through onProgress exactly like
// the ask box; later calls reuse the saved session.
export async function generatePhysicsText(prompt, maxTokens, onProgress) {
  if (!P_WEIGHTS_READY || !P_MANIFEST) {
    throw new Error(
      'No trained weights to answer with — the model file could not be found.'
    );
  }
  return generatePhysics(prompt, maxTokens, onProgress);
}

// Whether the weights manifest has reported the trained weights
// ready. The manifest loads in the background when initPhysics
// runs, so callers that need the model (the Testing tab's quiz)
// wait on this instead of guessing.
export function physicsWeightsReady() {
  return !!(P_WEIGHTS_READY && P_MANIFEST);
}
