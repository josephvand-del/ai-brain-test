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
//   P_WEIGHTS_READY — true only if a manifest ever reports
//     trained weights. Today it never does: the ~50M model is not
//     trained yet, so the tab shows the empty loss chart and says
//     so, instead of faking a trained model.
//   BPE_PATTERN — the regex that chops text into pre-tokens
//     before merging. Change it and the tokenizer splits words
//     differently, so the demo's pieces stop matching tokenizer.json.

// AI Brain Tests v4.6 — "Physics Condensed". A new, bigger model in
// the making: a ~50M-weight transformer trained from scratch on
// physics text only. The model does NOT exist yet — nothing here is
// trained, and nothing on this tab fakes a trained model. What is
// real: the measured corpus (corpus-stats.json), the real BPE
// tokenizer trained on that corpus (tokenizer.json — the live demo
// below really tokenizes), and the exact parameter arithmetic from
// the design spec.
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
// set only if a manifest ever reports ready
let P_WEIGHTS_READY = false;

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

// ---------- the trained-weights loader (weights do not exist yet)
// ----------
async function loadWeightsManifest() {
  // There is no trained model yet. This fetch is expected to 404
  // until the weights are uploaded; a 404 is a normal state here, not
  // an error, and it must not spam the console.
  try {
    const res = await fetch('physics-weights-manifest.json');
    if (!res.ok) {
      setWeightsNotReady(
        'No manifest found (HTTP ' +
          res.status +
          ') — the trained weights have not been uploaded yet.'
      );
      return;
    }
    const m = await res.json();
    if (m && m.status === 'ready' && m.files) {
      P_WEIGHTS_READY = true;
      setDot('pWeightsDot', 'ready');
      setBadge(
        'pWeightsBadge',
        'Trained weights — ready (' + esc(String(m.files)) + ')'
      );
      $('pLoadDetail').textContent =
        'The trained physics model is uploaded. In-browser answering is not built yet, so the ask box below still cannot answer.';
      $('pAskStatus').textContent =
        'Trained weights found — but the in-browser answering is not built yet, so this box cannot answer.';
    } else {
      setWeightsNotReady(
        'Manifest found but no trained weights listed — not uploaded yet.'
      );
    }
  } catch (e) {
    // Network failure (offline, etc.) — same honest state, no console
    // noise.
    setWeightsNotReady(
      'Could not reach the weights manifest — the trained weights have not been uploaded yet.'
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
      ' The model has not been trained yet, so there is nothing to load.';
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

// ---------- the ask box (no trained weights yet — it says so
// plainly) ----------
function wireAskBox() {
  const btn = $('pAskBtn'),
    input = $('pAskInput'),
    out = $('pAskOut');
  if (!btn || !input || !out) return;
  const notReady = () => {
    if (P_WEIGHTS_READY) {
      out.innerHTML =
        '<b>Weights uploaded, answering not built yet.</b> The trained model files exist, but the ' +
        'in-browser answering (transformers.js + ONNX) is a separate job that has not been built — so this box ' +
        'still cannot answer. Your question was not sent anywhere.';
      return;
    }
    out.innerHTML =
      '<b>No trained weights yet.</b> This box will answer from the physics model once it is trained ' +
      'and uploaded — right now there is no model here to answer you. The training run has not started yet ' +
      '(Kaggle, free, about 3.5 hours once it runs). Your question was not sent anywhere.';
  };
  btn.addEventListener('click', notReady);
  input.addEventListener('keydown', (e) => {
    if (e.key === 'Enter') notReady();
  });
}

// ---------- the loss-curve area: an honest empty state ----------
function drawEmptyLoss() {
  const cv = $('pLossCanvas');
  if (!cv) return;
  const ctx = cv.getContext('2d');
  const W = cv.width,
    H = cv.height;
  ctx.clearRect(0, 0, W, H);
  ctx.strokeStyle = '#262b36';
  ctx.lineWidth = 1;
  ctx.strokeRect(8.5, 8.5, W - 17, H - 17);
  ctx.strokeStyle = '#232833';
  for (let i = 1; i < 4; i++) {
    ctx.beginPath();
    ctx.moveTo(8, 8 + ((H - 16) * i) / 4);
    ctx.lineTo(W - 8, 8 + ((H - 16) * i) / 4);
    ctx.stroke();
  }
  ctx.fillStyle = '#9aa0b0';
  ctx.font = '14px system-ui, sans-serif';
  ctx.textAlign = 'center';
  ctx.fillText(
    'No training yet — this chart fills with the real loss curve after the run.',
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
}

export async function initPhysics() {
  if (P_READY) return;
  P_READY = true;
  drawEmptyLoss();
  wireAskBox();
  $('pTokInput').addEventListener('input', () => {
    if (P_TOK) runPhysicsTokenizer();
  });
  $('pTokBtn').addEventListener('click', runPhysicsTokenizer);
  loadCorpusStats();
  loadTokenizer();
  loadWeightsManifest();
}
