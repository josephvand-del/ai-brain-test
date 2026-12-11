// Sampling tab — turn the knobs and watch the model change its
// mind.
//
// What this is: a playground for the three knobs the generators on
// this site actually use — temperature, top-k, and how many pieces
// the model writes. Pick a model, write a prompt, set the knobs,
// press Generate, and the model continues the prompt. The same
// generation functions the chat boxes use, with the knobs exposed
// instead of fixed.
//
// Honest limits, stated on the tab: top-p is not here, because the
// generators do not implement it — there is no knob for it to set.
// The physics model only takes how many pieces to write: it is
// greedy (always its most likely next piece), so temperature and
// top-k do not apply to it and their controls are disabled while
// it is picked.
import * as R from './rnn.js';

const $ = (id) => document.getElementById(id);
const esc = (s) =>
  String(s ?? '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;');

let S_READY = false;
let getters = null;
let busy = false;

function setStatus(text) {
  const el = $('sStatus');
  if (el) el.textContent = text;
}

function pickedModel() {
  const el = $('sModel');
  return el ? el.value : 'rnn';
}

// The physics download bar on this tab — same phases as the ask
// box's bar (cached / downloading / downloaded / loading), driven
// by the same onProgress report from the model loader.
function dlProgress(p) {
  const wrap = $('sDlWrap');
  if (!wrap) return;
  const fill = $('sDlFill'),
    dlText = $('sDlText'),
    spinText = $('sDlSpinText');
  const mb = (n) => (n / 1000000).toFixed(1) + ' MB';
  const etaText = (s) => {
    if (s === null || s === undefined) return '';
    if (s >= 60) {
      const m = Math.round(s / 60);
      return ' — about ' + m + ' minute' + (m === 1 ? '' : 's') + ' left';
    }
    return ' — about ' + s + ' seconds left';
  };
  if (p.phase === 'cached') {
    wrap.hidden = false;
    if (fill) fill.style.width = '100%';
    if (dlText) dlText.textContent = 'Already downloaded — saved in this browser.';
    if (spinText) spinText.textContent = 'Loading the model…';
  } else if (p.phase === 'downloading') {
    wrap.hidden = false;
    const pct = p.total ? Math.round((100 * p.downloaded) / p.total) : 0;
    if (fill) fill.style.width = pct + '%';
    if (dlText)
      dlText.textContent =
        mb(p.downloaded) + ' of ' + mb(p.total) + ' — ' + pct + '%' + etaText(p.etaSecs);
    if (spinText) spinText.textContent = 'Downloading the model…';
  } else if (p.phase === 'downloaded') {
    wrap.hidden = false;
    if (fill) fill.style.width = '100%';
    if (dlText)
      dlText.textContent = mb(p.downloaded) + ' downloaded — saved in this browser.';
    if (spinText) spinText.textContent = 'Loading the model…';
  } else if (p.phase === 'loading') {
    wrap.hidden = false;
    if (spinText) spinText.textContent = 'Loading the model…';
  }
}

function hideDl() {
  const wrap = $('sDlWrap');
  if (wrap) wrap.hidden = true;
}

function syncKnobs() {
  const isPhys = pickedModel() === 'phys';
  const temp = $('sTemp'),
    topK = $('sTopK'),
    tempVal = $('sTempVal'),
    topKVal = $('sTopKVal'),
    physNote = $('sPhysNote');
  if (temp) temp.disabled = isPhys;
  if (topK) topK.disabled = isPhys;
  if (tempVal) tempVal.style.opacity = isPhys ? 0.4 : 1;
  if (topKVal) topKVal.style.opacity = isPhys ? 0.4 : 1;
  if (physNote) physNote.hidden = !isPhys;
}

function showOutput(text, note) {
  const out = $('sOutput');
  if (out) out.innerHTML = esc(text);
  const noteEl = $('sOutNote');
  if (noteEl) noteEl.textContent = note || '';
}

async function generate() {
  if (busy) return;
  const promptEl = $('sPrompt');
  const prompt = promptEl ? promptEl.value.trim() : '';
  if (!prompt) {
    setStatus('Write a prompt first — the model needs something to continue.');
    return;
  }
  const maxNew = parseInt(($('sMaxTokens') || {}).value || '24', 10) || 24;
  const temp = parseFloat(($('sTemp') || {}).value || '0.8');
  const topK = parseInt(($('sTopK') || {}).value || '40', 10) || 40;
  const model = pickedModel();
  busy = true;
  const btn = $('sGenerate');
  if (btn) btn.disabled = true;
  try {
    if (model === 'phys') {
      setStatus('Asking the physics model…');
      const full = await getters.askPhysics(prompt, maxNew, dlProgress);
      hideDl();
      showOutput(
        full,
        'The physics model is greedy — it always picks its most likely next piece, so this output is the same every time.'
      );
      setStatus('Done.');
      return;
    }
    // RNN and transformer share one vocabulary and one generator
    // shape, so they share this path: tokenize, generate, join.
    const vocab = getters.getVocab();
    if (!vocab) {
      setStatus('The vocabulary has not loaded yet — generation does nothing until it does.');
      return;
    }
    const ids = R.tokenizeWords(prompt, vocab.wordToId, 3);
    if (!ids.length) {
      setStatus('None of those words are in the model’s vocabulary — try common words.');
      return;
    }
    const opts = { maxNew, temp, topK, rng: R.mulberry32((Math.random() * 1e9) | 0) };
    let gen;
    if (model === 'rnn') {
      const rnn = getters.getRnn();
      if (!rnn) {
        setStatus('The RNN weights have not landed yet — generation does nothing until they do.');
        return;
      }
      setStatus('Generating with the RNN…');
      gen = R.generate(rnn.model, ids, rnn.vocab, opts);
    } else {
      setStatus('Generating with the transformer…');
      const xf = await getters.ensureTransformer();
      gen = xf.mod.generate(xf.model, ids, vocab.vocab, opts);
    }
    showOutput(
      prompt + ' ' + gen.map((g) => g.word).join(' '),
      'The prompt is echoed, then the model’s continuation. Same prompt, same knobs, different dice roll — try Generate again.'
    );
    setStatus('Done.');
  } catch (e) {
    hideDl();
    setStatus('Generation failed: ' + e.message);
  } finally {
    busy = false;
    if (btn) btn.disabled = false;
  }
}

function syncVal(inputId, valId, suffix) {
  const input = $(inputId),
    val = $(valId);
  if (input && val) val.textContent = input.value + (suffix || '');
}

export function initSampling(g) {
  if (S_READY) return;
  S_READY = true;
  getters = g;
  const wire = (id, fn, event) => {
    const el = $(id);
    if (el) el.addEventListener(event || 'click', fn);
  };
  wire('sGenerate', generate);
  const model = $('sModel');
  if (model) model.addEventListener('change', syncKnobs);
  const temp = $('sTemp');
  if (temp)
    temp.addEventListener('input', () => syncVal('sTemp', 'sTempVal', ''));
  const topK = $('sTopK');
  if (topK)
    topK.addEventListener('input', () => syncVal('sTopK', 'sTopKVal', ''));
  syncVal('sTemp', 'sTempVal', '');
  syncVal('sTopK', 'sTopKVal', '');
  syncKnobs();
}
