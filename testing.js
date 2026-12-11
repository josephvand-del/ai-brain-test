// Testing tab — the 50-fact baseline quiz.
//
// What this is: the three trained models on this site (RNN, 12-layer
// transformer, physics transformer) are each asked the same 50 physics
// questions from the facts draft, and each answer is scored PASS or
// FAIL. This is the BEFORE measurement: run it now, train the facts
// in later, run it again, and the difference is what the training
// bought. Nothing on this tab trains anything — it only asks and
// scores.
//
// The scoring rule, stated plainly on the tab: PASS means the model's
// answer contains the expected value — the digits for a number fact,
// the key phrase for a law or definition. The value is always part
// of the expected answer shown, so a perfect answer always passes.
// The check is strict (the exact digits have to appear — "about
// 300 million" does not pass) and it matches whole words, so 19.81
// does not pass a check for 9.81.
//
// One honest limit, also on the tab: the RNN and the transformer
// share one vocabulary — the 10,000 most common English words —
// and their tokenizer drops numbers, so their vocabulary contains
// no digits at all. They cannot pass a check that needs digits, by
// construction. Their baseline score comes only from the phrase
// facts. The physics model uses BPE pieces, so it can write digits.
//
// Same seed every run (1234 + question number), so re-running gives
// the same answers — the quiz measures the models, not the dice.
// The physics model is greedy (always its best guess), so its
// answers are the same every run already.
import * as R from './rnn.js';

const $ = (id) => document.getElementById(id);
const esc = (s) =>
  String(s ?? '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;');

// The 50 questions + expected answers, copied from
// facts-50-draft.md (the draft file itself stays local-only and is
// never pushed). v = the value the answer is checked for, u = a
// second piece that must also appear (the unit, or a second phrase)
// so a swapped value cannot pass — 1.602 coulombs and 1.602 joules
// share digits, and only the unit tells them apart. Every v and u
// is part of the expected answer shown, so a perfect answer
// always passes.
export const FACTS = [
  { q: 'What is the speed of light in a vacuum?', expect: '299792458 meters per second.', v: '299792458', u: 'meter' },
  { q: 'What is the value of the gravitational constant G?', expect: '6.674 times 10 to the power of minus 11 newton square meters per kilogram squared.', v: '6.674', u: 'newton' },
  { q: "What is Planck's constant?", expect: '6.626 times 10 to the power of minus 34 joule seconds.', v: '6.626', u: 'joule' },
  { q: 'What is the reduced Planck constant?', expect: '1.055 times 10 to the power of minus 34 joule seconds.', v: '1.055', u: 'joule' },
  { q: 'What is the elementary charge?', expect: '1.602 times 10 to the power of minus 19 coulombs.', v: '1.602', u: 'coulomb' },
  { q: 'What is the Boltzmann constant?', expect: '1.381 times 10 to the power of minus 23 joules per kelvin.', v: '1.381', u: 'kelvin' },
  { q: "What is Avogadro's number?", expect: '6.022 times 10 to the power of 23 particles per mole.', v: '6.022', u: 'mole' },
  { q: 'What is the mass of an electron?', expect: '9.109 times 10 to the power of minus 31 kilograms.', v: '9.109', u: 'kilogram' },
  { q: 'What is the mass of a proton?', expect: '1.673 times 10 to the power of minus 27 kilograms.', v: '1.673', u: 'kilogram' },
  { q: 'What is the vacuum permittivity?', expect: '8.854 times 10 to the power of minus 12 farads per meter.', v: '8.854', u: 'farad' },
  { q: "What does Newton's first law say?", expect: 'An object at rest stays at rest and an object in motion stays in motion at constant velocity unless a net force acts on it.', v: 'stays at rest', u: 'net force' },
  { q: "What is Newton's second law?", expect: 'Force equals mass times acceleration.', v: 'mass times acceleration', u: null },
  { q: "What is Newton's third law?", expect: 'For every action there is an equal and opposite reaction.', v: 'equal and opposite reaction', u: null },
  { q: 'What is the formula for kinetic energy?', expect: 'One half times mass times velocity squared.', v: 'one half', u: 'velocity squared' },
  { q: 'What is the formula for gravitational potential energy near Earth?', expect: 'Mass times gravitational acceleration times height.', v: 'gravitational acceleration', u: 'height' },
  { q: "What is the acceleration due to gravity near Earth's surface?", expect: '9.81 meters per second squared.', v: '9.81', u: 'meter' },
  { q: 'What is conserved when no external forces act on a closed system?', expect: 'The total momentum stays constant.', v: 'total momentum stays constant', u: null },
  { q: 'What does the conservation of energy say?', expect: 'Energy cannot be created or destroyed, only transformed from one form to another.', v: 'cannot be created or destroyed', u: 'transformed' },
  { q: "What is Newton's law of universal gravitation?", expect: 'G times the first mass times the second mass divided by the square of the distance between them.', v: 'square of the distance', u: 'second mass' },
  { q: "What is Earth's escape velocity?", expect: '11.2 kilometers per second.', v: '11.2', u: 'kilometer' },
  { q: "What is Coulomb's law?", expect: 'The electric force equals k times the first charge times the second charge divided by the square of the distance between them.', v: 'square of the distance', u: 'electric force' },
  { q: "What is Ohm's law?", expect: 'Voltage equals current times resistance.', v: 'voltage equals current times resistance', u: null },
  { q: 'What is the formula for electric power?', expect: 'Current times voltage.', v: 'current times voltage', u: null },
  { q: 'Is electric charge conserved?', expect: 'Yes, the total charge in an isolated system never changes.', v: 'total charge', u: 'never changes' },
  { q: 'How fast do electromagnetic waves travel in a vacuum?', expect: 'At the speed of light.', v: 'speed of light', u: null },
  { q: 'What does a changing magnetic field produce?', expect: 'An electric field.', v: 'electric field', u: null },
  { q: 'What is one volt in terms of energy and charge?', expect: 'One joule of energy per coulomb of charge.', v: 'joule of energy per coulomb', u: null },
  { q: 'What is the magnetic force on a moving charge?', expect: 'Charge times velocity times magnetic field strength, when the motion is perpendicular to the field.', v: 'charge times velocity times magnetic field', u: null },
  { q: 'What is absolute zero?', expect: 'Minus 273.15 degrees Celsius, or zero kelvin.', v: '273.15', u: 'kelvin' },
  { q: 'What is the ideal gas law?', expect: 'Pressure times volume equals number of moles times the gas constant times temperature.', v: 'pressure times volume', u: 'gas constant' },
  { q: 'What is the first law of thermodynamics?', expect: "The change in internal energy equals the heat added minus the work done by the system.", v: 'internal energy', u: 'heat added' },
  { q: 'What is the second law of thermodynamics?', expect: 'The entropy of an isolated system never decreases.', v: 'entropy of an isolated system never decreases', u: null },
  { q: 'What is the specific heat capacity of water?', expect: '4186 joules per kilogram per kelvin.', v: '4186', u: 'kilogram' },
  { q: 'At what temperatures does water freeze and boil at one atmosphere?', expect: 'It freezes at 0 degrees Celsius and boils at 100 degrees Celsius.', v: '100 degrees celsius', u: 'freezes' },
  { q: 'What is one standard atmosphere in pascals?', expect: '101325 pascals.', v: '101325', u: 'pascal' },
  { q: 'How are wave speed, wavelength, and frequency related?', expect: 'Wave speed equals wavelength times frequency.', v: 'wavelength times frequency', u: null },
  { q: 'What is the speed of sound in air at 20 degrees Celsius?', expect: '343 meters per second.', v: '343', u: 'meters per second' },
  { q: "What is Snell's law?", expect: 'The first refractive index times the sine of the incident angle equals the second refractive index times the sine of the refracted angle.', v: 'sine of the incident angle', u: 'sine of the refracted angle' },
  { q: 'What is the refractive index of a material?', expect: 'The speed of light in a vacuum divided by the speed of light in that material.', v: 'divided by the speed of light in that material', u: null },
  { q: "What does the Doppler effect do to a wave's frequency?", expect: 'It shifts the frequency higher when the source approaches and lower when it recedes.', v: 'frequency higher', u: 'lower when it recedes' },
  { q: 'What is the energy of a photon?', expect: "Planck's constant times its frequency.", v: 'planck', u: 'frequency' },
  { q: 'When does the photoelectric effect eject an electron?', expect: "Only when the photon's energy is greater than the metal's work function.", v: 'work function', u: 'photon' },
  { q: 'What is the Heisenberg uncertainty principle?', expect: 'The uncertainty in position times the uncertainty in momentum is at least h-bar divided by two.', v: 'uncertainty in position', u: 'divided by two' },
  { q: 'What is the Bohr radius?', expect: '5.29 times 10 to the power of minus 11 meters.', v: '5.29', u: 'meters' },
  { q: 'What is the ground-state energy of hydrogen?', expect: 'Minus 13.6 electron volts.', v: '13.6', u: 'electron volt' },
  { q: 'How many joules is one electron volt?', expect: '1.602 times 10 to the power of minus 19 joules.', v: '1.602', u: 'joule' },
  { q: "What is Einstein's mass-energy equation?", expect: 'Energy equals mass times the speed of light squared.', v: 'mass times the speed of light squared', u: null },
  { q: 'What is one astronomical unit?', expect: '1.496 times 10 to the power of 11 meters.', v: '1.496', u: 'meters' },
  { q: 'How old is the universe?', expect: 'About 13.8 billion years.', v: '13.8', u: 'billion' },
  { q: 'What is the mass of Earth?', expect: '5.97 times 10 to the power of 24 kilograms.', v: '5.97', u: 'kilograms' }
];

// Split text into lowercase word/number tokens: "6.674" becomes
// ["6", "674"], "h-bar" becomes ["h", "bar"]. Both the answer and
// the value go through the same split, so the comparison is fair.
function normTokens(s) {
  return (s || '')
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, ' ')
    .trim()
    .split(/\s+/)
    .filter(Boolean)
    // Singular/plural must not decide PASS: the expected answers
    // say "meters"/"coulombs"/"kilograms" while the unit checks
    // say "meter"/"coulomb"/"kilogram". Strip one trailing s
    // (but not from words like "mass") on both sides alike.
    .map((t) => (t.length > 3 && t.endsWith('s') && !t.endsWith('ss') ? t.slice(0, -1) : t));
}

// Does the token list contain the needle as a whole run of tokens?
// Whole-token matching, not substring matching: ["19", "81"] does
// not contain ["9", "81"], and ["100", "degrees"] does not contain
// ["0", "degrees"].
function containsSeq(hay, needle) {
  if (!needle.length) return true;
  for (let i = 0; i + needle.length <= hay.length; i++) {
    let ok = true;
    for (let j = 0; j < needle.length; j++) {
      if (hay[i + j] !== needle[j]) {
        ok = false;
        break;
      }
    }
    if (ok) return true;
  }
  return false;
}

export function scoreFact(f, text) {
  const toks = normTokens(text);
  if (!toks.length) return false;
  if (!containsSeq(toks, normTokens(f.v))) return false;
  if (f.u && !containsSeq(toks, normTokens(f.u))) return false;
  return true;
}

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const MODEL_NAMES = { rnn: 'RNN', xf: 'Transformer', phys: 'Physics' };

let T_READY = false;
let getters = null;
let busy = false;
// results[model][i] = null (not run yet) | { text, pass } | { error }
const results = { rnn: [], xf: [], phys: [] };
for (const k of Object.keys(results)) results[k] = FACTS.map(() => null);
// Shared with the Big AI tab so its 50-question score can sit next
// to these baselines when they have been run this session.
export const TEST_RESULTS = results;

function setStatus(text) {
  const el = $('tStatus');
  if (el) el.textContent = text;
}

function setButtons(disabled) {
  for (const id of ['tRunRnn', 'tRunXf', 'tRunPhys', 'tRunAll']) {
    const el = $(id);
    if (el) el.disabled = disabled;
  }
}

function totalsLine() {
  return Object.keys(MODEL_NAMES)
    .map((k) => {
      const done = results[k].filter((r) => r && !r.error);
      if (!done.length) return MODEL_NAMES[k] + ' — not run yet';
      const passed = done.filter((r) => r.pass).length;
      return MODEL_NAMES[k] + ' — ' + passed + '/' + FACTS.length;
    })
    .join(' · ');
}

function renderTotals() {
  const el = $('tTotals');
  if (el) el.textContent = totalsLine();
}

function cellHtml(r) {
  if (!r) return '<span class="t-notrun">— not run yet</span>';
  if (r.error)
    return '<span class="t-fail">Could not run: ' + esc(r.error) + '</span>';
  const answer = r.text ? esc(r.text) : '<i>(the model wrote nothing)</i>';
  const badge = r.pass
    ? '<b class="t-pass">PASS</b>'
    : '<b class="t-fail">FAIL</b>';
  return answer + '<br>' + badge;
}

function renderTable() {
  const body = $('tTableBody');
  if (!body) return;
  body.innerHTML = FACTS.map((f, i) => {
    const looking = f.u ? f.v + ' + ' + f.u : f.v;
    return (
      '<tr><td>' + (i + 1) + '</td><td>' + esc(f.q) + '</td><td>' +
      esc(f.expect) + '</td><td>' + esc(looking) + '</td><td>' +
      cellHtml(results.rnn[i]) + '</td><td>' +
      cellHtml(results.xf[i]) + '</td><td>' +
      cellHtml(results.phys[i]) + '</td></tr>'
    );
  }).join('');
}

// The physics model echoes the question and then continues it, so
// the answer is the text after the question. If the text does not
// start with the question (the decode came back different), the
// whole text is used — no question contains its own answer's
// value, so the score cannot pass on the question alone.
function stripPrompt(text, q) {
  if (!text) return '';
  if (text.startsWith(q)) return text.slice(q.length).trim();
  if (text.toLowerCase().startsWith(q.toLowerCase()))
    return text.slice(q.length).trim();
  return text;
}

// The physics download bar on this tab — same phases as the ask
// box's bar (cached / downloading / downloaded / loading), driven
// by the same onProgress report from the model loader.
function dlProgress(p) {
  const wrap = $('tDlWrap');
  if (!wrap) return;
  const fill = $('tDlFill'),
    dlText = $('tDlText'),
    spinText = $('tDlSpinText');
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
  const wrap = $('tDlWrap');
  if (wrap) wrap.hidden = true;
}

async function runModel(key) {
  const name = MODEL_NAMES[key];
  const status = (s) => setStatus(s);
  if (key === 'rnn') {
    const rnn = getters.getRnn();
    if (!rnn) {
      status('The RNN weights have not landed yet — this Run does nothing until they do.');
      return false;
    }
    for (let i = 0; i < FACTS.length; i++) {
      status('Running the RNN — question ' + (i + 1) + ' of ' + FACTS.length + '…');
      const ids = R.tokenizeWords(FACTS[i].q, rnn.wordToId, 3);
      let text = '';
      if (ids.length) {
        const gen = R.generate(rnn.model, ids, rnn.vocab, {
          maxNew: 24,
          temp: 0.8,
          topK: 40,
          rng: R.mulberry32(1234 + i)
        });
        text = gen.map((g) => g.word).join(' ');
      }
      results.rnn[i] = { text, pass: scoreFact(FACTS[i], text) };
      renderTable();
      renderTotals();
      await sleep(0);
    }
    return true;
  }
  if (key === 'xf') {
    let xf;
    try {
      xf = await getters.ensureTransformer();
    } catch (e) {
      status('The transformer could not run: ' + e.message);
      return false;
    }
    const vocab = getters.getVocab();
    if (!vocab) {
      status('The vocabulary has not loaded yet — this Run does nothing until it does.');
      return false;
    }
    for (let i = 0; i < FACTS.length; i++) {
      status('Running the transformer — question ' + (i + 1) + ' of ' + FACTS.length + '…');
      const ids = R.tokenizeWords(FACTS[i].q, vocab.wordToId, 3);
      let text = '';
      if (ids.length) {
        const gen = xf.mod.generate(xf.model, ids, vocab.vocab, {
          maxNew: 24,
          temp: 0.8,
          topK: 40,
          rng: R.mulberry32(1234 + i)
        });
        text = gen.map((g) => g.word).join(' ');
      }
      results.xf[i] = { text, pass: scoreFact(FACTS[i], text) };
      renderTable();
      renderTotals();
      await sleep(0);
    }
    return true;
  }
  // physics: greedy, 40 pieces, same as the ask box. The download
  // (63.6 MB) starts only when this Run is pressed.
  for (let i = 0; i < FACTS.length; i++) {
    status('Running the physics model — question ' + (i + 1) + ' of ' + FACTS.length + '…');
    let text = '';
    try {
      const full = await getters.askPhysics(FACTS[i].q, 40, dlProgress);
      text = stripPrompt(full, FACTS[i].q);
    } catch (e) {
      hideDl();
      status('The physics model could not answer: ' + e.message);
      return false;
    }
    results.phys[i] = { text, pass: scoreFact(FACTS[i], text) };
    renderTable();
    renderTotals();
    await sleep(0);
  }
  hideDl();
  return true;
}

async function runOne(key) {
  if (busy) return;
  busy = true;
  setButtons(true);
  try {
    const ok = await runModel(key);
    if (ok) {
      const passed = results[key].filter((r) => r && r.pass).length;
      setStatus(MODEL_NAMES[key] + ' done — ' + passed + '/' + FACTS.length + '.');
    }
  } finally {
    busy = false;
    setButtons(false);
  }
}

async function runAll() {
  if (busy) return;
  busy = true;
  setButtons(true);
  try {
    for (const key of ['rnn', 'xf', 'phys']) {
      const ok = await runModel(key);
      if (ok) {
        const passed = results[key].filter((r) => r && r.pass).length;
        setStatus(MODEL_NAMES[key] + ' done — ' + passed + '/' + FACTS.length + '.');
      }
    }
    setStatus('All three done — ' + totalsLine() + '.');
  } finally {
    busy = false;
    setButtons(false);
  }
}

export function initTesting(g) {
  if (T_READY) return;
  T_READY = true;
  getters = g;
  renderTable();
  renderTotals();
  const wire = (id, fn) => {
    const el = $(id);
    if (el) el.addEventListener('click', fn);
  };
  wire('tRunRnn', () => runOne('rnn'));
  wire('tRunXf', () => runOne('xf'));
  wire('tRunPhys', () => runOne('phys'));
  wire('tRunAll', runAll);
}
