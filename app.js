// AI Brain Tests v2 — full scan vs routed scan, now with a thinking step.
// Retrieval: each panel reads the TOP-K facts (K = 3/5/8, default 5) instead
// of just the best one. Generation: a small instruction model
// (onnx-community/Qwen2.5-0.5B-Instruct) running in the browser via
// @huggingface/transformers 3.7.0 writes a NEW answer from the facts it read.
// If the generator has not loaded, panels show the closest fact as a quote,
// clearly labeled. The router/retriever is Xenova/all-MiniLM-L6-v2 with a
// TF-IDF keyword fallback. Everything runs in the browser: no server, no key.

const DATA_URL = 'data.json';
const TRANSFORMERS_URL = 'https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.7.0/+esm';
const EMBED_MODEL = 'Xenova/all-MiniLM-L6-v2';
const GEN_MODEL = 'onnx-community/Qwen2.5-0.5B-Instruct';
const GEN_MAX_TOKENS = 100;
const K_DEFAULT = 5;

const TOPIC_ORDER = ['Animals', 'Space', 'History', 'Science', 'Geography', 'Sports', 'Food', 'Technology'];
const TOPIC_COLORS = {
  Animals: '#66bb6a', Space: '#7e57c2', History: '#ffa726', Science: '#42a5f5',
  Geography: '#26c6da', Sports: '#ec407a', Food: '#ffca28', Technology: '#ef5350',
};

const EXAMPLES = [
  { q: 'Which planet is known as the Red Planet?', topic: 'Space' },
  { q: 'What do giant pandas eat?', topic: 'Animals' },
  { q: 'What ancient civilization built the pyramids?', topic: 'History' },
  { q: 'How do plants make food from sunlight?', topic: 'Science' },
  { q: 'What is the largest ocean on Earth?', topic: 'Geography' },
  { q: 'What sport is played at Wimbledon?', topic: 'Sports' },
  { q: 'Which fruit is yellow and curved?', topic: 'Food' },
  { q: 'What machine can think and learn like a human?', topic: 'Technology' },
  { q: 'What planet has the best resources Earth needs?', topic: 'Space' },
];

const STOP = new Set(('a an the and or of to in on for with is are was were be been it its this that these those as at by from what which who whom how when where why do does did can could will would should i you he she we they them his her their our your my me him us').split(' '));

let FACTS = [];
let engine = 'keyword';          // 'neural' once the embedding model is ready
let embedder = null;
let factEmb = null;              // Float32Array, FACTS.length x EMB_DIM
let EMB_DIM = 0;
let centroids = {};              // topic -> Float32Array (unit length)
let tfidfVecs = [];              // per-fact Map(term -> weight), unit length
let tfidfIdf = new Map();
let THREE = null;
let fullScene = null;
let routedScene = null;
let asking = false;
let lastAnswer = null;
let K = K_DEFAULT;

// --- v2: the thinking model (generator) and the shared loader ---
let T = null;                    // the @huggingface/transformers module
let genModel = null;
let genState = 'loading';        // 'loading' | 'ready' | 'failed'
let genError = '';
let genDevice = '';
let neuralError = '';

// ---------- helpers ----------
const $ = (id) => document.getElementById(id);
const now = () => performance.now();
function status(msg) { $('status').textContent = msg || ''; }
function mulberry32(seed) {
  return function () {
    seed |= 0; seed = (seed + 0x6D2B79F5) | 0;
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
function tokenize(s) {
  return s.toLowerCase().replace(/[^a-z0-9\s]/g, ' ').split(/\s+/).filter((w) => w.length > 1 && !STOP.has(w));
}
function esc(s) {
  return s.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');
}

// ---------- keyword engine (TF-IDF) ----------
function buildTfIdf() {
  const docs = FACTS.map((f) => tokenize(f.title + ' ' + f.text));
  const df = new Map();
  docs.forEach((toks) => {
    new Set(toks).forEach((t) => df.set(t, (df.get(t) || 0) + 1));
  });
  const N = docs.length;
  df.forEach((d, t) => tfidfIdf.set(t, Math.log((N + 1) / (d + 1)) + 1));
  tfidfVecs = docs.map((toks) => {
    const tf = new Map();
    toks.forEach((t) => tf.set(t, (tf.get(t) || 0) + 1));
    const vec = new Map();
    let norm = 0;
    tf.forEach((c, t) => {
      const w = (c / toks.length) * (tfidfIdf.get(t) || 0);
      vec.set(t, w); norm += w * w;
    });
    norm = Math.sqrt(norm) || 1;
    vec.forEach((w, t) => vec.set(t, w / norm));
    return vec;
  });
}
function tfidfVector(q) {
  const toks = tokenize(q);
  const tf = new Map();
  toks.forEach((t) => tf.set(t, (tf.get(t) || 0) + 1));
  const vec = new Map();
  let norm = 0;
  tf.forEach((c, t) => {
    const w = (c / Math.max(toks.length, 1)) * (tfidfIdf.get(t) || 0);
    if (w > 0) { vec.set(t, w); norm += w * w; }
  });
  norm = Math.sqrt(norm) || 1;
  vec.forEach((w, t) => vec.set(t, w / norm));
  return vec;
}
function cosineMaps(a, b) {
  let dot = 0;
  const [small, big] = a.size < b.size ? [a, b] : [b, a];
  small.forEach((w, t) => { const v = big.get(t); if (v) dot += w * v; });
  return dot;
}
function cosineFlat(a, b) {
  let dot = 0;
  for (let i = 0; i < a.length; i++) dot += a[i] * b[i];
  return dot;
}

// ---------- shared model loader (robust: timeout + mirror retry) ----------
function withTimeout(promise, ms, label) {
  let timer = null;
  const timeout = new Promise((_, reject) => {
    timer = setTimeout(() => reject(new Error(label + ' timed out after ' + Math.round(ms / 1000) + 's')), ms);
  });
  return Promise.race([promise, timeout]).finally(() => { if (timer) clearTimeout(timer); });
}
async function loadTransformers() {
  if (T) return T;
  // Dynamic import so a CDN failure can never kill the whole page script:
  // the demo degrades to the keyword engine instead.
  T = await import(TRANSFORMERS_URL);
  if (T.env) { T.env.allowLocalModels = false; T.env.useBrowserCache = true; }
  return T;
}
// Build a pipeline on huggingface.co; on failure retry once via the
// hf-mirror host, then throw the REAL error so the UI can show it.
async function buildPipeline(task, model, options, label, timeoutMs) {
  const Tmod = await loadTransformers();
  const attempt = () => Tmod.pipeline(task, model, options);
  try {
    return await withTimeout(attempt(), timeoutMs, label);
  } catch (e1) {
    console.warn(label + ' failed on huggingface.co — retrying via mirror.', e1);
    try {
      if (Tmod.env && 'remoteHost' in Tmod.env) Tmod.env.remoteHost = 'https://hf-mirror.com';
      return await withTimeout(attempt(), timeoutMs, label);
    } catch (e2) {
      if (Tmod.env && 'remoteHost' in Tmod.env) Tmod.env.remoteHost = 'https://huggingface.co';
      const m1 = (e1 && e1.message) || String(e1);
      const m2 = (e2 && e2.message) || String(e2);
      throw new Error(label + ' failed: ' + m2 + ' (first try: ' + m1 + ')');
    }
  }
}

// ---------- neural engine (router + retriever) ----------
async function embedTexts(texts) {
  const out = await embedder(texts, { pooling: 'mean', normalize: true });
  return { data: out.data, dim: out.dims[1] };
}
async function initNeural() {
  setBadge('loading', 'neural router — loading model…');
  try {
    embedder = await buildPipeline('feature-extraction', EMBED_MODEL, { device: 'wasm', dtype: 'q8' }, 'Embedding model', 60000);
    const texts = FACTS.map((f) => f.title + '. ' + f.text);
    let emb;
    try {
      emb = await embedTexts(texts);
    } catch (e) {
      // Batch failed (memory?) — retry in chunks of 20.
      console.warn('Batched embedding failed, retrying in chunks.', e);
      const chunks = [];
      for (let i = 0; i < texts.length; i += 20) chunks.push(texts.slice(i, i + 20));
      const parts = [];
      let dim = 0;
      for (const c of chunks) { const r = await embedTexts(c); parts.push(r.data); dim = r.dim; }
      const data = new Float32Array(texts.length * dim);
      parts.forEach((p, i) => data.set(p, i * 20 * dim));
      emb = { data, dim };
    }
    factEmb = emb.data; EMB_DIM = emb.dim;
    // Topic centroids = mean of the topic's fact embeddings, re-normalized.
    TOPIC_ORDER.forEach((topic) => {
      const c = new Float32Array(EMB_DIM);
      let n = 0;
      FACTS.forEach((f, i) => {
        if (f.topic !== topic) return;
        for (let d = 0; d < EMB_DIM; d++) c[d] += factEmb[i * EMB_DIM + d];
        n++;
      });
      let norm = 0;
      for (let d = 0; d < EMB_DIM; d++) norm += c[d] * c[d];
      norm = Math.sqrt(norm) || 1;
      for (let d = 0; d < EMB_DIM; d++) c[d] /= norm;
      centroids[topic] = c;
    });
    engine = 'neural';
    setBadge('neural', 'neural router');
    setEngineDetail('engineDetail', '');
    status('Neural router ready.');
  } catch (e) {
    neuralError = (e && e.message) || String(e);
    console.warn('Neural engine unavailable — using keyword fallback.', e);
    engine = 'keyword';
    setBadge('fallback', 'keyword fallback');
    setEngineDetail('engineDetail', 'Router model failed to load: ' + neuralError);
    status('Neural model could not load — keyword fallback is active.');
  }
}

// ---------- thinking model (generator) ----------
async function initGenerator() {
  setGenBadge('loading', 'thinking model — downloading (first run, ~300–500 MB)…');
  try {
    const Tmod = await loadTransformers();
    // WebGPU first (fast) if the browser offers it, otherwise WASM (CPU).
    if (typeof navigator !== 'undefined' && navigator.gpu) {
      try {
        genModel = await buildPipeline('text-generation', GEN_MODEL, { device: 'webgpu', dtype: 'q4f16' }, 'Thinking model (WebGPU)', 180000);
        genDevice = 'WebGPU';
      } catch (eWeb) {
        console.warn('WebGPU path failed, falling back to WASM.', eWeb);
        genModel = await buildPipeline('text-generation', GEN_MODEL, { device: 'wasm', dtype: 'q4' }, 'Thinking model (WASM)', 180000);
        genDevice = 'WASM';
      }
    } else {
      genModel = await buildPipeline('text-generation', GEN_MODEL, { device: 'wasm', dtype: 'q4' }, 'Thinking model (WASM)', 180000);
      genDevice = 'WASM';
    }
    genState = 'ready';
    setGenBadge('ready', 'thinking model ready — Qwen 0.5B (' + genDevice + ')');
    setEngineDetail('genDetail', '');
    status('Thinking model ready (' + genDevice + ').');
  } catch (e) {
    genError = (e && e.message) || String(e);
    genState = 'failed';
    console.warn('Generator unavailable — panels will quote the closest fact.', e);
    setGenBadge('failed', 'thinking model not loaded — quoting closest fact');
    setEngineDetail('genDetail', 'Thinking model failed to load: ' + genError);
    status('Thinking model could not load — panels will quote the closest fact.');
  }
}

function setBadge(kind, text) {
  const b = $('engineBadge');
  b.textContent = text;
  b.className = 'badge' + (kind === 'neural' ? ' neural' : kind === 'fallback' ? ' fallback' : '');
}
function setGenBadge(kind, text) {
  const b = $('genBadge');
  b.textContent = text;
  b.className = 'badge' + (kind === 'ready' ? ' neural' : kind === 'failed' ? ' fallback' : '');
}
function setEngineDetail(id, text) {
  const el = $(id);
  if (el) el.textContent = text || '';
}

// ---------- scoring ----------
function scoreFact(qVec, factIndex) {
  if (engine === 'neural') {
    return cosineFlat(qVec, factEmb.subarray(factIndex * EMB_DIM, (factIndex + 1) * EMB_DIM));
  }
  return cosineMaps(qVec, tfidfVecs[factIndex]);
}
function topicScore(qVec, topic) {
  if (engine === 'neural') {
    return cosineFlat(qVec, centroids[topic]);
  }
  // Keyword: mean of the top-3 fact scores in the topic.
  const scores = [];
  FACTS.forEach((f, i) => { if (f.topic === topic) scores.push(cosineMaps(qVec, tfidfVecs[i])); });
  scores.sort((a, b) => b - a);
  const top = scores.slice(0, 3);
  return top.length ? top.reduce((s, v) => s + v, 0) / top.length : 0;
}

async function computeAnswer(q, k) {
  const t0 = now();
  let qVec, embedMs = 0;
  if (engine === 'neural' && embedder) {
    const t = now();
    const out = await embedder(q, { pooling: 'mean', normalize: true });
    qVec = out.data;
    embedMs = now() - t;
  } else {
    qVec = tfidfVector(q);
  }
  // Full brain: score every fact, keep the top-K.
  let t = now();
  const fullScores = FACTS.map((f, i) => ({ fact: f, score: scoreFact(qVec, i) }));
  fullScores.sort((a, b) => b.score - a.score);
  const fullMs = now() - t;
  // Router: score every topic.
  t = now();
  const topicScores = TOPIC_ORDER.map((topic) => ({ topic, score: topicScore(qVec, topic) }));
  topicScores.sort((a, b) => b.score - a.score);
  const picked = topicScores[0].topic;
  const routerMs = now() - t;
  // Routed brain: score only the picked cluster, keep its top-K.
  t = now();
  const cluster = FACTS.map((f, i) => ({ fact: f, score: scoreFact(qVec, i) }))
    .filter((s) => s.fact.topic === picked);
  cluster.sort((a, b) => b.score - a.score);
  const routedMs = now() - t;
  return {
    q, engine, embedMs, k,
    full: { top: fullScores.slice(0, k), best: fullScores[0], ms: fullMs, order: FACTS.map((f) => f.id) },
    routed: {
      top: cluster.slice(0, k), best: cluster[0], ms: routedMs, routerMs, topic: picked,
      topicScores, order: cluster.map((s) => s.fact.id),
      clusterSize: cluster.length,
    },
  };
}

// ---------- generation: write a new answer from the facts read ----------
function buildMessages(topFacts, q) {
  const factLines = topFacts.map((s, i) => (i + 1) + '. [' + s.fact.title + '] ' + s.fact.text).join('\n');
  return [
    { role: 'system', content: 'You answer questions using ONLY the facts listed below. If the facts do not answer the question, say so in one sentence. If the question is ambiguous, first state the assumption you are answering under in one short sentence, then answer. Keep the answer to 2-3 sentences. Do not add any facts that are not listed.' },
    { role: 'user', content: 'Facts:\n' + factLines + '\n\nQuestion: ' + q + '\n\nAnswer in 2-3 sentences, using only the facts above.' },
  ];
}
function renderPrompt(tokenizer, messages) {
  try {
    if (tokenizer && typeof tokenizer.apply_chat_template === 'function') {
      return tokenizer.apply_chat_template(messages, { tokenize: false, add_generation_prompt: true });
    }
  } catch (e) { console.warn('Chat template failed, using manual Qwen format.', e); }
  return '<|im_start|>system\n' + messages[0].content + '<|im_end|>\n<|im_start|>user\n' + messages[1].content + '<|im_end|>\n<|im_start|>assistant\n';
}
function cleanGenerated(t) {
  let s = (t || '').trim();
  s = s.split('<|im_end|>')[0].split('<|endoftext|>')[0].split('<|im_start|>')[0];
  s = s.replace(/^answer\s*:\s*/i, '');
  s = s.replace(/\s+/g, ' ').trim();
  return s;
}
async function generateAnswer(topFacts, q, onToken) {
  const t0 = now();
  const prompt = renderPrompt(genModel.tokenizer, buildMessages(topFacts, q));
  const opts = {
    max_new_tokens: GEN_MAX_TOKENS,
    temperature: 0.2,
    top_p: 0.9,
    repetition_penalty: 1.1,
    do_sample: true,
    return_full_text: false,
  };
  if (T && T.TextStreamer) {
    try {
      opts.streamer = new T.TextStreamer(genModel.tokenizer, {
        skip_prompt: true,
        skip_special_tokens: true,
        callback_function: (text) => { if (onToken) onToken(text); },
      });
    } catch (e) { console.warn('TextStreamer unavailable, generating without streaming.', e); }
  }
  const out = await genModel(prompt, opts);
  const ms = now() - t0;
  let text = '';
  if (Array.isArray(out) && out[0] && typeof out[0].generated_text === 'string') text = out[0].generated_text;
  else if (typeof out === 'string') text = out;
  return { text: cleanGenerated(text), ms };
}

// ---------- 3D brain ----------
function layoutPositions() {
  const rand = mulberry32(20261201);
  const centers = {};
  const n = TOPIC_ORDER.length, r = 6.0;
  const golden = Math.PI * (3 - Math.sqrt(5));
  TOPIC_ORDER.forEach((topic, i) => {
    const y = 1 - (i / (n - 1)) * 2;
    const rad = Math.sqrt(Math.max(0, 1 - y * y));
    const theta = golden * i;
    centers[topic] = [Math.cos(theta) * rad * r, y * r, Math.sin(theta) * rad * r];
  });
  const pos = new Map();
  FACTS.forEach((f) => {
    const c = centers[f.topic];
    // random direction, radius 0.35..1.5 around the cluster center
    const u = rand() * 2 - 1, phi = rand() * Math.PI * 2;
    const s = Math.sqrt(Math.max(0, 1 - u * u));
    const d = 0.35 + rand() * 1.15;
    pos.set(f.id, [c[0] + s * Math.cos(phi) * d, c[1] + u * d, c[2] + s * Math.sin(phi) * d]);
  });
  return { pos, centers };
}

function createScene(OrbitControls, wrapEl, layout) {
  const wrap = wrapEl;
  const w = wrap.clientWidth || 500, h = wrap.clientHeight || 380;
  const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
  renderer.setSize(w, h, false);
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  wrap.appendChild(renderer.domElement);
  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(55, w / h, 0.1, 100);
  camera.position.set(0, 2.5, 13.5);
  const controls = new OrbitControls(camera, renderer.domElement);
  controls.enableDamping = true;
  controls.dampingFactor = 0.08;
  controls.minDistance = 4;
  controls.maxDistance = 26;

  const geo = new THREE.SphereGeometry(0.085, 10, 10);
  const white = new THREE.Color(0xffffff);
  const nodes = new Map();
  FACTS.forEach((f) => {
    const mat = new THREE.MeshBasicMaterial({ color: new THREE.Color(TOPIC_COLORS[f.topic]) });
    const mesh = new THREE.Mesh(geo, mat);
    const p = layout.pos.get(f.id);
    mesh.position.set(p[0], p[1], p[2]);
    scene.add(mesh);
    nodes.set(f.id, { mesh, base: new THREE.Color(TOPIC_COLORS[f.topic]) });
  });
  // Faint edges: each node to its cluster center.
  const edgePts = [];
  FACTS.forEach((f) => {
    const p = layout.pos.get(f.id), c = layout.centers[f.topic];
    edgePts.push(p[0], p[1], p[2], c[0], c[1], c[2]);
  });
  const edgeGeo = new THREE.BufferGeometry();
  edgeGeo.setAttribute('position', new THREE.Float32BufferAttribute(edgePts, 3));
  scene.add(new THREE.LineSegments(edgeGeo, new THREE.LineBasicMaterial({ color: 0xffffff, transparent: true, opacity: 0.13 })));

  new ResizeObserver(() => {
    const nw = wrap.clientWidth, nh = wrap.clientHeight;
    if (!nw || !nh) return;
    renderer.setSize(nw, nh, false);
    camera.aspect = nw / nh;
    camera.updateProjectionMatrix();
  }).observe(wrap);

  return { scene, camera, renderer, controls, nodes, white };
}

function setNodeGlow(rec, k) {
  rec.mesh.material.color.copy(rec.base).lerp(fullScene.white, k * 0.9);
  rec.mesh.scale.setScalar(1 + 0.7 * k);
}
function setNodeHighlight(rec) {
  rec.mesh.material.color.set(0xffffff);
  rec.mesh.scale.setScalar(2.1);
}
function setNodeRead(rec) {
  // A fact the brain actually read for this question (but not the top pick).
  rec.mesh.material.color.set(0x7fd4ff);
  rec.mesh.scale.setScalar(1.5);
}
function resetNodes(scn) {
  if (!scn) return;
  scn.nodes.forEach((rec) => {
    rec.mesh.material.color.copy(rec.base);
    rec.mesh.scale.setScalar(1);
  });
}

function runScan(scn, order, durationMs, highlightId, readIds) {
  return new Promise((resolve) => {
    if (!scn) { setTimeout(resolve, 250); return; } // no 3D: results still show
    const nodes = scn.nodes;
    const start = now();
    const step = durationMs / Math.max(order.length, 1);
    const tick = (t) => {
      const elapsed = t - start;
      for (let i = 0; i < order.length; i++) {
        const rec = nodes.get(order[i]);
        if (!rec) continue;
        const local = elapsed - i * step;
        if (local >= 0 && local < 350) {
          const k = local < 70 ? local / 70 : 1 - (local - 70) / 280;
          setNodeGlow(rec, Math.max(0, k));
        } else if (local >= 350) {
          setNodeGlow(rec, 0);
        }
      }
      if (elapsed < durationMs + 450) {
        requestAnimationFrame(tick);
      } else {
        if (highlightId) { const rec = nodes.get(highlightId); if (rec) setNodeHighlight(rec); }
        (readIds || []).forEach((id) => {
          if (id === highlightId) return;
          const rec = nodes.get(id);
          if (rec) setNodeRead(rec);
        });
        resolve();
      }
    };
    requestAnimationFrame(tick);
  });
}

function startRenderLoop() {
  const loop = () => {
    requestAnimationFrame(loop);
    [fullScene, routedScene].forEach((scn) => {
      if (scn) { scn.controls.update(); scn.renderer.render(scn.scene, scn.camera); }
    });
  };
  loop();
}

async function initScenes(layout) {
  try {
    THREE = await import('three');
    const { OrbitControls } = await import('three/addons/controls/OrbitControls.js');
    fullScene = createScene(OrbitControls, $('wrapFull'), layout);
    routedScene = createScene(OrbitControls, $('wrapRouted'), layout);
    document.querySelectorAll('.canvas-fallback').forEach((el) => el.remove());
    startRenderLoop();
  } catch (e) {
    console.warn('3D view unavailable — answers will still show.', e);
    document.querySelectorAll('.canvas-fallback').forEach((el) => {
      el.textContent = '3D view could not load (needs WebGL and the Three.js CDN). The answers below still work.';
    });
  }
}

// ---------- results UI ----------
function renderRouter(ans) {
  const r = ans.routed;
  const top = r.topicScores.slice(0, 3);
  const max = Math.max(0.0001, ...top.map((s) => Math.max(0, s.score)));
  $('routerInfo').innerHTML =
    '<p style="margin:0">Router picked: <b>' + esc(r.topic) + '</b> ' +
    '(router took ' + r.routerMs.toFixed(1) + ' ms)</p>' +
    '<div class="scores">' + top.map((s) =>
      '<div class="score-row"><span class="name">' + esc(s.topic) + '</span>' +
      '<span class="bar"><i style="width:' + Math.round((Math.max(0, s.score) / max) * 100) + '%"></i></span>' +
      '<span class="val">' + s.score.toFixed(2) + '</span></div>'
    ).join('') + '</div>';
}
function renderPanelSkeleton(panel, ans) {
  const isFull = panel === 'full';
  const part = isFull ? ans.full : ans.routed;
  const el = $(isFull ? 'resultFull' : 'resultRouted');
  const how = isFull
    ? 'The full brain read the top <b>' + ans.k + '</b> facts across all ' + FACTS.length + ' articles, then wrote a new answer from them.'
    : 'The router picked <b>' + esc(ans.routed.topic) + '</b>. The routed brain read the top <b>' + ans.k + '</b> facts inside that cluster only, then wrote a new answer from them.';
  el.innerHTML =
    '<div class="answer" id="answer' + (isFull ? 'Full' : 'Routed') + '"><p class="placeholder">Thinking…</p></div>' +
    '<p class="how-line">' + how + '</p>' +
    '<div class="read-list"><h4>What it read</h4>' +
    part.top.map((s) =>
      '<div class="read-row"><span class="read-title"><a href="' + esc(s.fact.url) + '" target="_blank" rel="noopener">' + esc(s.fact.title) + '</a></span>' +
      '<span class="read-score">' + s.score.toFixed(2) + '</span></div>'
    ).join('') +
    '</div>' +
    '<p class="meta" id="meta' + (isFull ? 'Full' : 'Routed') + '"></p>';
}
function renderMeta(panel, ans, genMs) {
  const isFull = panel === 'full';
  const part = isFull ? ans.full : ans.routed;
  const scanned = isFull ? FACTS.length : ans.routed.clusterSize;
  const retrieveMs = isFull ? ans.embedMs + part.ms : ans.embedMs + ans.routed.routerMs + part.ms;
  const el = $(isFull ? 'metaFull' : 'metaRouted');
  el.innerHTML = 'Nodes scanned: <b>' + scanned + ' of ' + FACTS.length + '</b> &nbsp;·&nbsp; ' +
    'Retrieve: <b>' + retrieveMs.toFixed(1) + ' ms</b>' +
    (isFull ? '' : ' &nbsp;·&nbsp; Router: <b>' + ans.routed.routerMs.toFixed(1) + ' ms</b>') +
    ' &nbsp;·&nbsp; Write: <b>' + (genMs == null ? '— (quote)' : genMs.toFixed(0) + ' ms') + '</b>' +
    ' &nbsp;·&nbsp; Best match: <b>' + part.best.score.toFixed(2) + '</b>';
}
function renderQuote(panel, ans, note) {
  const isFull = panel === 'full';
  const part = isFull ? ans.full : ans.routed;
  const ansEl = $(isFull ? 'answerFull' : 'answerRouted');
  ansEl.innerHTML =
    '<p class="quote-note">' + esc(note) + '</p>' +
    '<h3><a href="' + esc(part.best.fact.url) + '" target="_blank" rel="noopener">' + esc(part.best.fact.title) + '</a></h3>' +
    '<p>' + esc(part.best.fact.text) + '</p>';
  renderMeta(panel, ans, null);
}
function showAgreement(ans) {
  const el = $('agreement');
  const same = ans.full.best.fact.id === ans.routed.best.fact.id;
  if (same) {
    el.className = 'agreement show same';
    el.innerHTML = '<b>✓ Both brains read the same best fact:</b> ' + esc(ans.full.best.fact.title) +
      '. The routed brain reached the same conclusion from only ' + ans.routed.clusterSize +
      ' of ' + FACTS.length + ' nodes — but the two written answers may still be worded differently, because each was written from its own set of facts.';
  } else {
    el.className = 'agreement show diff';
    el.innerHTML = '<b>✗ Different answers.</b> The full brain’s best fact was <b>' + esc(ans.full.best.fact.title) +
      '</b>, but the routed brain’s was <b>' + esc(ans.routed.best.fact.title) +
      '</b> — the router chose <b>' + esc(ans.routed.topic) + '</b>, which skipped the cluster holding the best match. ' +
      'That is the tradeoff: faster and fewer nodes, but it can miss.';
  }
}

// ---------- ask flow ----------
async function writeAnswer(panel, ans) {
  const isFull = panel === 'full';
  const part = isFull ? ans.full : ans.routed;
  const ansEl = $(isFull ? 'answerFull' : 'answerRouted');
  if (genState !== 'ready' || !genModel) {
    renderQuote(panel, ans, genState === 'failed'
      ? 'Thinking model did not load, so here is the closest fact as a quote instead.'
      : 'Thinking model is still loading, so here is the closest fact as a quote instead.');
    return;
  }
  ansEl.innerHTML = '<p class="writing">Writing an answer from the facts it read…</p>';
  try {
    const { text, ms } = await generateAnswer(part.top, ans.q, (chunk) => {
      let stream = ansEl.querySelector('.stream');
      if (!stream) {
        ansEl.innerHTML = '<p class="answer-text stream"></p>';
        stream = ansEl.querySelector('.stream');
      }
      stream.textContent += chunk;
    });
    if (!text) {
      renderQuote(panel, ans, 'The thinking model returned an empty answer, so here is the closest fact as a quote instead.');
      return;
    }
    ansEl.innerHTML = '<p class="answer-text">' + esc(text) + '</p>';
    renderMeta(panel, ans, ms);
  } catch (e) {
    console.warn('Generation failed for the ' + panel + ' panel.', e);
    renderQuote(panel, ans, 'The thinking model failed while writing (' + ((e && e.message) || e) + '), so here is the closest fact as a quote instead.');
  }
}

async function onAsk() {
  const q = $('question').value.trim();
  if (!q) { status('Type a question first — or tap an example below.'); $('question').focus(); return; }
  if (asking) return;
  asking = true;
  $('askBtn').disabled = true;
  $('agreement').className = 'agreement';
  $('agreement').innerHTML = '';
  resetNodes(fullScene);
  resetNodes(routedScene);
  status('Reading the brain…');
  try {
    const ans = await computeAnswer(q, K);
    lastAnswer = ans;
    status(ans.engine === 'neural'
      ? 'Question understood in ' + ans.embedMs.toFixed(0) + ' ms (neural router).'
      : 'Keyword fallback engine (neural model not loaded).');
    renderRouter(ans);
    renderPanelSkeleton('full', ans);
    renderPanelSkeleton('routed', ans);
    // Scans (animation) and writing run at the same time. Writing is
    // sequential — one thinking model, routed panel first — so the two
    // generations never fight over the same model.
    const fullDone = runScan(fullScene, ans.full.order, 3000, ans.full.best.fact.id, ans.full.top.map((s) => s.fact.id));
    const routedDone = runScan(routedScene, ans.routed.order, 1100, ans.routed.best.fact.id, ans.routed.top.map((s) => s.fact.id));
    const wroteRouted = writeAnswer('routed', ans);
    const wroteFull = wroteRouted.then(() => writeAnswer('full', ans));
    await Promise.all([fullDone, routedDone, wroteFull]);
    showAgreement(ans);
  } catch (e) {
    console.error(e);
    status('Something went wrong: ' + e.message);
  }
  asking = false;
  $('askBtn').disabled = false;
}

// ---------- boot ----------
function buildLegend() {
  $('legend').innerHTML = TOPIC_ORDER.map((t) =>
    '<span><i style="background:' + TOPIC_COLORS[t] + '"></i>' + t + '</span>').join('');
}
function buildExamples() {
  $('examples').innerHTML = '';
  EXAMPLES.forEach((ex) => {
    const b = document.createElement('button');
    b.type = 'button';
    b.textContent = ex.q;
    b.addEventListener('click', () => { $('question').value = ex.q; onAsk(); });
    $('examples').appendChild(b);
  });
}
function buildKControl() {
  const wrap = $('kControl');
  wrap.querySelectorAll('button').forEach((b) => {
    b.addEventListener('click', () => {
      K = parseInt(b.dataset.k, 10) || K_DEFAULT;
      wrap.querySelectorAll('button').forEach((x) => x.classList.toggle('active', x === b));
    });
  });
}

async function boot() {
  setBadge('loading', 'keyword fallback — loading…');
  setGenBadge('loading', 'thinking model — loading…');
  const res = await fetch(DATA_URL);
  if (!res.ok) throw new Error('Could not load data.json (HTTP ' + res.status + ')');
  FACTS = await res.json();
  $('factCount').textContent = FACTS.length + ' articles';
  buildLegend();
  buildExamples();
  buildKControl();
  buildTfIdf();
  const layout = layoutPositions();
  initScenes(layout);           // async, failure tolerated
  initNeural();                 // async, falls back to keyword
  initGenerator();              // async, falls back to quoting
  $('askBtn').addEventListener('click', onAsk);
  $('question').addEventListener('keydown', (e) => { if (e.key === 'Enter') onAsk(); });
  status('Brain loaded: ' + FACTS.length + ' articles. Ask a question!');
}

boot().catch((e) => {
  console.error(e);
  status('Could not start: ' + e.message);
});
