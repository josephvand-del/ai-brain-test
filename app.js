// AI Brain Tests — full scan vs routed scan.
// Brain: ~120 real Simple Wikipedia facts in 8 topic clusters (data.json).
// Simple AI: a tiny neural embedding model (Xenova/all-MiniLM-L6-v2) running
// in the browser via transformers.js, with a TF-IDF keyword fallback so the
// demo always works even if the model cannot load.

const DATA_URL = 'data.json';
const TRANSFORMERS_CDN = 'https://cdn.jsdelivr.net/npm/@xenova/transformers@2.17.2/dist/transformers.min.js';
const MODEL_ID = 'Xenova/all-MiniLM-L6-v2';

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
let rendered = { full: false, routed: false };
let lastAnswer = null;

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

// ---------- neural engine ----------
function loadScript(src) {
  return new Promise((resolve, reject) => {
    const s = document.createElement('script');
    s.src = src; s.onload = resolve;
    s.onerror = () => reject(new Error('script failed to load: ' + src));
    document.head.appendChild(s);
  });
}
async function embedTexts(texts) {
  const out = await embedder(texts, { pooling: 'mean', normalize: true });
  return { data: out.data, dim: out.dims[1] };
}
async function initNeural() {
  try {
    setBadge('loading', 'neural router — loading model…');
    await loadScript(TRANSFORMERS_CDN);
    const T = window.transformers;
    if (!T || !T.pipeline) throw new Error('transformers global missing');
    T.env.allowLocalModels = false;
    embedder = await T.pipeline('feature-extraction', MODEL_ID);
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
    status('Neural router ready.');
  } catch (e) {
    console.warn('Neural engine unavailable — using keyword fallback.', e);
    engine = 'keyword';
    setBadge('fallback', 'keyword fallback');
    status('Neural model could not load — keyword fallback is active.');
  }
}
function setBadge(kind, text) {
  const b = $('engineBadge');
  b.textContent = text;
  b.className = 'badge' + (kind === 'neural' ? ' neural' : kind === 'fallback' ? ' fallback' : '');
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

async function computeAnswer(q) {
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
  // Full brain: score every fact.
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
  // Routed brain: score only the picked cluster.
  t = now();
  const cluster = FACTS.map((f, i) => ({ fact: f, score: scoreFact(qVec, i) }))
    .filter((s) => s.fact.topic === picked);
  cluster.sort((a, b) => b.score - a.score);
  const routedMs = now() - t;
  return {
    q, engine, embedMs,
    full: { best: fullScores[0], ms: fullMs, order: FACTS.map((f) => f.id) },
    routed: {
      best: cluster[0], ms: routedMs, routerMs, topic: picked,
      topicScores, order: cluster.map((s) => s.fact.id),
      clusterSize: cluster.length,
    },
  };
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
function resetNodes(scn) {
  if (!scn) return;
  scn.nodes.forEach((rec) => {
    rec.mesh.material.color.copy(rec.base);
    rec.mesh.scale.setScalar(1);
  });
}

function runScan(scn, order, durationMs, highlightId) {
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
function esc(s) {
  return s.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');
}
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
function renderResult(panel, ans) {
  const isFull = panel === 'full';
  const part = isFull ? ans.full : ans.routed;
  const el = isFull ? $('resultFull') : $('resultRouted');
  const scanned = isFull ? FACTS.length : ans.routed.clusterSize;
  el.innerHTML =
    '<h3><a href="' + esc(part.best.fact.url) + '" target="_blank" rel="noopener">' + esc(part.best.fact.title) + '</a></h3>' +
    '<p>' + esc(part.best.fact.text) + '</p>' +
    '<p class="meta">Nodes scanned: <b>' + scanned + ' of ' + FACTS.length + '</b> &nbsp;·&nbsp; ' +
    'Compute: <b>' + part.ms.toFixed(1) + ' ms</b>' +
    (isFull ? '' : ' &nbsp;·&nbsp; Router: <b>' + ans.routed.routerMs.toFixed(1) + ' ms</b>') +
    ' &nbsp;·&nbsp; Match strength: <b>' + part.best.score.toFixed(2) + '</b></p>';
  rendered[panel] = true;
  if (rendered.full && rendered.routed) showAgreement(ans);
}
function showAgreement(ans) {
  const el = $('agreement');
  const same = ans.full.best.fact.id === ans.routed.best.fact.id;
  if (same) {
    el.className = 'agreement show same';
    el.innerHTML = '<b>✓ Both brains picked the same article:</b> ' + esc(ans.full.best.fact.title) +
      '. The routed brain got the same answer while scanning only ' + ans.routed.clusterSize +
      ' of ' + FACTS.length + ' nodes.';
  } else {
    el.className = 'agreement show diff';
    el.innerHTML = '<b>✗ Different answers.</b> The full brain picked <b>' + esc(ans.full.best.fact.title) +
      '</b>, but the routed brain picked <b>' + esc(ans.routed.best.fact.title) +
      '</b> — the router chose <b>' + esc(ans.routed.topic) + '</b>, which skipped the cluster holding the best match. ' +
      'That is the tradeoff: faster and fewer nodes, but it can miss.';
  }
}

// ---------- ask flow ----------
async function onAsk() {
  const q = $('question').value.trim();
  if (!q) { status('Type a question first — or tap an example below.'); $('question').focus(); return; }
  if (asking) return;
  asking = true;
  $('askBtn').disabled = true;
  rendered = { full: false, routed: false };
  $('agreement').className = 'agreement';
  $('agreement').innerHTML = '';
  resetNodes(fullScene);
  resetNodes(routedScene);
  status('Thinking…');
  try {
    const ans = await computeAnswer(q);
    lastAnswer = ans;
    status(ans.engine === 'neural'
      ? 'Question understood in ' + ans.embedMs.toFixed(0) + ' ms (neural router).'
      : 'Keyword fallback engine (neural model not loaded).');
    renderRouter(ans);
    const fullDone = runScan(fullScene, ans.full.order, 3000, ans.full.best.fact.id);
    const routedDone = runScan(routedScene, ans.routed.order, 1100, ans.routed.best.fact.id);
    fullDone.then(() => renderResult('full', ans));
    routedDone.then(() => renderResult('routed', ans));
    await Promise.all([fullDone, routedDone]);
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

async function boot() {
  setBadge('loading', 'keyword fallback — loading…');
  const res = await fetch(DATA_URL);
  if (!res.ok) throw new Error('Could not load data.json (HTTP ' + res.status + ')');
  FACTS = await res.json();
  $('factCount').textContent = FACTS.length + ' articles';
  buildLegend();
  buildExamples();
  buildTfIdf();
  const layout = layoutPositions();
  initScenes(layout);           // async, failure tolerated
  initNeural();                 // async, falls back to keyword
  $('askBtn').addEventListener('click', onAsk);
  $('question').addEventListener('keydown', (e) => { if (e.key === 'Enter') onAsk(); });
  status('Brain loaded: ' + FACTS.length + ' articles. Ask a question!');
}

boot().catch((e) => {
  console.error(e);
  status('Could not start: ' + e.message);
});
