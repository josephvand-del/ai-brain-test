// VARIABLE MAP — the numbers that fix this model's shape.
//   E = 64 — embedding size: every word is a list of E numbers.
//     Connects the embedding table We (V x E) to the hidden state
//     and to the output scores: a word's next-word score is the
//     hidden state dotted with that word's embedding row, so E MUST
//     equal H. Change E alone and makeRnn refuses to build (it
//     throws); change both and every trained weights file stops
//     fitting — retrain from scratch.
//   H = 64 — hidden-state size: the model's memory, H numbers
//     carried from word to word. Connects the word input (Wxh,
//     E x H), the memory loop (Whh, H x H), the bias bh (H), and
//     the output scores. Bigger H remembers more and costs H x H
//     more memory-loop weights.
//   NEG = 64 — how many wrong words are sampled per real word while
//     training (sampled softmax in forwardWindow). Connects the
//     loss to speed: more negatives = a truer loss per step, and
//     slower steps.
//   SEQ_LEN = 24 — training window length, in words. Connects the
//     training batches to the memory: the model only ever sees
//     SEQ_LEN words of context at once. Longer windows cost more
//     per step.
//   We / Wxh / Whh / bh / by — the five weight tables (makeRnn):
//     We turns words into numbers, Wxh feeds words into memory,
//     Whh carries memory forward, bh and by are per-unit and
//     per-word offsets. serializeParams writes them in exactly
//     this order; change the order and every saved weights file
//     breaks.
//   gRms — only when RMSNorm is on (enableRmsNorm): one learned
//     gain per hidden unit. NOT saved by serializeParams — a
//     trainer using it must save gRms separately.

// AI Brain Tests v4 — shared RNN core (small word-level language
// model). No DOM, no imports: usable from Node (the trainer) and the
// browser (the page), so the live-training demo and the pre-trained
// model are literally the same code.
// Architecture: word embedding (V x E) -> tanh Elman RNN (H) ->
// next-word logits from the TIED embedding rows + a per-word bias.
// Weight tying is standard (Press & Wolf 2017) and halves the model:
// the same table that turns a word into numbers also scores it as a
// next word. Trained with SAMPLED SOFTMAX: the true next word + NEG
// sampled alternatives. A full softmax over 10,000 words per token
// would be far too slow to train; sampled softmax is the standard
// shortcut (word2vec / sampled-softmax LMs). Full softmax is only
// used at generation time, one word at a time. The negatives are
// drawn UNIFORMLY (see train.mjs) and NO correction is applied. That
// combination is deliberate, and it took four tries to get here: (1)
// unigram^0.75 negatives, no correction — sampled loss fell (2.56 ->
// 1.80) while the true full-softmax validation loss ROSE (6.24 ->
// 7.31), because frequent words are over-penalised as negatives and
// rare words under-penalised; (2) a log-Q correction (subtract log
// Q(w) from the sampled logits) — worse, validation 12-13, worse than
// random, because Q ranges over four orders of magnitude and 1/Q
// swamps the model's own logits; (3) uniform negatives, no correction
// — the sampled gradient is unbiased in expectation, and validation
// loss FELL to 4.45 (perplexity ~86) at epoch 2; (4) uniform
// negatives + a constant shift log((V-2)/NEG) on the negatives'
// logits, meant to scale the sampled denominator up to the full one —
// it backfired, validation stuck at ~7.5, so it was reverted. Uniform
// + no correction is the winner. forwardWindow takes no correction
// argument. Loss shown during training is the sampled-softmax loss —
// a training signal, not the full cross-entropy. The real test is
// whether it writes sensible English.
export const E = 64; // embedding dimension
export const H = 64; // hidden state size
// Tied weights REQUIRE E === H: the output logit for a word is the
// hidden state dotted with that word's embedding row, so the two must
// be the same length. (An earlier E=32/H=96 build read past the end
// of the embedding table for high word ids — undefined values that
// became NaN.)
// sampled negatives per target word (plus the true word)
export const NEG = 64;
export const SEQ_LEN = 24; // training window length (tokens)

export function mulberry32(seed) {
  return function () {
    seed |= 0;
    seed = (seed + 0x6D2B79F5) | 0;
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export function paramCount(V) {
  return V * E + E * H + H * H + H + V;
}

// Params: We [V x E], Wxh [E x H], Whh [H x H], bh [H], by [V].
// Layouts: We[word*E+i], Wxh[i*H+j], Whh[i*H+j].
export function makeRnn(V, seed) {
  if (E !== H) throw new Error('tied output weights need E === H');
  const rng = mulberry32(seed);
  const rand = (n, scale) => {
    const a = new Float32Array(n);
    for (let i = 0; i < n; i++) a[i] = (rng() * 2 - 1) * scale;
    return a;
  };
  const params = {
    We: rand(V * E, 1 / Math.sqrt(E)),
    Wxh: rand(E * H, 1 / Math.sqrt(E)),
    Whh: rand(H * H, 1 / Math.sqrt(H)),
    bh: new Float32Array(H),
    by: new Float32Array(V)
  };
  const adam = {};
  for (const k of Object.keys(params)) {
    adam[k] = {
      m: new Float32Array(params[k].length),
      v: new Float32Array(params[k].length)
    };
  }
  // rmsnorm is an OPT-IN flag (default OFF). Nothing below changes
  // behaviour while it is off. enableRmsNorm() turns it on for the
  // optimization experiments (train-opt.mjs): RMSNorm on the
  // recurrent pre-activation with a learnable per-unit gain, bias
  // applied AFTER the norm (Ba, Kiros & Hinton 2016,
  // arXiv:1607.06450).
  return { params, adam, t: 0, V, E, H, rmsnorm: false };
}

// Turn on RMSNorm for an rnn built by makeRnn. Adds a learnable gain
// vector gRms (init 1) to params (+ Adam state), so
// zeroGrads/adamStep pick it up automatically. serializeParams does
// NOT include gRms (fixed order We, Wxh, Whh, bh, by) — trainers that
// use RMSNorm must save it separately.
export function enableRmsNorm(rnn) {
  if (rnn.rmsnorm) return;
  rnn.rmsnorm = true;
  rnn.params.gRms = new Float32Array(H).fill(1);
  rnn.adam.gRms = { m: new Float32Array(H), v: new Float32Array(H) };
}

// One Elman step: out = tanh(bh + Wxh·x + Whh·hPrev), where x is the
// embedding row at offset xOff into We. With rmsnorm ON the step is
// out = tanh(gRms .* a/rms(a) + bh) with a = Wxh·x + Whh·hPrev (no
// bias inside the norm). Flag-gated: with the flag off the arithmetic
// is identical to the inline loops it replaces (same accumulation
// order).
export function rnnStep(rnn, xOff, hPrev, out) {
  const { params: p, H, E } = rnn;
  if (rnn.rmsnorm) {
    const a = new Float32Array(H);
    for (let j = 0; j < H; j++) {
      let s = 0;
      for (let i = 0; i < E; i++)
        s += p.Wxh[i * H + j] * p.We[xOff + i];
      for (let i = 0; i < H; i++) s += p.Whh[i * H + j] * hPrev[i];
      a[j] = s;
    }
    let ss = 0;
    for (let j = 0; j < H; j++) ss += a[j] * a[j];
    const rms = Math.sqrt(ss / H + 1e-8);
    for (let j = 0; j < H; j++)
      out[j] = Math.tanh(p.gRms[j] * (a[j] / rms) + p.bh[j]);
  } else {
    for (let j = 0; j < H; j++) {
      let s = p.bh[j];
      for (let i = 0; i < E; i++)
        s += p.Wxh[i * H + j] * p.We[xOff + i];
      for (let i = 0; i < H; i++) s += p.Whh[i * H + j] * hPrev[i];
      out[j] = Math.tanh(s);
    }
  }
}

export function zeroGrads(rnn) {
  const g = {};
  for (const k of Object.keys(rnn.params))
    g[k] = new Float32Array(rnn.params[k].length);
  return g;
}

// One training window. inputIds/targetIds are plain arrays (length
// T). sampleNeg(rng) -> a word id drawn from the negative-sampling
// distribution. Returns { hs, steps, loss, T } where steps[t] = {
// ids, probs } for the sampled softmax at step t (needed by
// backwardWindow).
export function forwardWindow(
  rnn,
  inputIds,
  targetIds,
  sampleNeg,
  rng
) {
  const { params: p, H, V, E } = rnn;
  const T = inputIds.length;
  const hs = new Float32Array((T + 1) * H);
  const steps = new Array(T);
  // RMSNorm bookkeeping (allocated only when the flag is on):
  // per-step rms and normalised pre-activation, needed by
  // backwardWindow.
  const fwdRms = rnn.rmsnorm ? new Float32Array(T) : null;
  const fwdAHat = rnn.rmsnorm ? new Float32Array(T * H) : null;
  let loss = 0;
  for (let t = 0; t < T; t++) {
    const eOff = inputIds[t] * E,
      hPrev = t * H,
      hCur = (t + 1) * H;
    if (rnn.rmsnorm) {
      // Pre-activation WITHOUT the bias, then h = tanh(g .* a/rms +
      // bh).
      const a = new Float32Array(H);
      for (let j = 0; j < H; j++) {
        let s = 0;
        for (let i = 0; i < E; i++)
          s += p.Wxh[i * H + j] * p.We[eOff + i];
        for (let i = 0; i < H; i++)
          s += p.Whh[i * H + j] * hs[hPrev + i];
        a[j] = s;
      }
      let ss = 0;
      for (let j = 0; j < H; j++) ss += a[j] * a[j];
      const rms = Math.sqrt(ss / H + 1e-8);
      fwdRms[t] = rms;
      for (let j = 0; j < H; j++) {
        const ah = a[j] / rms;
        fwdAHat[t * H + j] = ah;
        hs[hCur + j] = Math.tanh(p.gRms[j] * ah + p.bh[j]);
      }
    } else {
      for (let j = 0; j < H; j++) {
        let s = p.bh[j];
        for (let i = 0; i < E; i++)
          s += p.Wxh[i * H + j] * p.We[eOff + i];
        for (let i = 0; i < H; i++)
          s += p.Whh[i * H + j] * hs[hPrev + i];
        hs[hCur + j] = Math.tanh(s);
      }
    }
    // Sampled softmax: true word first, then NEG negatives (never the
    // true word).
    const K = NEG + 1;
    const ids = new Int32Array(K);
    ids[0] = targetIds[t];
    for (let k = 1; k < K; k++) {
      let w = sampleNeg(rng);
      let tries = 0;
      while (w === targetIds[t] && tries < 3) {
        w = sampleNeg(rng);
        tries++;
      }
      ids[k] = w;
    }
    const probs = new Float32Array(K);
    let mx = -Infinity;
    const logits = new Float32Array(K);
    for (let k = 0; k < K; k++) {
      const w = ids[k];
      let s = p.by[w];
      const wOff = w * E;
      for (let j = 0; j < H; j++) s += hs[hCur + j] * p.We[wOff + j];
      logits[k] = s;
      if (s > mx) mx = s;
    }
    let sum = 0;
    for (let k = 0; k < K; k++) {
      const e = Math.exp(logits[k] - mx);
      probs[k] = e;
      sum += e;
    }
    for (let k = 0; k < K; k++) probs[k] /= sum;
    loss -= Math.log(Math.max(1e-12, probs[0]));
    steps[t] = { ids, probs };
  }
  return { hs, steps, loss: loss / T, T, rms: fwdRms, aHat: fwdAHat };
}

export function backwardWindow(rnn, g, inputIds, targetIds, fwd) {
  const { params: p, H, V, E } = rnn;
  const { hs, steps, T } = fwd;
  const dhNext = new Float32Array(H);
  const K = NEG + 1;
  for (let t = T - 1; t >= 0; t--) {
    const hCur = (t + 1) * H,
      hPrev = t * H;
    const { ids, probs } = steps[t];
    // dlogits for the sampled set (mean loss over T).
    const dlogits = new Float32Array(K);
    for (let k = 0; k < K; k++) dlogits[k] = probs[k] / T;
    dlogits[0] -= 1 / T;
    // Output side: grads for by and for the embedding rows (tied
    // weights), and the gradient flowing back into the hidden state.
    const dh = new Float32Array(H);
    for (let j = 0; j < H; j++) dh[j] = dhNext[j];
    for (let k = 0; k < K; k++) {
      const w = ids[k],
        dk = dlogits[k];
      if (dk === 0) continue;
      g.by[w] += dk;
      const wOff = w * E;
      for (let j = 0; j < H; j++) {
        g.We[wOff + j] += dk * hs[hCur + j];
        dh[j] += dk * p.We[wOff + j];
      }
    }
    // Backprop through tanh.
    const dt = new Float32Array(H);
    for (let j = 0; j < H; j++) {
      dt[j] = dh[j] * (1 - hs[hCur + j] * hs[hCur + j]);
      g.bh[j] += dt[j];
    }
    // RMSNorm backward (opt-in only). y = g .* aHat + bh, aHat =
    // a/rms. dPre replaces dt for the matrix grads below; when the
    // flag is off dPre IS dt, so the code below is identical to
    // before.
    // d(aHat)/da: da = (dY - aHat * mean(dY .* aHat)) / rms, dY = dt
    // .* g.
    let dPre = dt;
    if (rnn.rmsnorm) {
      const rms = fwd.rms[t];
      const da = new Float32Array(H);
      let dot = 0;
      for (let j = 0; j < H; j++)
        dot += dt[j] * p.gRms[j] * fwd.aHat[t * H + j];
      dot /= H;
      for (let j = 0; j < H; j++) {
        g.gRms[j] += dt[j] * fwd.aHat[t * H + j];
        da[j] = (dt[j] * p.gRms[j] - fwd.aHat[t * H + j] * dot) / rms;
      }
      dPre = da;
    }
    // Input side: grads for Wxh, Whh, and the input word's embedding
    // row.
    const eOff = inputIds[t] * E;
    for (let i = 0; i < E; i++) {
      const xi = p.We[eOff + i];
      for (let j = 0; j < H; j++) g.Wxh[i * H + j] += dPre[j] * xi;
    }
    for (let i = 0; i < H; i++) {
      const hp = hs[hPrev + i];
      for (let j = 0; j < H; j++) g.Whh[i * H + j] += dPre[j] * hp;
    }
    for (let i = 0; i < E; i++) {
      let s = 0;
      for (let j = 0; j < H; j++) s += p.Wxh[i * H + j] * dPre[j];
      g.We[eOff + i] += s;
    }
    for (let i = 0; i < H; i++) {
      let s = 0;
      for (let j = 0; j < H; j++) s += p.Whh[i * H + j] * dPre[j];
      dhNext[i] = s;
    }
  }
}

export function adamStep(rnn, g, lr) {
  rnn.t++;
  const { params: p, adam } = rnn;
  const b1 = 0.9,
    b2 = 0.999,
    eps = 1e-8;
  const bc1 = 1 - Math.pow(b1, rnn.t),
    bc2 = 1 - Math.pow(b2, rnn.t);
  for (const k of Object.keys(p)) {
    const pk = p[k],
      gk = g[k],
      mk = adam[k].m,
      vk = adam[k].v;
    for (let i = 0; i < pk.length; i++) {
      const gi = Math.max(-5, Math.min(5, gk[i]));
      mk[i] = b1 * mk[i] + (1 - b1) * gi;
      vk[i] = b2 * vk[i] + (1 - b2) * gi * gi;
      pk[i] -= (lr * (mk[i] / bc1)) / (Math.sqrt(vk[i] / bc2) + eps);
    }
  }
}

// Full softmax over the whole vocabulary after a prompt (generation
// only).
export function nextProbsFull(rnn, promptIds) {
  const { params: p, H, V, E } = rnn;
  let h = new Float32Array(H);
  for (const id of promptIds) {
    const hn = new Float32Array(H);
    rnnStep(rnn, id * E, h, hn);
    h = hn;
  }
  const probs = new Float32Array(V);
  let mx = -Infinity;
  const logits = new Float32Array(V);
  for (let k = 0; k < V; k++) {
    let s = p.by[k];
    const wOff = k * E;
    for (let j = 0; j < H; j++) s += h[j] * p.We[wOff + j];
    logits[k] = s;
    if (s > mx) mx = s;
  }
  // Mask BEFORE the softmax, exactly as generate() does: <pad>, <bos>
  // and <unk> are never generated, and <eos> is not a word — it is
  // not allowed as the first word after a prompt (generate masks it
  // before minNew). Without this, the top guesses are dominated by
  // <bos> (34% after "The capital of France is") and the display
  // shows tokens, not words.
  logits[0] = -Infinity;
  logits[1] = -Infinity;
  logits[2] = -Infinity;
  logits[3] = -Infinity;
  mx = -Infinity;
  for (let k = 0; k < V; k++) if (logits[k] > mx) mx = logits[k];
  let sum = 0;
  for (let k = 0; k < V; k++) {
    const e = Math.exp(logits[k] - mx);
    probs[k] = e;
    sum += e;
  }
  for (let k = 0; k < V; k++) probs[k] /= sum;
  return { probs, h };
}

// Generate words from a prompt: temperature sampling over the top-K
// words. Returns [{id, word, prob}]. Stops at <eos> or maxNew words.
// Decoding guard (standard practice, like min-length in real LLM
// serving): <pad> and <bos> are never generated, and <eos> is not
// allowed before
// minNew words — otherwise a tiny model that has only learned
// "sentences end often" stops after one word. The probabilities
// themselves are real; this only chooses which words may be picked.
export function generate(rnn, promptIds, inv, opts) {
  const o = Object.assign(
    {
      maxNew: 24,
      temp: 0.8,
      topK: 40,
      eos: 2,
      minNew: 5,
      rng: Math.random
    },
    opts || {}
  );
  const { params: p, H, V, E } = rnn;
  let h = new Float32Array(H);
  const feed = (id) => {
    const hn = new Float32Array(H);
    rnnStep(rnn, id * E, h, hn);
    h = hn;
  };
  const stepProbs = (n) => {
    const probs = new Float32Array(V);
    const logits = new Float32Array(V);
    for (let k = 0; k < V; k++) {
      let s = p.by[k];
      const wOff = k * E;
      for (let j = 0; j < H; j++) s += h[j] * p.We[wOff + j];
      logits[k] = s / o.temp;
    }
    // Mask BEFORE the softmax, not after: <pad> and <bos> are never
    // generated, and <eos> is not allowed before minNew words.
    // Masking after the softmax (setting probs to 0) is broken at low
    // temperature: the softmax is so sharp that every other
    // probability underflows to exactly 0, so if the argmax was a
    // masked token the sort falls back to index 0 and greedy
    // generates <pad> forever. Masking the logits makes the masked
    // tokens impossible to pick, at any temperature. <unk> (id 3) is
    // also masked: it is a TRAINING placeholder for "a word outside
    // the 10,000", not a word — the model predicts it often (it is
    // 14.6% of training tokens and the catch-all for every
    // out-of-vocabulary word) but emitting it is not sensible
    // English, so the model picks its best REAL word instead. This is
    // a decoding choice, disclosed on the page and in the README; the
    // weights and probabilities are the model's own.
    logits[0] = -Infinity;
    logits[1] = -Infinity;
    logits[3] = -Infinity;
    if (n < o.minNew) logits[o.eos] = -Infinity;
    let mx = -Infinity;
    for (let k = 0; k < V; k++) if (logits[k] > mx) mx = logits[k];
    let sum = 0;
    for (let k = 0; k < V; k++) {
      const e = Math.exp(logits[k] - mx);
      probs[k] = e;
      sum += e;
    }
    for (let k = 0; k < V; k++) probs[k] /= sum;
    return probs;
  };
  for (const id of promptIds) feed(id);
  const out = [];
  for (let n = 0; n < o.maxNew; n++) {
    const probs = stepProbs(n);
    // Top-K: find the Kth-largest probability without a full sort.
    const idx = Array.from({ length: V }, (_, i) => i);
    idx.sort((a, b) => probs[b] - probs[a]);
    const top = idx.slice(0, o.topK);
    let sum = 0;
    for (const i of top) sum += probs[i];
    let r = o.rng() * sum,
      pick = top[0];
    for (const i of top) {
      r -= probs[i];
      if (r <= 0) {
        pick = i;
        break;
      }
    }
    if (pick === o.eos) break;
    out.push({ id: pick, word: inv[pick], prob: probs[pick] });
    feed(pick);
  }
  return out;
}

// ---------- tokenization (shared by trainer, page, and the corpus
// scrape) ----------
// Lowercase, split into sentences on [. ! ?] and newlines, words are
// /[a-z]+(?:'[a-z]+)?/ — numbers and punctuation are dropped. Words
// not in the 10,000-word list become <unk>. Each sentence: <bos>
// words <eos>.
export function tokenizeWords(text, wordToId, unkId) {
  const words =
    String(text)
      .toLowerCase()
      .match(/[a-z]+(?:'[a-z]+)?/g) || [];
  return words.map((w) =>
    wordToId.has(w) ? wordToId.get(w) : unkId
  );
}
export function tokenizeSentences(
  text,
  wordToId,
  bosId,
  eosId,
  unkId
) {
  const out = [];
  for (const sent of String(text)
    .toLowerCase()
    .split(/[.!?\n]+/)) {
    const ids = tokenizeWords(sent, wordToId, unkId);
    if (ids.length < 3) continue;
    out.push([bosId, ...ids, eosId]);
  }
  return out;
}

// ---------- negative sampling: unigram^0.75 table (word2vec style)
// ----------
export function buildNegTable(freq, tableSize) {
  const size = tableSize || 100000;
  const V = freq.length;
  const pow = new Float64Array(V);
  let total = 0;
  for (let i = 0; i < V; i++) {
    pow[i] = Math.pow(freq[i] || 0, 0.75);
    total += pow[i];
  }
  const table = new Int32Array(size);
  let w = 0,
    acc = 0;
  for (let i = 0; i < size; i++) {
    const target = (i / size) * total;
    while (w < V - 1 && acc + pow[w] < target) {
      acc += pow[w];
      w++;
    }
    table[i] = w;
  }
  return table;
}
export function sampleNegTable(rng, table) {
  return table[(rng() * table.length) | 0];
}

// ---------- float16 + base64 codec (for shipping trained weights as
// text) ----------
export function floatToHalfBits(f) {
  const f32 = new Float32Array(1);
  f32[0] = f;
  const u32 = new Uint32Array(f32.buffer)[0];
  const sign = (u32 >> 16) & 0x8000;
  const exp = ((u32 >> 23) & 0xff) - 112;
  const mant = u32 & 0x7fffff;
  if (exp <= 0) return sign; // underflow -> signed zero
  if (exp >= 31) return sign | 0x7c00; // overflow -> inf
  return sign | (exp << 10) | (mant >> 13);
}
export function halfBitsToFloat(bits) {
  const sign = bits & 0x8000 ? -1 : 1;
  const exp = (bits >> 10) & 0x1f;
  const mant = bits & 0x3ff;
  if (exp === 0) return sign * mant * Math.pow(2, -24);
  if (exp === 31) return mant === 0 ? sign * Infinity : NaN;
  return sign * (1 + mant / 1024) * Math.pow(2, exp - 15);
}
const B64 =
  'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/';
export function b64encode(u8) {
  let out = '';
  for (let i = 0; i < u8.length; i += 3) {
    const a = u8[i],
      b = i + 1 < u8.length ? u8[i + 1] : 0,
      c = i + 2 < u8.length ? u8[i + 2] : 0;
    out +=
      B64[a >> 2] +
      B64[((a & 3) << 4) | (b >> 4)] +
      (i + 1 < u8.length ? B64[((b & 15) << 2) | (c >> 6)] : '=') +
      (i + 2 < u8.length ? B64[c & 63] : '=');
  }
  return out;
}
export function b64decode(str) {
  const clean = String(str).replace(/[^A-Za-z0-9+/=]/g, '');
  const out = [];
  for (let i = 0; i < clean.length; i += 4) {
    const a = B64.indexOf(clean[i]),
      b = B64.indexOf(clean[i + 1]);
    const c = clean[i + 2] === '=' ? 0 : B64.indexOf(clean[i + 2]);
    const d = clean[i + 3] === '=' ? 0 : B64.indexOf(clean[i + 3]);
    out.push((a << 2) | (b >> 4));
    if (clean[i + 2] !== '=') out.push(((b & 15) << 4) | (c >> 2));
    if (clean[i + 3] !== '=') out.push(((c & 3) << 6) | d);
  }
  return new Uint8Array(out);
}

// Serialize params (fixed order We, Wxh, Whh, bh, by) to float16
// base64.
export function serializeParams(rnn) {
  const p = rnn.params;
  const total =
    p.We.length +
    p.Wxh.length +
    p.Whh.length +
    p.bh.length +
    p.by.length;
  const u16 = new Uint16Array(total);
  let o = 0;
  for (const k of ['We', 'Wxh', 'Whh', 'bh', 'by']) {
    const arr = p[k];
    for (let i = 0; i < arr.length; i++)
      u16[o++] = floatToHalfBits(arr[i]);
  }
  return b64encode(new Uint8Array(u16.buffer));
}
export function deserializeParams(b64, V) {
  const u8 = b64decode(b64);
  const u16 = new Uint16Array(
    u8.buffer,
    u8.byteOffset,
    Math.floor(u8.byteLength / 2)
  );
  const take = (n, off) => {
    const a = new Float32Array(n);
    for (let i = 0; i < n; i++) a[i] = halfBitsToFloat(u16[off + i]);
    return { a, off: off + n };
  };
  let off = 0,
    r;
  r = take(V * E, off);
  const We = r.a;
  off = r.off;
  r = take(E * H, off);
  const Wxh = r.a;
  off = r.off;
  r = take(H * H, off);
  const Whh = r.a;
  off = r.off;
  r = take(H, off);
  const bh = r.a;
  off = r.off;
  r = take(V, off);
  const by = r.a;
  off = r.off;
  return { We, Wxh, Whh, bh, by };
}
