// VARIABLE MAP — the numbers that fix this model's shape.
//   D = 64 — model width: every word and every hidden state is a
//     list of D numbers. Connects the embedding table We (V x D),
//     the positional table Wpe (CTX x D), every attention matrix
//     (D x D) and the MLP (D -> MLP -> D). Change D and every
//     trained weights file stops fitting — retrain from scratch.
//   HEADS = 4 — attention heads per layer. Connects D to DH: each
//     head reads a DH-wide slice of the queries, keys and values.
//   DH = 16 — width of one head (D / HEADS). Connects the
//     attention scale 1/sqrt(DH) to the score dots.
//   CTX = 32 — context window, in words. Connects the positional
//     table (CTX rows) to training: a window never holds more than
//     CTX words, and a word can only attend to the words before it
//     in the same window. Longer windows cost T^2 attention.
//   LAYERS = 12 — transformer blocks stacked on top of each other.
//     Connects the layer count to the depth of the model: layer 1
//     sees raw word neighbours, layer 12 sees the whole sentence
//     through 11 rounds of mixing. The introspection dumps read
//     every layer's attention and hidden states.
//   MLP = 256 — hidden width of the feed-forward block (4 x D).
//     Connects W1 (D x MLP) to W2 (MLP x D); the GELU between
//     them is the only non-linearity besides the attention
//     softmax and the final LayerNorms.
//   NEG = 64 — how many wrong words are sampled per real word
//     while training (sampled softmax, same as rnn.js). Connects
//     the loss to speed: more negatives = a truer loss per step,
//     and slower steps. Uniform negatives, no log-Q correction —
//     the recipe that won for the RNN (see train.mjs).
//   We / Wpe / by — the shared tables: We turns words into
//     numbers AND scores them as next words (tied weights, same
//     as the RNN); Wpe adds "where in the window am I" to each
//     position; by is a per-word offset on the scores.
//   L{l}_ln1g / ln1b / ln2g / ln2b — the two pre-norm LayerNorms
//     of layer l: gains (init 1) and biases (init 0). Pre-norm
//     means the norm sits BEFORE the attention and MLP, and each
//     block adds its output back to the untouched stream
//     (the residual), so gradients flow straight down the stack.
//   L{l}_Wq / bq / Wk / bk / Wv / bv / Wo / bo — the attention
//     matrices of layer l: queries, keys, values and the output
//     projection. A word's query dot a past word's key decides
//     how much it listens to that word.
//   L{l}_W1 / b1 / W2 / b2 — the MLP of layer l: W1 lifts D to
//     MLP, GELU bends it, W2 brings it back to D.
//   lnfg / lnfb — the final LayerNorm before the output scores.
//   g — gradients, same flat key layout as params; zeroGrads
//     builds them, backwardWindow fills them, adamStep applies
//     them (clipped to +-5, same as rnn.js).

// AI Brain Tests v4.9.3 — shared transformer core (small word-level
// language model). No DOM, no imports except the shared helpers
// from rnn.js: usable from Node (the trainer) and the browser (the
// page), so the live-training demo and the pre-trained model are
// literally the same code.
// Architecture: token + learned-position embedding -> 12 x
// pre-norm block (causal multi-head self-attention, GELU MLP 4x)
// -> final LayerNorm -> next-word logits from the TIED embedding
// rows + a per-word bias. Causal mask: a word attends only to
// itself and earlier words (the mask is the loop bound u <= t,
// not a stored matrix). GELU is the tanh approximation
// (Hendrycks & Gimpel 2016): 0.5x(1+tanh(sqrt(2/pi)(x+
// 0.044715x^3)) — exact erf GELU needs Math.erf, which JS
// does not have. Trained with SAMPLED SOFTMAX, exactly like the
// RNN: the true next word + NEG uniform negatives, no log-Q
// correction. Full softmax is only used at generation time and
// for validation. Masking discipline matches rnn.js: <pad>,
// <bos>, <unk> and (before minNew) <eos> logits are set to
// -Infinity BEFORE the softmax, in generate() and
// nextProbsFull(). The weights and probabilities are the
// model's own; the mask only chooses which words may be picked.
import {
  mulberry32,
  tokenizeWords,
  floatToHalfBits,
  halfBitsToFloat,
  b64encode,
  b64decode
} from './rnn.js';
export { mulberry32, tokenizeWords };

export const D = 64; // model width
export const HEADS = 4; // attention heads per layer
export const DH = 16; // head width (D / HEADS)
export const CTX = 32; // context window (tokens)
export const LAYERS = 12; // transformer blocks
export const MLP = 256; // MLP hidden width (4 x D)
export const NEG = 64; // sampled negatives per target word

const GELU_C = 0.7978845608028654; // sqrt(2/pi)
const GELU_A = 0.044715;
const LN_EPS = 1e-5;

// Ordered param keys. serializeParams / deserializeParams walk
// this exact list; change the order and every saved weights
// file breaks.
export function paramKeys(layers) {
  const keys = ['We', 'Wpe'];
  for (let l = 0; l < layers; l++) {
    const p = 'L' + l + '_';
    keys.push(
      p + 'ln1g', p + 'ln1b',
      p + 'Wq', p + 'bq', p + 'Wk', p + 'bk',
      p + 'Wv', p + 'bv', p + 'Wo', p + 'bo',
      p + 'ln2g', p + 'ln2b',
      p + 'W1', p + 'b1', p + 'W2', p + 'b2'
    );
  }
  keys.push('lnfg', 'lnfb', 'by');
  return keys;
}

export function paramCount(V, opts) {
  const o = Object.assign(
    { d: D, heads: HEADS, ctx: CTX, layers: LAYERS, mlp: MLP },
    opts || {}
  );
  const d = o.d, m = o.mlp, L = o.layers;
  const perLayer =
    2 * d + (4 * d * d + 4 * d) + 2 * d +
    (d * m + m + m * d + d);
  return V * d + o.ctx * d + L * perLayer + 2 * d + V;
}

// Params, all Float32Array, row-major [in x out] like rnn.js:
// y[j] = b[j] + sum_i W[i*OUT+j] * x[i].
export function makeTransformer(V, seed, opts) {
  const o = Object.assign(
    { d: D, heads: HEADS, ctx: CTX, layers: LAYERS, mlp: MLP },
    opts || {}
  );
  const d = o.d, h = o.heads, dh = d / h;
  if (d % h !== 0) throw new Error('d must split evenly over heads');
  const m = o.mlp, L = o.layers, ctx = o.ctx;
  const rng = mulberry32(seed);
  const rand = (n, scale) => {
    const a = new Float32Array(n);
    for (let i = 0; i < n; i++) a[i] = (rng() * 2 - 1) * scale;
    return a;
  };
  const params = {};
  params.We = rand(V * d, 1 / Math.sqrt(d));
  params.Wpe = rand(ctx * d, 0.02);
  for (let l = 0; l < L; l++) {
    const p = 'L' + l + '_';
    params[p + 'ln1g'] = new Float32Array(d).fill(1);
    params[p + 'ln1b'] = new Float32Array(d);
    params[p + 'Wq'] = rand(d * d, 1 / Math.sqrt(d));
    params[p + 'bq'] = new Float32Array(d);
    params[p + 'Wk'] = rand(d * d, 1 / Math.sqrt(d));
    params[p + 'bk'] = new Float32Array(d);
    params[p + 'Wv'] = rand(d * d, 1 / Math.sqrt(d));
    params[p + 'bv'] = new Float32Array(d);
    params[p + 'Wo'] = rand(d * d, 1 / Math.sqrt(d));
    params[p + 'bo'] = new Float32Array(d);
    params[p + 'ln2g'] = new Float32Array(d).fill(1);
    params[p + 'ln2b'] = new Float32Array(d);
    params[p + 'W1'] = rand(d * m, 1 / Math.sqrt(d));
    params[p + 'b1'] = new Float32Array(m);
    params[p + 'W2'] = rand(m * d, 1 / Math.sqrt(m));
    params[p + 'b2'] = new Float32Array(d);
  }
  params.lnfg = new Float32Array(d).fill(1);
  params.lnfb = new Float32Array(d);
  params.by = new Float32Array(V);
  const adam = {};
  for (const k of Object.keys(params)) {
    adam[k] = {
      m: new Float32Array(params[k].length),
      v: new Float32Array(params[k].length)
    };
  }
  return {
    params, adam, t: 0, V,
    d, heads: h, dh, ctx, layers: L, mlp: m
  };
}

export function zeroGrads(model) {
  const g = {};
  for (const k of Object.keys(model.params))
    g[k] = new Float32Array(model.params[k].length);
  return g;
}

// y = g .* (x - mean)/sqrt(var + eps) + b, one row at a time.
// mean/inv hold the per-row statistics for the backward pass.
function layernorm(x, g, b, out, mean, inv, T, D) {
  for (let t = 0; t < T; t++) {
    const off = t * D;
    let mu = 0;
    for (let j = 0; j < D; j++) mu += x[off + j];
    mu /= D;
    let vr = 0;
    for (let j = 0; j < D; j++) {
      const c = x[off + j] - mu;
      vr += c * c;
    }
    vr /= D;
    const iv = 1 / Math.sqrt(vr + LN_EPS);
    mean[t] = mu;
    inv[t] = iv;
    for (let j = 0; j < D; j++)
      out[off + j] = g[j] * (x[off + j] - mu) * iv + b[j];
  }
}

// Backward of layernorm: dy -> dx (ACCUMULATED into dx, so a
// caller that already holds a residual gradient keeps it),
// plus grads into g and b.
// dx[j] = inv*(u[j] - mean(u) - xhat[j]*mean(u.*xhat)),
// u = dy .* g, xhat = (x - mean)*inv.
function layernormBackward(
  dy, x, g, mean, inv, dx, dg, db, T, D
) {
  const xhat = new Float32Array(D);
  const u = new Float32Array(D);
  for (let t = 0; t < T; t++) {
    const off = t * D;
    const iv = inv[t];
    for (let j = 0; j < D; j++) {
      xhat[j] = (x[off + j] - mean[t]) * iv;
      u[j] = dy[off + j] * g[j];
    }
    let mu = 0, mux = 0;
    for (let j = 0; j < D; j++) {
      mu += u[j];
      mux += u[j] * xhat[j];
    }
    mu /= D;
    mux /= D;
    for (let j = 0; j < D; j++) {
      dx[off + j] += iv * (u[j] - mu - xhat[j] * mux);
      dg[j] += dy[off + j] * xhat[j];
      db[j] += dy[off + j];
    }
  }
}

// out[t*OUT+j] = b[j] + sum_i W[i*OUT+j] * x[t*IN+i].
// i-outer loop: each input unit broadcasts across its whole
// output row, which keeps both arrays streaming forward.
function proj(x, W, b, out, T, IN, OUT) {
  for (let t = 0; t < T; t++) {
    const xo = t * OUT, xi = t * IN;
    for (let j = 0; j < OUT; j++) out[xo + j] = b[j];
    for (let i = 0; i < IN; i++) {
      const xv = x[xi + i];
      const wr = i * OUT;
      for (let j = 0; j < OUT; j++) out[xo + j] += W[wr + j] * xv;
    }
  }
}

// Causal attention: probs[h*T*T], index (h*T+t)*T+u. Only
// u <= t is ever written — that IS the causal mask, so no
// separate mask array exists. Scores are scaled by 1/sqrt(DH).
function attention(q, k, v, probs, out, T, H, DH, D) {
  const scale = 1 / Math.sqrt(DH);
  for (let h = 0; h < H; h++) {
    for (let t = 0; t < T; t++) {
      const base = (h * T + t) * T;
      let mx = -Infinity;
      for (let u = 0; u <= t; u++) {
        let s = 0;
        const qo = t * D + h * DH, ko = u * D + h * DH;
        for (let d = 0; d < DH; d++) s += q[qo + d] * k[ko + d];
        s *= scale;
        probs[base + u] = s;
        if (s > mx) mx = s;
      }
      let sum = 0;
      for (let u = 0; u <= t; u++) {
        const e = Math.exp(probs[base + u] - mx);
        probs[base + u] = e;
        sum += e;
      }
      for (let u = 0; u <= t; u++) probs[base + u] /= sum;
      const oo = t * D + h * DH;
      for (let d = 0; d < DH; d++) {
        let s = 0;
        for (let u = 0; u <= t; u++)
          s += probs[base + u] * v[u * D + h * DH + d];
        out[oo + d] = s;
      }
    }
  }
}

function gelu(x) {
  const u = GELU_C * (x + GELU_A * x * x * x);
  return 0.5 * x * (1 + Math.tanh(u));
}
function geluGrad(x) {
  const u = GELU_C * (x + GELU_A * x * x * x);
  const th = Math.tanh(u);
  return 0.5 * (1 + th) +
    0.5 * x * (1 - th * th) * GELU_C * (1 + 3 * GELU_A * x * x);
}

// One block: x -> x + attn(ln1(x)) -> + mlp(ln2(.)).
// S is filled with every intermediate the backward pass needs
// (and, for inference, the attention probs and the block input
// / output that forward() returns as attn / hidden).
function blockForward(m, l, x, S) {
  const p = m.params, D = m.d, H = m.heads, DH = m.dh;
  const M = m.mlp, T = x.length / D, pre = 'L' + l + '_';
  const xn = new Float32Array(T * D);
  const mean1 = new Float32Array(T), inv1 = new Float32Array(T);
  layernorm(x, p[pre + 'ln1g'], p[pre + 'ln1b'],
    xn, mean1, inv1, T, D);
  const q = new Float32Array(T * D);
  const k = new Float32Array(T * D);
  const v = new Float32Array(T * D);
  proj(xn, p[pre + 'Wq'], p[pre + 'bq'], q, T, D, D);
  proj(xn, p[pre + 'Wk'], p[pre + 'bk'], k, T, D, D);
  proj(xn, p[pre + 'Wv'], p[pre + 'bv'], v, T, D, D);
  const probs = new Float32Array(H * T * T);
  const attnout = new Float32Array(T * D);
  attention(q, k, v, probs, attnout, T, H, DH, D);
  const a = new Float32Array(T * D);
  proj(attnout, p[pre + 'Wo'], p[pre + 'bo'], a, T, D, D);
  const x1 = new Float32Array(T * D);
  for (let i = 0; i < T * D; i++) x1[i] = x[i] + a[i];
  const yn = new Float32Array(T * D);
  const mean2 = new Float32Array(T), inv2 = new Float32Array(T);
  layernorm(x1, p[pre + 'ln2g'], p[pre + 'ln2b'],
    yn, mean2, inv2, T, D);
  const preAct = new Float32Array(T * M);
  proj(yn, p[pre + 'W1'], p[pre + 'b1'], preAct, T, D, M);
  const post = new Float32Array(T * M);
  for (let i = 0; i < T * M; i++) post[i] = gelu(preAct[i]);
  const f = new Float32Array(T * D);
  proj(post, p[pre + 'W2'], p[pre + 'b2'], f, T, M, D);
  const x2 = new Float32Array(T * D);
  for (let i = 0; i < T * D; i++) x2[i] = x1[i] + f[i];
  S.x = x;
  S.mean1 = mean1; S.inv1 = inv1; S.xn = xn;
  S.q = q; S.k = k; S.v = v; S.probs = probs;
  S.attnout = attnout; S.a = a; S.x1 = x1;
  S.mean2 = mean2; S.inv2 = inv2; S.yn = yn;
  S.pre = preAct; S.post = post; S.f = f; S.out = x2;
  return x2;
}

// Backward of one block: dx2 (grad into the block output) ->
// dx (grad into the block input). Fills the grads for this
// layer's matrices, biases and LayerNorm gains.
function blockBackward(m, l, S, dx2, g) {
  const p = m.params, D = m.d, H = m.heads, DH = m.dh;
  const M = m.mlp, T = dx2.length / D, pre = 'L' + l + '_';
  const gg = g;
  // Hoist every weight/grad array into a local once: a
  // property lookup (built string key + hash) inside the
  // inner loops below costs more than the multiply-add
  // itself, and was 90% of the backward-pass time.
  const pW1 = p[pre + 'W1'], gW1 = gg[pre + 'W1'];
  const gb1 = gg[pre + 'b1'];
  const pW2 = p[pre + 'W2'], gW2 = gg[pre + 'W2'];
  const gb2 = gg[pre + 'b2'];
  const pWo = p[pre + 'Wo'], gWo = gg[pre + 'Wo'];
  const gbo = gg[pre + 'bo'];
  const pWq = p[pre + 'Wq'], gWq = gg[pre + 'Wq'];
  const gbq = gg[pre + 'bq'];
  const pWk = p[pre + 'Wk'], gWk = gg[pre + 'Wk'];
  const gbk = gg[pre + 'bk'];
  const pWv = p[pre + 'Wv'], gWv = gg[pre + 'Wv'];
  const gbv = gg[pre + 'bv'];
  const pln1g = p[pre + 'ln1g'], gln1g = gg[pre + 'ln1g'];
  const gln1b = gg[pre + 'ln1b'];
  const pln2g = p[pre + 'ln2g'], gln2g = gg[pre + 'ln2g'];
  const gln2b = gg[pre + 'ln2b'];
  // MLP: f = post.W2 + b2, post = gelu(pre), pre = yn.W1 + b1.
  const df = dx2;
  const dpost = new Float32Array(T * M);
  for (let t = 0; t < T; t++) {
    const fo = t * D, po = t * M;
    for (let j = 0; j < D; j++) gb2[j] += df[fo + j];
    for (let i = 0; i < M; i++) {
      const pv = S.post[po + i];
      const wr = i * D;
      for (let j = 0; j < D; j++)
        gW2[wr + j] += df[fo + j] * pv;
    }
    for (let i = 0; i < M; i++) {
      let s = 0;
      const wr = i * D;
      for (let j = 0; j < D; j++) s += pW2[wr + j] *
        df[fo + j];
      dpost[po + i] = s;
    }
  }
  const dpre = new Float32Array(T * M);
  for (let i = 0; i < T * M; i++)
    dpre[i] = dpost[i] * geluGrad(S.pre[i]);
  const dyn = new Float32Array(T * D);
  for (let t = 0; t < T; t++) {
    const yo = t * D, po = t * M;
    for (let j = 0; j < M; j++) gb1[j] += dpre[po + j];
    for (let i = 0; i < D; i++) {
      const yv = S.yn[yo + i];
      const wr = i * M;
      for (let j = 0; j < M; j++)
        gW1[wr + j] += dpre[po + j] * yv;
    }
    for (let i = 0; i < D; i++) {
      let s = 0;
      const wr = i * M;
      for (let j = 0; j < M; j++) s += pW1[wr + j] *
        dpre[po + j];
      dyn[yo + i] = s;
    }
  }
  // LN2: x1 -> yn. dx1 = dx2 (residual) + LN2 backward.
  const dx1 = new Float32Array(T * D);
  for (let i = 0; i < T * D; i++) dx1[i] = dx2[i];
  layernormBackward(dyn, S.x1, pln2g, S.mean2, S.inv2,
    dx1, gln2g, gln2b, T, D);
  // Attention output: a = attnout.Wo + bo.
  const da = dx1;
  const dattnout = new Float32Array(T * D);
  for (let t = 0; t < T; t++) {
    const ao = t * D;
    for (let j = 0; j < D; j++) gbo[j] += da[ao + j];
    for (let i = 0; i < D; i++) {
      const av = S.attnout[ao + i];
      const wr = i * D;
      for (let j = 0; j < D; j++)
        gWo[wr + j] += da[ao + j] * av;
    }
    for (let i = 0; i < D; i++) {
      let s = 0;
      const wr = i * D;
      for (let j = 0; j < D; j++) s += pWo[wr + j] *
        da[ao + j];
      dattnout[ao + i] = s;
    }
  }
  // Attention: out[t,h] = sum_u probs[t,u] * v[u,h];
  // probs = softmax(q.k / sqrt(DH)) over u <= t.
  const scale = 1 / Math.sqrt(DH);
  const dq = new Float32Array(T * D);
  const dk = new Float32Array(T * D);
  const dv = new Float32Array(T * D);
  const dprobs = new Float32Array(H * T * T);
  for (let h = 0; h < H; h++) {
    for (let t = 0; t < T; t++) {
      const base = (h * T + t) * T;
      // dp[t,u] = sum_d dattnout[t,h,d] * v[u,h,d]
      // dv[u,h,d] += probs[t,u] * dattnout[t,h,d]
      let dot = 0;
      for (let u = 0; u <= t; u++) {
        let s = 0;
        for (let d = 0; d < DH; d++)
          s += dattnout[t * D + h * DH + d] *
            S.v[u * D + h * DH + d];
        dprobs[base + u] = s;
        dot += S.probs[base + u] * s;
      }
      for (let u = 0; u <= t; u++) {
        const ds = S.probs[base + u] *
          (dprobs[base + u] - dot);
        dprobs[base + u] = ds;
        for (let d = 0; d < DH; d++) {
          dq[t * D + h * DH + d] += ds *
            S.k[u * D + h * DH + d] * scale;
          dk[u * D + h * DH + d] += ds *
            S.q[t * D + h * DH + d] * scale;
          dv[u * D + h * DH + d] += S.probs[base + u] *
            dattnout[t * D + h * DH + d];
        }
      }
    }
  }
  // QKV projections: q/k/v = xn.W + b. Weight grads and bias
  // grads here; dxn (grad into xn) sums the three W^T paths.
  const dxn = new Float32Array(T * D);
  const qkv = [
    [pWq, gWq, gbq, dq], [pWk, gWk, gbk, dk],
    [pWv, gWv, gbv, dv]
  ];
  for (const [pW, gW, gb, dvv] of qkv) {
    for (let t = 0; t < T; t++) {
      const xo = t * D;
      for (let j = 0; j < D; j++) gb[j] += dvv[xo + j];
      for (let i = 0; i < D; i++) {
        const xv = S.xn[xo + i];
        const wr = i * D;
        for (let j = 0; j < D; j++)
          gW[wr + j] += dvv[xo + j] * xv;
      }
      for (let i = 0; i < D; i++) {
        let s = 0;
        for (let j = 0; j < D; j++)
          s += pW[i * D + j] * dvv[xo + j];
        dxn[xo + i] += s;
      }
    }
  }
  // LN1: x -> xn. dx = dx1 (residual) + LN1 backward.
  const dx = new Float32Array(T * D);
  for (let i = 0; i < T * D; i++) dx[i] = dx1[i];
  layernormBackward(dxn, S.x, pln1g, S.mean1, S.inv1,
    dx, gln1g, gln1b, T, D);
  return dx;
}

// Embed + position: x0[t] = We[input[t]] + Wpe[t].
function embedInput(m, inputIds) {
  const p = m.params, D = m.d, T = inputIds.length;
  const x0 = new Float32Array(T * D);
  for (let t = 0; t < T; t++) {
    const eo = inputIds[t] * D, po = t * D;
    for (let j = 0; j < D; j++)
      x0[po + j] = p.We[eo + j] + p.Wpe[po + j];
  }
  return x0;
}

// Full forward through the blocks + final LayerNorm.
// Returns { h, stores, meanF, invF }: h is the final hidden
// state (T x D); stores[l] holds layer l's intermediates.
function runModel(m, inputIds) {
  const p = m.params, D = m.d, T = inputIds.length;
  const stores = [];
  let x = embedInput(m, inputIds);
  for (let l = 0; l < m.layers; l++) {
    const S = {};
    x = blockForward(m, l, x, S);
    stores.push(S);
  }
  const h = new Float32Array(T * D);
  const meanF = new Float32Array(T), invF = new Float32Array(T);
  layernorm(x, p.lnfg, p.lnfb, h, meanF, invF, T, D);
  return { h, stores, meanF, invF, x12: x };
}

// Inference forward. Returns per-layer attention weights and
// per-layer hidden states, plus the last-position logits (or
// all-position logits with opts.allLogits).
//   hidden[l] — block l's INPUT (T x D); hidden[LAYERS] is the
//     final block output, before the final LayerNorm.
//   attn[l] — Float32Array(HEADS*T*T), index (h*T+t)*T+u:
//     how much query word t listens to key word u in layer l.
//   logits — last position only, unless allLogits is set.
export function forward(m, inputIds, opts) {
  const o = Object.assign({ allLogits: false }, opts || {});
  const p = m.params, D = m.d, V = m.V, T = inputIds.length;
  const { h, stores } = runModel(m, inputIds);
  const hidden = stores.map((S) => S.x);
  hidden.push(stores[stores.length - 1].out);
  const attn = stores.map((S) => S.probs);
  let logits;
  const rows = o.allLogits ? T : 1;
  const first = o.allLogits ? 0 : T - 1;
  logits = new Float32Array(rows * V);
  for (let r = 0; r < rows; r++) {
    const t = first + r, ho = t * D, lo = r * V;
    for (let k = 0; k < V; k++) {
      let s = p.by[k];
      const wOff = k * D;
      for (let j = 0; j < D; j++) s += h[ho + j] * p.We[wOff + j];
      logits[lo + k] = s;
    }
  }
  return { hidden, attn, logits, h, T };
}

// One training window. inputIds/targetIds are plain arrays
// (length T <= CTX). sampleNeg(rng) -> a word id drawn from
// the negative-sampling distribution. Returns { loss, steps,
// cache } where steps[t] = { ids, probs } for the sampled
// softmax at step t (needed by backwardWindow).
export function forwardWindow(m, inputIds, targetIds, sampleNeg,
  rng) {
  const p = m.params, D = m.d, T = inputIds.length;
  const { h, stores, meanF, invF, x12 } =
    runModel(m, inputIds);
  const steps = new Array(T);
  let loss = 0;
  for (let t = 0; t < T; t++) {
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
    const ho = t * D;
    for (let k = 0; k < K; k++) {
      const w = ids[k];
      let s = p.by[w];
      const wOff = w * D;
      for (let j = 0; j < D; j++) s += h[ho + j] * p.We[wOff + j];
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
  return {
    loss: loss / T, steps, T,
    cache: { h, stores, meanF, invF, x12 }
  };
}

export function backwardWindow(m, g, inputIds, targetIds, fwd) {
  const p = m.params, D = m.d, T = fwd.T;
  const { h, stores, meanF, invF, x12 } = fwd.cache;
  const K = NEG + 1;
  const gWe = g.We, pWe = p.We, gby = g.by, gWpe = g.Wpe;
  // Output side: sampled-softmax grads into the final hidden
  // state, the output bias, and the embedding rows (tied).
  const dh = new Float32Array(T * D);
  for (let t = 0; t < T; t++) {
    const { ids, probs } = fwd.steps[t];
    const dlogits = new Float32Array(K);
    for (let k = 0; k < K; k++) dlogits[k] = probs[k] / T;
    dlogits[0] -= 1 / T;
    const ho = t * D;
    for (let k = 0; k < K; k++) {
      const w = ids[k], dk = dlogits[k];
      if (dk === 0) continue;
      gby[w] += dk;
      const wOff = w * D;
      for (let j = 0; j < D; j++) {
        gWe[wOff + j] += dk * h[ho + j];
        dh[ho + j] += dk * pWe[wOff + j];
      }
    }
  }
  // Final LayerNorm: h = lnf(x12).
  const dx12 = new Float32Array(T * D);
  layernormBackward(dh, x12, p.lnfg, meanF, invF, dx12,
    g.lnfg, g.lnfb, T, D);
  // Blocks, top to bottom.
  let dx = dx12;
  for (let l = m.layers - 1; l >= 0; l--)
    dx = blockBackward(m, l, stores[l], dx, g);
  // Input side: embedding rows + positional rows.
  for (let t = 0; t < T; t++) {
    const eo = inputIds[t] * D, po = t * D;
    for (let j = 0; j < D; j++) {
      gWe[eo + j] += dx[po + j];
      gWpe[po + j] += dx[po + j];
    }
  }
}

// Adam, same recipe as rnn.js: b1 0.9, b2 0.999, eps 1e-8,
// bias correction, per-element grads clipped to +-5.
export function adamStep(m, g, lr) {
  m.t++;
  const { params: p, adam } = m;
  const b1 = 0.9, b2 = 0.999, eps = 1e-8;
  const bc1 = 1 - Math.pow(b1, m.t);
  const bc2 = 1 - Math.pow(b2, m.t);
  for (const k of Object.keys(p)) {
    const pk = p[k], gk = g[k], mk = adam[k].m, vk = adam[k].v;
    for (let i = 0; i < pk.length; i++) {
      const gi = Math.max(-5, Math.min(5, gk[i]));
      mk[i] = b1 * mk[i] + (1 - b1) * gi;
      vk[i] = b2 * vk[i] + (1 - b2) * gi * gi;
      pk[i] -= (lr * (mk[i] / bc1)) / (Math.sqrt(vk[i] / bc2) + eps);
    }
  }
}

// One training window, end to end: forward + backward + Adam.
// The live learner calls this per window; the Node trainer
// batches BATCH windows per step and averages the grads first
// (see train-transformer.mjs). Returns the sampled loss.
export function trainStep(m, inputIds, targetIds, sampleNeg,
  rng, lr) {
  const g = zeroGrads(m);
  const fwd = forwardWindow(m, inputIds, targetIds, sampleNeg,
    rng);
  backwardWindow(m, g, inputIds, targetIds, fwd);
  adamStep(m, g, lr);
  return fwd.loss;
}

// Full softmax over the whole vocabulary after a prompt
// (generation only). Masks <pad>, <bos>, <unk>, <eos> BEFORE
// the softmax, exactly as rnn.js nextProbsFull does.
export function nextProbsFull(m, promptIds) {
  const p = m.params, D = m.d, V = m.V;
  const ids = promptIds.slice(-m.ctx);
  const { logits, h } = forward(m, ids);
  const probs = new Float32Array(V);
  const lg = new Float32Array(V);
  for (let k = 0; k < V; k++) lg[k] = logits[k];
  lg[0] = -Infinity;
  lg[1] = -Infinity;
  lg[2] = -Infinity;
  lg[3] = -Infinity;
  let mx = -Infinity;
  for (let k = 0; k < V; k++) if (lg[k] > mx) mx = lg[k];
  let sum = 0;
  for (let k = 0; k < V; k++) {
    const e = Math.exp(lg[k] - mx);
    probs[k] = e;
    sum += e;
  }
  for (let k = 0; k < V; k++) probs[k] /= sum;
  const lastH = new Float32Array(D);
  lastH.set(h.subarray((ids.length - 1) * D, ids.length * D));
  return { probs, h: lastH };
}

// Generate words from a prompt: temperature sampling over the
// top-K words. Returns [{id, word, prob}]. Stops at <eos> or
// maxNew words. Same masking discipline as rnn.js generate():
// <pad>, <bos>, <unk> never generated; <eos> not allowed
// before minNew words. No KV cache — each step re-runs the
// last CTX tokens, which is fast enough for a demo and keeps
// the code one forward pass.
export function generate(m, promptIds, inv, opts) {
  const o = Object.assign(
    {
      maxNew: 24, temp: 0.8, topK: 40,
      eos: 2, minNew: 5, rng: Math.random
    },
    opts || {}
  );
  const p = m.params, D = m.d, V = m.V;
  let ctx = promptIds.slice(-m.ctx);
  const out = [];
  for (let n = 0; n < o.maxNew; n++) {
    const { logits } = forward(m, ctx);
    const probs = new Float32Array(V);
    const lg = new Float32Array(V);
    for (let k = 0; k < V; k++) lg[k] = logits[k] / o.temp;
    lg[0] = -Infinity;
    lg[1] = -Infinity;
    lg[3] = -Infinity;
    if (n < o.minNew) lg[o.eos] = -Infinity;
    let mx = -Infinity;
    for (let k = 0; k < V; k++) if (lg[k] > mx) mx = lg[k];
    let sum = 0;
    for (let k = 0; k < V; k++) {
      const e = Math.exp(lg[k] - mx);
      probs[k] = e;
      sum += e;
    }
    for (let k = 0; k < V; k++) probs[k] /= sum;
    const idx = Array.from({ length: V }, (_, i) => i);
    idx.sort((a, b) => probs[b] - probs[a]);
    const top = idx.slice(0, o.topK);
    let s2 = 0;
    for (const i of top) s2 += probs[i];
    let r = o.rng() * s2, pick = top[0];
    for (const i of top) {
      r -= probs[i];
      if (r <= 0) {
        pick = i;
        break;
      }
    }
    if (pick === o.eos) break;
    out.push({ id: pick, word: inv[pick], prob: probs[pick] });
    ctx = [...ctx.slice(-(m.ctx - 1)), pick];
  }
  return out;
}

// ---------- float16 + base64 codec (same format as rnn.js) ----------
// Serialize params in paramKeys() order to float16 base64.
export function serializeParams(m) {
  const p = m.params;
  const keys = paramKeys(m.layers);
  let total = 0;
  for (const k of keys) total += p[k].length;
  const u16 = new Uint16Array(total);
  let o = 0;
  for (const k of keys) {
    const arr = p[k];
    for (let i = 0; i < arr.length; i++) u16[o++] = floatToHalfBits(arr[i]);
  }
  return b64encode(new Uint8Array(u16.buffer));
}
export function deserializeParams(b64, V, opts) {
  const m = makeTransformer(V, 0, opts);
  const u8 = b64decode(b64);
  const u16 = new Uint16Array(
    u8.buffer, u8.byteOffset, Math.floor(u8.byteLength / 2)
  );
  const keys = paramKeys(m.layers);
  let off = 0;
  for (const k of keys) {
    const arr = m.params[k];
    for (let i = 0; i < arr.length; i++)
      arr[i] = halfBitsToFloat(u16[off + i]);
    off += arr.length;
  }
  return m;
}
