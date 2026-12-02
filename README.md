# AI Brain Tests — v4: small model only

A real AI, built in front of you. One scrolling page that shows how a real AI
is made, step by step, then lets you talk to it at the bottom. No big model,
no download of a 500 MB model, no dictionary — one small model with real
weights, trained on Wikipedia.

Live at: https://josephvand-del.github.io/ai-brain-test/

## What it is

- **Step 1 — Words become tokens:** type text and see it split into the
  small model's own word tokens with their real IDs, from its own
  10,004-word vocabulary.
- **Step 2 — Tokens become numbers:** the small model's own embedding table,
  shown three ways — the whole table as a matrix (10,004 rows × 64 columns,
  each row one horizontal stripe of coloured cells, one cell per axis; tap a
  stripe to see the word's whole vector, tap a cell for its exact value), the
  same words as arrows in a rotatable 3D graph (PCA to 3 components, with
  lines joining connecting words), and the angle between any two words with
  the dot-product maths worked out live. Three measures side by side
  (cosine similarity, dot product, Euclidean distance) make the point that
  no single column decides similarity — it emerges from the geometry across
  all columns. The payoff: the king − man + woman ≈ queen analogy drawn as
  vector arithmetic in the 3D graph, with the real cosine to queen shown —
  never staged.
- **Step 3 — The network:** the small model's own layers — embedding,
  recurrent (hidden), output — with real dimensions and weight counts, tap
  a layer for its numbers, and a forward pass with real numbers.
- **Step 3½ — The math behind a node:** sliders for inputs, weights, and a
  bias; every step (input × weight, sum, + bias, sigmoid) computed live from
  the sliders, with the activation curve and the value marked on it.
- **Step 4 — How it learns:** the walkthrough, birth → data → guess → loss
  → weight update → repeat → it works, training advancing as you scroll.
  The main model was pre-trained in a VM (see below); the page also runs a
  fresh tiny copy training live on a small slice of the same Wikipedia text,
  clearly labelled, so you can watch learning happen.
- **Step 5 — How it writes:** next-word prediction from the model's real
  logits — top-5 candidates with real probabilities, one word at a time.
- **Talk to it:** ask the trained model questions and it generates text
  from its weights.

## The model

A word-level RNN language model (predict the next word), written from
scratch in plain JavaScript (`rnn.js`) — no ML library, no imported model.

- Vocabulary: **10,004** words — the 10,000 most common English words
  (google-10000-english list) plus `<pad>`, `<bos>`, `<eos>`, `<unk>`.
- Training data: **2,049,748 tokens** from **6,590 Simple Wikipedia**
  articles (**137,774 sentences**). `<unk>` rate 14.6% of word tokens
  (words outside the top-10k list); 9,454 of the 10,000 words appear in
  the corpus.
- Architecture: embedding dim 64, hidden size 64, tied weights (the
  embedding rows double as the output rows), **658,516 parameters**.
- Training: sampled softmax (true next word + 64 sampled negatives, so a
  full 10,000-way softmax is never needed while training), Adam, learning
  rate 0.005 → 0.0005. **3 epochs, 15,210 steps** (5,070/epoch);
  1,947,260 train tokens, 102,488 validation tokens.
- Training results (real numbers from the run; the full curve is in
  `train-loss.json`): validation loss fell from ~5.29 (step 500) to a best
  of **4.45 (perplexity ~86) at the end of epoch 2** (step 9,000), then
  crept up to 4.66–4.98 in epoch 3 (mild overfitting), so the shipped
  weights are the **epoch-2 checkpoint** — the best validation loss, not
  the final epoch. Training took **~13.1 minutes** in Node (15,210 steps,
  ~1,160 steps/min, batch 16 × 24 tokens). Sampled training loss ended
  ~1.8; the sampled loss is not the true loss (it is computed over 65
  words, not 10,004), so the validation loss above is the honest number.
  Sample generated text (from the shipped epoch-2 weights, seed 99;
  `<pad>`/`<bos>`/`<unk>` never generated — `<unk>` is a training
  placeholder for out-of-vocabulary words, so the model picks its best
  real word instead; see `samples.txt` for the full set):
  - "the sun is a large body of the planet"
  - "the king of the french empire in italy"
  - "water is a large area of the area of the north east"
  - "dogs are often used to make the same way"
  - "the cat sat on the sun and the first time"
  It is a 658k-parameter model trained on 2M tokens — the English is
  real and made of common words, but it repeats itself and the sense is
  shallow. That is the honest capability of this size; it is not a
  big model, and it does not pretend to be.
- How the training method was chosen (the failures are part of the
  record, and they are documented in `rnn.js`): unigram-sampled negatives
  made validation loss RISE; a log-Q correction made it far worse than
  random (12–13); uniform negatives with no correction worked (above);
  uniform negatives plus a constant logit shift also failed (stuck at
  ~7.5). Uniform + no correction is what shipped.

The trained weights ship as `weights.b64` (fp16, base64 inside a text file,
~1.7 MB) and `vocab.json`. The page loads them on first visit; after that
the service worker keeps them on the device (see below).

## Installable app (PWA)

- `manifest.json` — installs to the home screen (display standalone).
- `sw.js` — service worker. On first load it caches the app shell AND the
  trained weights, so after the first visit the app opens from the device
  and does not re-download the AI. The first download happens once, on home
  wifi.
- The cache is versioned (`ai-brain-v4-4` in `sw.js`) — **bump the cache name
  on every release**. When a new version is pushed, the browser fetches the
  new worker, it installs and activates at once (`skipWaiting` +
  `clients.claim`), the old cache is deleted, and the open page is offered
  a reload. Nothing to clear by hand.
- `icon.svg` — the app icon. SVG, not PNG: the GitHub push route only
  accepts UTF-8 text files, so a binary PNG cannot be shipped this way.
  Chrome accepts SVG manifest icons for installation.

## Honesty rules

- No fake numbers, tokens, weights, probabilities, or answers. Every point
  on the plot is a real vector from the real model, reduced by real PCA math.
- The analogy (king − man + woman ≈ queen) is computed from the model's
  actual vectors and shows the real cosine to queen — if it is weak, the
  number says so.
- Anything that is only a sketch is labelled SCHEMATIC.
- If something cannot load, the page says so with the real error — it never
  fakes an answer.
- The training demo really trains (loss falls or it is broken); the chat
  really generates.
- It is a small model (658,516 parameters), so its English will be rough
  and sometimes wrong — that is the point of seeing a real small AI.

## Files

- `index.html` — the whole page (sections in order: tokens → numbers →
  network → node math → training → next-word → chat)
- `app.js` — everything: tokenizer demo, embedding-table visuals (matrix
  heatmap, 3D graph, angle/measures/analogy), layer list, node-math demo,
  live-training demo, next-word prediction, chat, service-worker
  registration
- `rnn.js` — the RNN core (shared by the page and the Node trainer):
  sampled softmax, Adam, fp16+base64 codec
- `styles.css` — mobile-first styling
- `vocab.json` — the 10,004-word vocabulary
- `weights.b64` — the trained weights (fp16, base64)
- `train-loss.json` — the real loss curve from the training run (loss +
  validation loss per epoch, corpus size, epochs)
- `train-loss-opt-A.json`, `train-loss-opt-A-2e3.json`,
  `train-loss-opt-B.json` — the real loss curves from the three
  optimization runs (see the Optimizations view)
- `physics.js`, `optimizations.js` — the Physics Condensed tab and the
  Optimizations view (lazy-loaded when their sidebar tab opens)
- `corpus-stats.json` — the measured physics-corpus counts (46,138
  articles / 112,631,995 tokens)
- `tokenizer.json` — the byte-level BPE tokenizer (vocab 24,576) trained
  on the physics corpus; the Physics Condensed tab tokenizes live with it
- `demo-slice.txt` — the small slice of Wikipedia text the live demo
  trains on (219 sentences, 2,773 words)
- `manifest.json`, `sw.js`, `icon.svg` — the installable-app pieces
- `package.json` — `{"type":"module"}` so Node treats `rnn.js` as ESM

Training scripts (kept in `~/workspace/v4-train/`, not shipped):
`scrape_tokenize.py` (Simple Wikipedia scrape + tokenization),
`train.mjs` (the Node trainer), `extract-slice.py` (the demo slice).

No build step, no server, no API keys. Static files only.

## Run it locally

```sh
python3 -m http.server 8000
# open http://localhost:8000/
```

(A plain `file://` open works for the page itself, but the ES module import
needs a local server. The service worker only runs over http(s), so use the
server to test install/offline behaviour.)

## History

- v1: 3D demo of a full-scan brain vs a routed-scan brain over 120 Wikipedia
  facts.
- v2: added a generation step on top of the same retrieval.
- v3: scrapped the retrieval/dictionary approach entirely — a real model,
  built step by step in front of the user.
- v3.1: fixed the big-model loader (WebGPU probe, WASM fallback, stall
  watchdog). Superseded: the big model was dropped entirely in v4.
- v4: small model only. No imported model, no transformers.js, no WebGPU.
  The small RNN learns the 10,000 most common English words from a Simple
  Wikipedia scrape; every step (tokenizer, vectors, layers, node math,
  training, generation) uses it. Step 2 rebuilt around the geometry:
  unsorted-matrix table, 3D vector graph with connecting lines, angle +
  cosine + dot-product maths, three similarity measures, the king − man +
  woman analogy with real numbers, and the full 10,004 × 64 matrix heatmap.
  Installable as a home-screen app; the trained weights download once and
  live on the device.
- v4.1: fixed the four live-check defects (Step 2 caption now computes live
  cosine/angle; masking moved inside nextProbsFull; Step 5 default prompt
  "the cat sat on the"; 3D labels collision-skipped; word box auto-shows
  once training starts). v4.1.1: service-worker cache name bump.
- v4.2: slide-out sidebar (Main + Second-Layer Clustering + Codebook:
  256 Centers, the last two placeholders for later).
- v4.3: pinch/wheel zoom on the 3D graph and the matrix heatmap.
- v4.4: matrix zoom fixed (fractional row/column bug — clamped to whole
  rows/columns, tap mapping floored, reset clears the selection).
- v4.5: new sidebar tab "−1, 0, 1 Matrix" — the same model with every
  weight in the three big matrices rounded to −1, 0, or +1 (BitNet-style,
  one scale number per matrix), retrained briefly with the
  straight-through estimator from the float model. Full page: how the
  maths changes from multiplication to addition (interactive demo + one
  real dot product from the model), ternary heatmap, ternary 3D graph,
  angle/analogy/similarity on ternary vectors, and generation from the
  ternary weights. Weights ship as 2-bit-packed ternary values
  (weights-ternary.json, ~243 KB vs 1.7 MB float).
- v4.6: new sidebar tab "Physics Condensed" — the next model in the
  making, a ~50M-weight transformer (12 layers, d 512, 8 heads, BPE
  vocab 24,576, context 1024) trained from scratch on physics only.
  Not trained yet: the tab is the plan, the measured corpus
  (46,138 articles / 112,631,995 tokens — astronomy came in much bigger
  than estimated, ~50% of the corpus), the exact parameter arithmetic,
  shape diagrams, and a live demo of the real BPE tokenizer
  (tokenizer.json, verified identical to the Python tokenizer). The ask
  box says plainly it has no trained weights yet, and the weights loader
  handles the missing manifest gracefully. Also new: an "Optimizations"
  view — a negative result, shown honestly (the big-company recipe of
  Xavier/orthogonal init, warmup+cosine, AdamW β₂=0.95, clipping, and
  RMSNorm made the tiny model worse; baseline stays, no optimized
  weights ship; one chart of the four runs on the single consistent
  256-token epoch-end validation series, plus one section per change).
  Training-on-open: the main tab's live learner now starts when the page
  opens, and the ternary tab shows the same live learner's weights
  rounded to −1, 0, +1 while it trains. Small fix: the ternary training
  record no longer lists step 10140 twice.
