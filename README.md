# AI Brain Tests — v3

A real AI, built in front of you. One scrolling page that shows how a real AI
is made, step by step, then lets you talk to it at the bottom.

Live at: https://josephvand-del.github.io/ai-brain-test/

## What it is

- **Step 1 — Words become tokens:** type text and see it split into the
  model's real tokens with their real IDs, using the real tokenizer.
- **Step 2 — Tokens become numbers:** a real 896-number embedding vector for a
  word, read out of the model's actual embedding table, plus a real 2D plot
  (PCA, implemented in plain JS) of 20 words' real vectors, with cosine
  similarity numbers between word pairs.
- **Step 3 — The network:** the real Qwen2.5-0.5B-Instruct config — 24 layers,
  hidden size 896, 14 attention heads, 151,936-token vocabulary, ~494M
  parameters. Tap any layer for its real numbers.
- **Step 3½ — The math behind a node:** sliders for inputs, weights, and a
  bias; every step (input × weight, sum, + bias, sigmoid) computed live from
  the sliders, with the activation curve and the value marked on it.
- **Step 4 — How it learns:** a real tiny network (a word-level RNN, ~29,000
  weights) trained live in the browser with hand-written forward pass,
  backprop through time, and Adam updates. Its job is a mini version of the
  Wikipedia brain, but real: it learns 119 simple facts (question → answer)
  and answers questions from its weights — no lookup, no retrieval. The page
  walks it through its whole life as you scroll: birth (random weights, a
  nonsense first answer) → data (the facts, fed in live) → guess → loss →
  weight update → repeat (loss falling, check questions answered right) → it
  works (ask it yourself).
- **Step 5 — How it writes:** next-word prediction from the model's real
  logits — top-5 candidates with real probabilities, one word at a time.
- **Talk to it:** a chat with the real model, streaming tokens from its own
  weights.

## The model

`onnx-community/Qwen2.5-0.5B-Instruct` via `@huggingface/transformers@3.7.0`,
loaded in the browser. The loader first asks the device for a real WebGPU
adapter — if there is one, WebGPU (q4f16, ~460 MB); otherwise straight to
WASM CPU (q4, ~750 MB), with no fixed download timeout (a stall watchdog
fails it only if nothing arrives for two minutes) and a mirror retry. Models
are cached by the library in the browser Cache API, so a reload does not
re-download them.

## Honesty rules

- No fake numbers, tokens, weights, probabilities, or answers. Every point on
  the plot is a real vector from the real model, reduced by real PCA math.
- Anything that is only a sketch is labelled SCHEMATIC.
- If something cannot load, the page says so with the real error — it never
  fakes an answer.
- The training demo really trains (loss falls or it is broken); the chat
  really generates.
- It is a small model (0.5B parameters), so answers will be rough and
  sometimes wrong — that is the point of seeing a real small AI.

## Files

- `index.html` — the whole page (sections in order: tokens → numbers →
  network → node math → training → next-word → chat)
- `app.js` — everything: model loading, tokenizer demo, embedding-table
  reader (ONNX protobuf parsing over HTTP Range requests), PCA, node-math
  demo, MLP trainer, next-word prediction, chat
- `styles.css` — mobile-first styling

No build step, no server, no API keys. Static files only.

## Run it locally

```sh
python3 -m http.server 8000
# open http://localhost:8000/
```

(A plain `file://` open works for the page itself, but the ES module import
needs a local server.)

## History

- v1: 3D demo of a full-scan brain vs a routed-scan brain over 120 Wikipedia
  facts.
- v2: added a generation step on top of the same retrieval.
- v3: scrapped the retrieval/dictionary approach entirely — a real model,
  built step by step in front of the user.
- v3.1: fixed the big-model loader — it used to check only that
  `navigator.gpu` exists (true on phones with no usable adapter), then fail
  on "Failed to get GPU adapter" before any download started and never
  visibly fall back to WASM. Now it probes for a real adapter first, goes
  straight to WASM when there is none, and the ~750 MB download has no
  fixed timeout (a stall watchdog fails it only if nothing arrives for two
  minutes), with live MB progress.
