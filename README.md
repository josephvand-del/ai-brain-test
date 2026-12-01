# AI Brain Tests

One brain, two ways to use it. Ask a question in plain text and watch a normal AI
scan **every** node — then watch a routed AI scan only the one part of the brain
the question belongs to. Same question, same brain, different work.

**v2 adds a thinking step.** Each brain now reads its top few facts and a small
model writes a *new* answer from them, instead of just quoting the closest fact.
That is the difference between matching and thinking — and you can watch it
happen: the facts each brain read are listed under its answer, with scores.

Live demo (GitHub Pages): https://josephvand-del.github.io/ai-brain-test/

## What it is

- **The brain** is a small slice of real Simple Wikipedia: 120 articles in
  8 topics (Animals, Space, History, Science, Geography, Sports, Food,
  Technology), stored in `data.json`. Every article is one node in the 3D graph,
  grouped into a coloured topic cluster. Article text is real Wikipedia extracts
  (CC BY-SA), fetched from the Simple Wikipedia REST API — never invented.
- **The router** is a tiny neural embedding model (all-MiniLM-L6-v2, 23M
  parameters) running in your browser via
  [@huggingface/transformers 3.7.0](https://www.npmjs.com/package/@huggingface/transformers).
  It turns your question into numbers, compares them with every article, and
  picks the closest matches. A router does the same comparison against each
  topic to decide which cluster a question belongs to.
- **The thinking model** is a small instruction model (Qwen2.5 0.5B,
  `onnx-community/Qwen2.5-0.5B-Instruct`) running in your browser. It reads the
  top facts each panel retrieved and writes a new answer from them — grounded
  by a prompt that says to use only those facts, to say so when they don't
  answer the question, and to state its assumption out loud when the question
  is ambiguous. It runs on WebGPU when the browser offers it, otherwise on
  WASM (CPU). First run downloads ~300–500 MB; the model is cached after that.
- **If a model can't load** (offline, or the browser blocks it), the page falls
  back and says so in the badges up top: keyword matching for the router, and
  quoting the closest fact for the answer. Model loads retry once via a mirror
  host and show the real error message, so a failure is never silent.
- **The point is the tradeoff.** The routed brain is much faster and scans far
  fewer nodes — but if the router picks the wrong topic, it writes its answer
  from the wrong facts, so you can watch it go wrong. Try a question that sits
  between two topics and watch the two brains disagree.

## Files

| File | What it is |
|---|---|
| `index.html` | Page structure, question box, the two panels |
| `app.js` | Brain logic: router, matcher, generator, 3D scenes, scan animation |
| `styles.css` | Dark theme, responsive panels |
| `data.json` | 120 Wikipedia facts: id, topic, title, text, url |
| `README.md` | This file |

No build step, no server, no API key. Static files only. The 3D view uses
Three.js 0.160.0 and the neural models use @huggingface/transformers 3.7.0,
both pinned from the jsDelivr CDN and loaded at runtime.

## Run it locally

```sh
python3 -m http.server 8000
# open http://localhost:8000/
```

(A plain `file://` open works for the page itself, but the ES module import
and `fetch('data.json')` need a local server.)

## How the two scans work

1. You ask a question. Pick how many facts each brain reads (3, 5 or 8).
2. **Full brain** scores the question against all 120 articles, keeps the top
   few, animates a scan through every node (~3 s), and a small model writes a
   new answer from the facts it read. The facts it read stay lit blue; the
   best match ends white.
3. **Routed brain** scores the question against the 8 topic centroids, picks
   the best topic, scores only that cluster's ~15 articles, keeps its top few,
   animates a scan through just those nodes (~1 s), and writes its answer from
   just those facts.
4. Below each panel: the written answer (or the closest fact as a clearly
   labeled quote if the thinking model hasn't loaded), how it decided, the
   facts it read with their scores, nodes scanned ("15 of 120 nodes"), and
   real measured compute time split into retrieve ms and write ms.
5. An agreement bar says whether both brains read the same best fact — and
   says so plainly when they didn't.

Try these:

- "Which planet is known as the Red Planet?" → Space
- "What do giant pandas eat?" → Animals
- "What is the largest ocean on Earth?" → Geography
- "What machine can think and learn like a human?" → Technology
- "What planet has the best resources Earth needs?" → the question that showed
  v1 could only quote a fact. Watch v2 combine facts and state its assumption.
