# AI Brain Tests

One brain, two ways to use it. Ask a question in plain text and watch a normal AI
scan **every** node — then watch a routed AI scan only the one part of the brain
the question belongs to. Same question, same brain, different work.

Live demo (GitHub Pages): https://josephvand-del.github.io/ai-brain-test/

## What it is

- **The brain** is a small slice of real Simple Wikipedia: 120 articles in
  8 topics (Animals, Space, History, Science, Geography, Sports, Food,
  Technology), stored in `data.json`. Every article is one node in the 3D graph,
  grouped into a coloured topic cluster. Article text is real Wikipedia extracts
  (CC BY-SA), fetched from the Simple Wikipedia REST API — never invented.
- **The simple AI** is a tiny neural embedding model (all-MiniLM-L6-v2, 23M
  parameters) running in your browser via
  [transformers.js](https://github.com/xenova/transformers.js). It turns your
  question into numbers, compares them with every article, and picks the closest
  match. A router does the same comparison against each topic to decide which
  cluster a question belongs to.
- **If the neural model can't load** (offline, or the browser blocks it), the
  page falls back to TF-IDF keyword matching and says so in the badge up top.
  The demo always works.
- **The point is the tradeoff.** The routed brain is much faster and scans far
  fewer nodes — but if the router picks the wrong topic, it can miss the best
  answer entirely. Try a question that sits between two topics and watch the
  two brains disagree.

## Files

| File | What it is |
|---|---|
| `index.html` | Page structure, question box, the two panels |
| `app.js` | Brain logic: router, matcher, 3D scenes, scan animation |
| `styles.css` | Dark theme, responsive panels |
| `data.json` | 120 Wikipedia facts: id, topic, title, text, url |
| `README.md` | This file |

No build step, no server, no API key. Static files only. The 3D view uses
Three.js 0.160.0 and the neural model uses @xenova/transformers 2.17.2, both
pinned from the jsDelivr CDN and loaded at runtime.

## Run it locally

```sh
python3 -m http.server 8000
# open http://localhost:8000/
```

(A plain `file://` open works for the page itself, but the ES module import
and `fetch('data.json')` need a local server.)

## How the two scans work

1. You ask a question.
2. **Full brain** scores the question against all 120 articles, then animates a
   scan through every node (~3 s) and shows the best-matching article.
3. **Routed brain** scores the question against the 8 topic centroids, picks the
   best topic, scores only that cluster's ~15 articles, animates a scan through
   just those nodes (~1 s), and shows its best match from inside the cluster.
4. Below each panel: the answer, its source article, nodes scanned
   ("15 of 120 nodes"), real measured compute time in ms (matching work only,
   not animation time), and match strength.
5. An agreement bar says whether both brains picked the same article — and
   says so plainly when they didn't.

Try these:

- "Which planet is known as the Red Planet?" → Space
- "What do giant pandas eat?" → Animals
- "What is the largest ocean on Earth?" → Geography
- "What machine can think and learn like a human?" → Technology
