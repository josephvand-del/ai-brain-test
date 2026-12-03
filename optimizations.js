// VARIABLE MAP — the runs this tab compares.
//   O_READY — true once the run files have loaded. The chart and
//     the table check it before drawing.
//   RUNS — the four runs compared: Baseline (the shipped model),
//     A (the optimization package, peak lr 1e-3), A retry (same
//     package, peak lr 2e-3), and B (A plus RMSNorm). Each entry
//     names its train-loss file, its label, and its chart colour.
//     Add a run here and it appears in the chart and the table.
//   epochEndPoints / drawOptChart / renderOptTable — one
//     consistent series only: full-softmax validation loss on 256
//     tokens, at epoch end. The mid-run 128-token checks (where
//     the "4.45" baseline headline comes from) are a different
//     series and are never mixed in — mixing them would make the
//     runs look better or worse than they are.

// AI Brain Tests v4.6 — "Optimizations": a NEGATIVE result, shown
// honestly. The big-company training recipe (Xavier/orthogonal init,
// warmup+cosine, AdamW β₂=0.95, gradient clipping, RMSNorm) made our
// tiny 658k model WORSE, not better. The baseline stays; no optimized
// weights ship. The chart below plots ONE consistent series only:
// full-softmax validation loss on 256 tokens, at epoch end — the
// three epoch-end points from each run's valHist. The mid-run
// 128-token checks (where the "4.45" baseline headline comes from)
// are a different series and are NOT mixed in.
const $ = (id) => document.getElementById(id);
const fmt = (n, d = 2) => Number(n).toFixed(d);
function esc(s) {
  return String(s)
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;');
}

let O_READY = false;

const RUNS = [
  {
    key: 'base',
    file: 'train-loss.json',
    label: 'Baseline (shipped)',
    color: '#7be3a8'
  },
  {
    key: 'A',
    file: 'train-loss-opt-A.json',
    label: 'Run A — package, peak 1e-3',
    color: '#ef5350'
  },
  {
    key: 'A2e3',
    file: 'train-loss-opt-A-2e3.json',
    label: 'Run A retry — peak 2e-3',
    color: '#ffb37b'
  },
  {
    key: 'B',
    file: 'train-loss-opt-B.json',
    label: 'Run B — package + RMSNorm',
    color: '#9ec5ff'
  }
];

// Epoch-end points only: valHist entries whose step is a whole number
// of epochs (5070, 10140, 15210). Those are the 256-token
// full-softmax checks; every other valHist entry is a 128-token
// mid-run check.
function epochEndPoints(rec) {
  const spe = rec.stepsPerEpoch || 5070;
  return rec.valHist
    .filter((v) => v.step > 0 && v.step % spe === 0)
    .map((v) => ({
      step: v.step,
      epoch: v.step / spe,
      valLoss: v.valLoss,
      ppl: v.ppl
    }));
}

function drawOptChart(data) {
  const cv = $('optChart');
  if (!cv) return;
  const ctx = cv.getContext('2d');
  const W = cv.width,
    H = cv.height;
  const padL = 44,
    padR = 14,
    padT = 16,
    padB = 30;
  const yMin = 4.5,
    yMax = 8.5;
  const xFor = (epoch) =>
    padL + ((epoch - 1) / 2) * (W - padL - padR);
  const yFor = (v) =>
    padT + (1 - (v - yMin) / (yMax - yMin)) * (H - padT - padB);
  ctx.clearRect(0, 0, W, H);
  // Gridlines + y labels.
  ctx.font = '11px system-ui, sans-serif';
  ctx.fillStyle = '#7d8394';
  ctx.strokeStyle = '#232833';
  ctx.lineWidth = 1;
  for (let v = 5; v <= 8; v += 1) {
    ctx.beginPath();
    ctx.moveTo(padL, yFor(v));
    ctx.lineTo(W - padR, yFor(v));
    ctx.stroke();
    ctx.textAlign = 'right';
    ctx.fillText(v.toFixed(0), padL - 6, yFor(v) + 4);
  }
  ctx.textAlign = 'center';
  for (let e = 1; e <= 3; e++)
    ctx.fillText('Epoch ' + e, xFor(e), H - 10);
  // One curve per run, epoch-end points only.
  for (const run of data) {
    ctx.strokeStyle = run.color;
    ctx.fillStyle = run.color;
    ctx.lineWidth = 2;
    ctx.beginPath();
    run.points.forEach((p, i) => {
      if (i === 0) ctx.moveTo(xFor(p.epoch), yFor(p.valLoss));
      else ctx.lineTo(xFor(p.epoch), yFor(p.valLoss));
    });
    ctx.stroke();
    run.points.forEach((p) => {
      ctx.beginPath();
      ctx.arc(xFor(p.epoch), yFor(p.valLoss), 4, 0, Math.PI * 2);
      ctx.fill();
      ctx.font = '11px system-ui, sans-serif';
      ctx.textAlign = p.epoch === 3 ? 'right' : 'left';
      ctx.fillText(
        fmt(p.valLoss, 2),
        xFor(p.epoch) + (p.epoch === 3 ? -8 : 8),
        yFor(p.valLoss) - 8
      );
    });
  }
  // Legend.
  let lx = padL,
    ly = 12;
  ctx.font = '11px system-ui, sans-serif';
  ctx.textAlign = 'left';
  for (const run of data) {
    ctx.fillStyle = run.color;
    ctx.fillRect(lx, ly - 9, 10, 10);
    ctx.fillStyle = '#c6cbda';
    ctx.fillText(run.label, lx + 14, ly);
    lx += ctx.measureText(run.label).width + 30;
    if (lx > W - 160) {
      lx = padL;
      ly += 16;
    }
  }
}

function renderOptTable(data) {
  const el = $('optTable');
  if (!el) return;
  const byKey = {};
  data.forEach((r) => {
    byKey[r.key] = r.points;
  });
  const row = (epoch) => {
    const cells = ['base', 'A', 'A2e3', 'B']
      .map((k) => {
        const p = byKey[k] && byKey[k][epoch - 1];
        return (
          '<td>' +
          (p
            ? fmt(p.valLoss, 3) +
              ' <span style="color:#7d8394">/ ' +
              Math.round(p.ppl) +
              '</span>'
            : '—') +
          '</td>'
        );
      })
      .join('');
    return '<tr><th>Epoch ' + epoch + '</th>' + cells + '</tr>';
  };
  el.innerHTML =
    '<table class="sim-table"><tr><th></th><th>Baseline</th><th>Run A (1e-3)</th><th>Retry (2e-3)</th><th>Run B (+RMSNorm)</th></tr>' +
    row(1) +
    row(2) +
    row(3) +
    '</table>' +
    '<div style="color:#9aa0b0;font-size:0.85rem;margin-top:6px">Full-softmax validation loss on 256 tokens, at epoch end ' +
    '(perplexity after the slash). Best epoch-2 baseline: 4.814 — that is the shipped model. ' +
    'The "4.45" baseline number quoted elsewhere on this site is a different series: the best 128-token mid-run check ' +
    '(4.448 at step 9,000). Same model, different measuring stick — the chart above never mixes the two.</div>';
}

export async function initOptimizations() {
  if (O_READY) return;
  O_READY = true;
  const status = $('optStatus');
  try {
    const data = [];
    for (const run of RUNS) {
      const res = await fetch(run.file);
      if (!res.ok) throw new Error(run.file + ': HTTP ' + res.status);
      const rec = await res.json();
      const points = epochEndPoints(rec);
      if (points.length !== 3)
        throw new Error(
          run.file +
            ': expected 3 epoch-end points, got ' +
            points.length
        );
      data.push({
        ...run,
        points,
        clipCount: rec.clipStats ? rec.clipStats.clipCount : null
      });
    }
    drawOptChart(data);
    renderOptTable(data);
    if (status)
      status.textContent =
        'Chart drawn from the four real training records — epoch-end validation loss only (256 tokens).';
    const clip = $('optClipNote');
    if (clip) {
      const a = data.find((d) => d.key === 'A'),
        b = data.find((d) => d.key === 'B');
      clip.textContent =
        'Clipping fired ' +
        (a.clipCount ?? '?') +
        ' times in Run A and ' +
        (b.clipCount ?? '?') +
        ' times in Run B, out of 15,210 steps each — the real counts from the runs, not estimates.';
    }
  } catch (e) {
    if (status)
      status.textContent =
        'The optimization records could not load, so the chart is off. ' +
        e.message;
    const cv = $('optChart');
    if (cv) {
      const ctx = cv.getContext('2d');
      ctx.clearRect(0, 0, cv.width, cv.height);
      ctx.fillStyle = '#9aa0b0';
      ctx.font = '14px system-ui, sans-serif';
      ctx.textAlign = 'center';
      ctx.fillText(
        'Could not load the training records: ' + e.message,
        cv.width / 2,
        cv.height / 2
      );
      ctx.textAlign = 'left';
    }
  }
}
