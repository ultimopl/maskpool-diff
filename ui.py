#!/usr/bin/env python3
"""
Interactive MaskPool-Diff Playground UI (zero external web dependencies).
Run on bc250 (or any machine with ~/rd-flow-64):
    ~/rd-flow-64/.venv/bin/python ui.py --rdflow-dir ~/rd-flow-64 --host 0.0.0.0 --port 8199
"""

import argparse
import base64
import io
import json
import os
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from maskpool_diff import MaskPool, MaskPoolConfig

PIPE = None
ORIG_FORWARD = None
PREDICTOR = None
INFER_LOCK = threading.Lock()

HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>MaskPool-Diff — Layer &amp; Step Masking Playground</title>
<style>
  :root { --bg:#0c0e14; --panel:#141824; --card:#1c2131; --border:#2b3248; --text:#edf0f7; --muted:#8c96b0; --accent:#f59e0b; --dense:#3b82f6; }
  * { box-sizing: border-box; }
  body { margin:0; font-family: system-ui, -apple-system, sans-serif; background:var(--bg); color:var(--text); }
  .wrap { max-width: 1020px; margin: 24px auto; padding: 0 18px; display: grid; grid-template-columns: 380px 1fr; gap: 18px; }
  .panel { background:var(--panel); border:1px solid var(--border); border-radius:12px; padding:16px; }
  h1 { margin:0 0 14px; font-size:18px; }
  .sec { margin-bottom:14px; display:flex; flex-direction:column; gap:6px; }
  .row { display:flex; justify-content:space-between; align-items:center; font-size:12px; color:var(--muted); }
  .badge { background:var(--card); border:1px solid var(--border); padding:2px 8px; border-radius:99px; font-family:monospace; color:var(--text); }
  textarea, input[type="number"] { background:var(--card); color:var(--text); border:1px solid var(--border); border-radius:7px; padding:8px; font-size:13px; width:100%; }
  input[type="range"] { width:100%; accent-color: var(--accent); }
  .layer-bar { display:grid; grid-template-columns: repeat(16, 1fr); gap:3px; margin-top:4px; }
  .layer-cell { height:20px; border-radius:4px; background:var(--dense); display:flex; align-items:center; justify-content:center; font-size:9px; font-family:monospace; color:#fff; opacity:0.85; }
  .layer-cell.masked { background:var(--accent); color:#111; font-weight:700; opacity:1; }
  select { background:var(--card); color:var(--text); border:1px solid var(--border); border-radius:7px; padding:7px 8px; font-size:12.5px; width:100%; }
  .bw-grid { display:grid; grid-template-columns: repeat(16, 1fr); gap:1px; background:#090b10; padding:3px; border-radius:6px; border:1px solid var(--border); user-select:none; }
  .bw-cell { aspect-ratio:1; background:#141824; cursor:crosshair; }
  .bw-cell.on { background:#ffffff; }
  .mini-row { display:flex; gap:6px; }
  .mini-btn { flex:1; background:var(--card); color:var(--text); border:1px solid var(--border); border-radius:6px; padding:4px 6px; font-size:11px; cursor:pointer; }
  .btn { background:var(--accent); color:#111; border:none; border-radius:8px; padding:10px 14px; font-weight:700; cursor:pointer; width:100%; font-size:13.5px; }
  .btn:disabled { opacity:0.5; cursor:not-allowed; }
  .compare { display:grid; grid-template-columns: 1fr 1fr; gap:14px; }
  .img-card { background:var(--card); border:1px solid var(--border); border-radius:10px; padding:12px; text-align:center; }
  .img-card img { width:256px; height:256px; image-rendering:pixelated; background:repeating-conic-gradient(#1b1f2b 0% 25%, #131620 0% 50%) 50% / 16px 16px; border-radius:8px; }
  .stats { margin-top:12px; font-family:monospace; font-size:12.5px; color:var(--muted); text-align:center; }
  @media (max-width: 820px) { .wrap { grid-template-columns: 1fr; } }
</style>
</head>
<body>
<div class="wrap">
  <div class="panel">
    <h1>⚡ MaskPool-Diff</h1>
    <div class="sec">
      <label class="row"><span>Prompt</span></label>
      <textarea id="prompt" rows="3">pixel art game asset, ornate golden fantasy longsword with glowing blue gem in the hilt, vertical, dark crisp pixel outlines, transparent background</textarea>
    </div>
    <div class="sec">
      <div class="row"><span>Seed</span></div>
      <input id="seed" type="number" value="42" />
    </div>

    <div class="sec">
      <div class="row"><span>Mask Start Layer (0–15)</span><span id="lsVal" class="badge">0</span></div>
      <input id="layerStart" type="range" min="0" max="15" step="1" value="0" />
      <div class="row"><span>Mask End Layer (1–16)</span><span id="leVal" class="badge">16</span></div>
      <input id="layerEnd" type="range" min="1" max="16" step="1" value="16" />
      <div class="layer-bar" id="layerBar"></div>
      <div class="row" style="font-size:11px;"><span>Blue = Dense (256 tok)</span><span>Amber = Masked Pooled BG</span></div>
    </div>

    <div class="sec">
      <div class="row"><span>Warmup Dense Steps</span><span id="wuVal" class="badge">4</span></div>
      <input id="warmup" type="range" min="1" max="12" step="1" value="4" />
      <div class="row"><span>Tail Dense Steps (Sharpen)</span><span id="tlVal" class="badge">2</span></div>
      <input id="tail" type="range" min="0" max="8" step="1" value="2" />
    </div>

    <div class="sec">
      <div class="row"><span>Mask Source</span></div>
      <select id="maskMode">
        <option value="auto">Auto-Silhouette (Warmup Steps)</option>
        <option value="bw">B/W Binary Mask (Step 1, No Warmup)</option>
        <option value="predict">Stage-1 Micro Predictor (&lt;1 ms, Step 1)</option>
      </select>
      <div id="bwWrap" style="display:none; flex-direction:column; gap:6px; margin-top:4px;">
        <div class="row" style="font-size:11px;"><span>Paint 16×16 B/W Silhouette (White = Active)</span><span id="bwCount" class="badge">0/256</span></div>
        <div class="bw-grid" id="bwGrid"></div>
        <div class="mini-row">
          <button type="button" class="mini-btn" id="presetChar">Character</button>
          <button type="button" class="mini-btn" id="presetSword">Sword</button>
          <button type="button" class="mini-btn" id="presetClear">Clear</button>
        </div>
      </div>
    </div>

    <div class="sec">
      <div class="row"><span>Alpha Threshold</span><span id="atVal" class="badge">-0.6</span></div>
      <input id="alphaThresh" type="range" min="-0.95" max="0.2" step="0.05" value="-0.6" />
      <div class="row"><span>Mask Border Dilation</span><span id="dilVal" class="badge">1 patch</span></div>
      <input id="dilation" type="range" min="0" max="3" step="1" value="1" />
      <label class="row" style="margin-top:4px; cursor:pointer; color:var(--text);">
        <span>Skip Empty 8×8 Windows (down/up)</span>
        <input id="sparseWindows" type="checkbox" checked />
      </label>
    </div>

    <button id="btnRun" class="btn">Run Dense vs. MaskPool</button>
  </div>

  <div class="panel">
    <div class="compare">
      <div class="img-card">
        <div class="row" style="margin-bottom:8px;"><strong>Dense Baseline</strong><span id="tDense" class="badge">—</span></div>
        <img id="imgDense" alt="Dense" />
      </div>
      <div class="img-card">
        <div class="row" style="margin-bottom:8px;"><strong>MaskPool Sparse</strong><span id="tSparse" class="badge">—</span></div>
        <img id="imgSparse" alt="Sparse" />
      </div>
    </div>
    <div id="stats" class="stats">Adjust the layer/step sliders and click Run to benchmark.</div>
  </div>
</div>

<script>
function updateBar() {
  let ls = parseInt(document.getElementById("layerStart").value, 10);
  let le = parseInt(document.getElementById("layerEnd").value, 10);
  if (le < ls) { le = ls; document.getElementById("layerEnd").value = le; }
  document.getElementById("lsVal").textContent = ls;
  document.getElementById("leVal").textContent = le;
  document.getElementById("wuVal").textContent = document.getElementById("warmup").value;
  document.getElementById("tlVal").textContent = document.getElementById("tail").value;
  document.getElementById("atVal").textContent = document.getElementById("alphaThresh").value;
  document.getElementById("dilVal").textContent = document.getElementById("dilation").value + " patch";

  const bar = document.getElementById("layerBar");
  bar.innerHTML = "";
  for (let i = 0; i < 16; i++) {
    const cell = document.createElement("div");
    cell.className = "layer-cell" + (i >= ls && i < le ? " masked" : "");
    cell.textContent = i;
    bar.appendChild(cell);
  }
}

["layerStart", "layerEnd", "warmup", "tail", "alphaThresh", "dilation"].forEach(id => {
  document.getElementById(id).addEventListener("input", updateBar);
});
updateBar();

const bwMask = new Array(256).fill(0);
let painting = 0;
function renderBw() {
  const grid = document.getElementById("bwGrid");
  grid.innerHTML = "";
  let on = 0;
  for (let i = 0; i < 256; i++) {
    if (bwMask[i]) on++;
    const c = document.createElement("div");
    c.className = "bw-cell" + (bwMask[i] ? " on" : "");
    c.onmousedown = () => { painting = bwMask[i] ? -1 : 1; bwMask[i] = painting > 0 ? 1 : 0; renderBw(); };
    c.onmouseenter = () => { if (painting) { bwMask[i] = painting > 0 ? 1 : 0; renderBw(); } };
    grid.appendChild(c);
  }
  document.getElementById("bwCount").textContent = on + "/256";
}
window.addEventListener("mouseup", () => { painting = 0; });
function setPreset(fn) {
  for (let y = 0; y < 16; y++) for (let x = 0; x < 16; x++) bwMask[y * 16 + x] = fn(x, y) ? 1 : 0;
  renderBw();
}
document.getElementById("presetChar").onclick = () => setPreset((x, y) => x >= 5 && x <= 10 && y >= 1 && y <= 14);
document.getElementById("presetSword").onclick = () => setPreset((x, y) => (x >= 7 && x <= 8 && y >= 1 && y <= 14) || (x >= 5 && x <= 10 && y >= 11 && y <= 12));
document.getElementById("presetClear").onclick = () => setPreset(() => false);
setPreset((x, y) => x >= 5 && x <= 10 && y >= 1 && y <= 14);

document.getElementById("maskMode").addEventListener("change", () => {
  document.getElementById("bwWrap").style.display = document.getElementById("maskMode").value === "bw" ? "flex" : "none";
});

document.getElementById("btnRun").addEventListener("click", async () => {
  const btn = document.getElementById("btnRun");
  btn.disabled = true;
  document.getElementById("stats").textContent = "Running Dense vs. MaskPool...";
  try {
    const r = await fetch("/api/run", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        prompt: document.getElementById("prompt").value,
        seed: parseInt(document.getElementById("seed").value, 10) || 42,
        layerStart: parseInt(document.getElementById("layerStart").value, 10),
        layerEnd: parseInt(document.getElementById("layerEnd").value, 10),
        warmup: parseInt(document.getElementById("warmup").value, 10),
        tail: parseInt(document.getElementById("tail").value, 10),
        alphaThresh: parseFloat(document.getElementById("alphaThresh").value),
        dilation: parseInt(document.getElementById("dilation").value, 10),
        sparseWindows: document.getElementById("sparseWindows").checked,
        maskMode: document.getElementById("maskMode").value,
        bwMask: bwMask,
      }),
    });
    const d = await r.json();
    if (d.error) throw new Error(d.error);
    document.getElementById("imgDense").src = d.densePng;
    document.getElementById("imgSparse").src = d.sparsePng;
    document.getElementById("tDense").textContent = d.tDense + "s";
    document.getElementById("tSparse").textContent = d.tSparse + "s";
    document.getElementById("stats").textContent =
      `Speedup: ${d.speedup}x · Active Core Tokens: ${d.activeTokens}/256 · Mode: ${d.maskSource} · Masked Layers: [${d.layerStart}..${d.layerEnd}) · Windows: ${d.sparseWindows ? "Sparse" : "Dense"}`;
  } catch (e) {
    document.getElementById("stats").textContent = "Error: " + e.message;
  } finally {
    btn.disabled = false;
  }
});
</script>
</body>
</html>
"""


def img_to_b64(img):
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


class Handler(BaseHTTPRequestHandler):
    def _send_json(self, code, obj):
        raw = json.dumps(obj).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self):
        raw = HTML.encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_POST(self):
        if self.path != "/api/run":
            return self._send_json(404, {"error": "Not found"})
        length = int(self.headers.get("Content-Length", "0"))
        req = json.loads(self.rfile.read(length).decode("utf-8"))
        try:
            prompt = req["prompt"]
            seed = int(req.get("seed", 42))
            ls = int(req.get("layerStart", 0))
            le = int(req.get("layerEnd", 16))
            wu = int(req.get("warmup", 4))
            tl = int(req.get("tail", 2))
            at = float(req.get("alphaThresh", -0.6))
            dil = int(req.get("dilation", 1))
            sw = bool(req.get("sparseWindows", True))
            min_savings = float(req.get("minSavings", 0.0))
            mode = req.get("maskMode", "auto")
            init_mask = None
            pred = None
            if mode == "bw":
                import torch
                raw_m = req.get("bwMask") or [1] * 256
                init_mask = torch.tensor(raw_m, dtype=torch.float32).view(16, 16)
            elif mode == "predict":
                if PREDICTOR is None:
                    return self._send_json(400, {"error": "No Stage-1 predictor loaded (start ui.py with --silhouette-ckpt <path.pt>)"})
                pred = PREDICTOR

            try:
                cfg = MaskPoolConfig(
                    mode=mode,
                    steps=16,
                    warmup_steps=wu,
                    tail_steps=tl,
                    layer_start=ls,
                    layer_end=le,
                    alpha_thresh=at,
                    dilation=dil,
                    sparse_windows=sw,
                    min_savings=min_savings,
                    init_mask=init_mask,
                    silhouette_predictor=pred,
                )
            except ValueError as e:
                return self._send_json(400, {"error": str(e)})

            with INFER_LOCK:
                try:
                    PIPE.read(prompt)
                    PIPE.model.forward = ORIG_FORWARD
                    t0 = time.perf_counter()
                    img_d = PIPE(prompt, n=1, seed=seed, transparent=True, steps=16)[0]
                    td = time.perf_counter() - t0

                    with MaskPool(PIPE.model, cfg) as pool:
                        img_s = PIPE(prompt, n=1, seed=seed, transparent=True, steps=16)[0]
                    stats = pool.stats
                    ts = stats.elapsed_s
                finally:
                    PIPE.model.forward = ORIG_FORWARD

            return self._send_json(200, {
                "densePng": img_to_b64(img_d),
                "sparsePng": img_to_b64(img_s),
                "tDense": round(td, 2),
                "tSparse": round(ts, 2),
                "speedup": round(td / max(ts, 0.01), 2),
                "activeTokens": stats.active_tokens,
                "firstSparseStep": stats.first_sparse_step,
                "fallbackReason": stats.fallback_reason,
                "tokenSavings": stats.token_savings,
                "layerStart": ls,
                "layerEnd": le,
                "sparseWindows": sw,
                "maskSource": stats.mask_source,
            })
        except Exception as e:
            return self._send_json(500, {"error": str(e)})


def main():
    global PIPE, ORIG_FORWARD, PREDICTOR
    ap = argparse.ArgumentParser()
    ap.add_argument("--rdflow-dir", default=os.path.expanduser("~/rd-flow-64"))
    ap.add_argument("--silhouette-ckpt", default="", help="Optional Stage-1 MicroSilhouettePredictor .pt checkpoint")
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8199)
    args = ap.parse_args()

    if args.silhouette_ckpt:
        from silhouette_net import MicroSilhouettePredictor
        PREDICTOR = MicroSilhouettePredictor.load(args.silhouette_ckpt)
        print(f"Loaded Stage-1 silhouette predictor: {args.silhouette_ckpt}")

    sys.path.insert(0, args.rdflow_dir)
    from rdflow.pipeline import Pipeline

    print("Loading RD Flow 64...")
    PIPE = Pipeline.load(text_device="cpu", model_device="cpu")
    ORIG_FORWARD = PIPE.model.forward
    srv = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"[MaskPool-Diff UI] http://{args.host}:{args.port}/", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
