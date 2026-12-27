"""Dark-mode local web studio for mindfork (standard-library HTTP server)."""

from __future__ import annotations

import io
import json
import math
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

from mindfork.dynamics import SimOverrides, simulate, telemetry, trajectory_json
from mindfork.presets import PRESET_ORDER, get_preset, list_presets
from mindfork.renderer import render_frame

SLIDERS = ("coupling", "plasticity", "gain", "noise")
LIMITS = {"coupling": (0.0, 3.0), "plasticity": (0.0, 0.4), "gain": (0.1, 2.0), "noise": (0.0, 1.0)}

_HTML = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>mindfork Studio - Attractor Dynamics &amp; Integrated Information</title>
<style>
:root { color-scheme: dark; }
:root{--bg:#05060a;--panel:#0b0d15;--border:#232a3a;--text:#e8ecf4;--muted:#8a94a8;--accent:#40e0f0}
*{box-sizing:border-box}
body{margin:0;font-family:ui-sans-serif,system-ui,sans-serif;background:var(--bg);color:var(--text);display:flex;min-height:100vh}
aside{width:320px;background:var(--panel);border-right:1px solid var(--border);padding:20px;display:flex;flex-direction:column;gap:12px}
h1{margin:0;font-size:20px;letter-spacing:.08em;color:var(--accent)}.sub{color:var(--muted);font-size:12px;margin-top:2px}
label{display:flex;flex-direction:column;gap:5px;font-size:12px;color:var(--muted)}
.row{display:flex;justify-content:space-between;color:var(--text);font-weight:600}
select,input{width:100%;min-width:0;background:#080a11;color:var(--text);border:1px solid var(--border);border-radius:6px;padding:7px}
input[type=range]{padding:0;accent-color:var(--accent)}
.btns{display:grid;grid-template-columns:1fr 1fr;gap:8px}
.btns button { grid-column: 1 / -1; }
nav { display: none; }
button,a.dl{background:#141a2a;color:var(--text);border:1px solid #34405a;border-radius:6px;padding:9px;font-size:12px;font-weight:600;text-align:center;text-decoration:none;cursor:pointer}
a.dl.primary{background:#1f8fa3;border-color:var(--accent);color:#020a12}
.stats{font-family:ui-monospace,monospace;font-size:11px;color:var(--muted);background:#080a11;border:1px solid var(--border);border-radius:6px;padding:10px;line-height:1.6;white-space:pre-line}
main{flex:1;display:flex;align-items:center;justify-content:center;padding:24px}
#preview{max-width:100%;max-height:86vh;border:1px solid var(--border);border-radius:8px;box-shadow:0 16px 48px rgba(0,0,0,.6)}
aside, main, select { min-width: 0; }
.stats { white-space: pre-wrap; overflow-wrap: anywhere; }
a[aria-disabled="true"] { opacity: .5; cursor: wait; }
#preview[hidden] { display: none; }
:focus-visible { outline: 2px solid var(--accent); outline-offset: 2px; }
@media (max-width: 760px) {
  body { flex-direction: column; }
  aside { width: 100%; border-right: 0; padding: 14px; }
  main { padding: 14px; }
  #preview { width: 100%; height: auto; object-fit: contain; }
  nav { position: sticky; top: 0; display: flex; z-index: 1; background: var(--panel); }
  nav a { flex: 1; color: var(--accent); text-align: center; padding: 14px 0; }
  main, aside { scroll-margin-top: 52px; }
  select, button, .btns a, #seed { font-size: 16px; min-height: 44px; }
  input[type=range] { min-height: 32px; }
  .row { gap: 6px; flex-wrap: wrap; }
  .btns { grid-template-columns: repeat(2, minmax(0, 1fr)); }
}
</style></head><body>
<nav aria-label="Studio sections"><a href="#controls">Settings</a><a href="#view">Preview</a></nav>
<aside id="controls" tabindex="-1">
<div><h1>MINDFORK STUDIO</h1><div class="sub">Attractor bifurcation &middot; global workspace ignition &middot; integrated information &Phi; &middot; MIT</div></div>
<label>Experiment Preset<select id="preset">__OPTIONS__</select></label>
<label><span class="row"><span>Recurrent Coupling</span><span id="v_coupling">preset</span></span><input id="coupling" type="range" min="0" max="3" step="0.05" value="1"/></label>
<label><span class="row"><span>Hebbian Plasticity &eta;</span><span id="v_plasticity">preset</span></span><input id="plasticity" type="range" min="0" max="0.4" step="0.01" value="0.1"/></label>
<label><span class="row"><span>Input / Stimulus Gain</span><span id="v_gain">preset</span></span><input id="gain" type="range" min="0.1" max="2" step="0.05" value="1"/></label>
<label><span class="row"><span>Noise Amplitude</span><span id="v_noise">preset</span></span><input id="noise" type="range" min="0" max="1" step="0.01" value="0.05"/></label>
<label>Random seed<input id="seed" type="text" inputmode="numeric" pattern="[0-9]+" required/></label>
<label><span class="row"><span>Curve reveal</span><span id="v_progress">100%</span></span><input id="progress" type="range" min="0" max="100" step="1" value="100"/></label>
<div class="sub">The PNG follows the slider. Summary values and JSON cover the full run.</div>
<div class="btns">
<button id="resetBtn" type="button">Reset to Preset</button>
<button id="retryBtn" type="button" hidden>Retry preview</button>
<a id="dlPng" class="dl primary" aria-disabled="true">Export PNG</a><a id="dlJson" class="dl" aria-disabled="true">Export JSON</a>
</div>
<div class="stats" id="stats" role="status" aria-live="polite">Integrating recurrent network on CPU...</div>
</aside>
<main id="view" tabindex="-1"><img id="preview" alt="mindfork simulation"/></main>
<script>
const keys=["coupling","plasticity","gain","noise"];
const ids=["preset", ...keys, "seed", "progress"];
const el=Object.fromEntries(ids.map(k=>[k,document.getElementById(k)]));
const defaults = () => el.preset.selectedOptions[0].dataset;
function q() {
  const p = new URLSearchParams({preset: el.preset.value});
  for (const k of keys) {
    if (Number(el[k].value) !== Number(defaults()[k])) p.set(k, el[k].value);
  }
  // Keep decimal seed digits intact even beyond JavaScript's safe integer range.
  if (el.seed.value !== defaults().seed) p.set("seed", el.seed.value);
  return p.toString();
}
function fmt(v,k){return v===null||v===undefined?"n/a":(typeof v==="number"?v.toFixed(k):String(v));}
const stats = document.getElementById("stats");
const preview = document.getElementById("preview");
const png = document.getElementById("dlPng");
const jsonLink = document.getElementById("dlJson");
const retry = document.getElementById("retryBtn");
let revision = 0;
let timer;
let pending;
let lastSummary;

function showResults(d) {
  const p=d.parameters;
    let lines=["PRESET: "+d.preset,"UNITS: "+d.n_units+"   STEPS: "+d.steps,
     "COMPUTE TIME: "+fmt(d.seconds,2)+" s",
     "COUPLING: "+fmt(p.coupling,2)+"   PLASTICITY: "+fmt(p.plasticity,2),
     "GAIN: "+fmt(p.gain,2)+"   NOISE: "+fmt(p.noise,2)];
    for(const k in d){ if(typeof d[k]==="number" && !["seconds","n_units","steps","seed"].includes(k)) lines.push(k.toUpperCase().replace(/_/g," ")+": "+fmt(d[k],3)); }
    lines.push("REGIME: "+d.regime);
    stats.textContent=lines.join("\n");
}

function disableExports() {
  for (const link of [png, jsonLink]) {
    link.removeAttribute("href");
    link.removeAttribute("download");
    link.setAttribute("aria-disabled", "true");
  }
}

// One generation owns the numbers, the preview and both download names and URLs.
async function loadResult(query, progress, version) {
  pending = new AbortController();
  try {
    if (!lastSummary || lastSummary.query !== query) {
      const response = await fetch("/api/analyze?" + query, {signal: pending.signal});
      const data = await response.json();
      if (version !== revision) return;
      if (!response.ok || data.error) throw new Error(data.error || "Analysis failed.");
      lastSummary = {query, data};
    }
    const imageQuery = progress === 1 ? query : query + "&progress=" + progress;
    const image = new Image();
    image.src = "/api/render.png?" + imageQuery;
    await image.decode();
    if (version !== revision) return;
    showResults(lastSummary.data);
    preview.src = image.src;
    preview.alt = el.preset.selectedOptions[0].textContent + ", curves " + el.progress.value + "%";
    preview.hidden = false;
    // Explicit download names keep WebKit in Studio when exporting JSON.
    const preset = new URLSearchParams(query).get("preset");
    png.download = preset + ".png";
    jsonLink.download = preset + "-analysis.json";
    png.href = image.src + "&download=1";
    jsonLink.href = "/api/analysis.json?" + query;
    for (const link of [png, jsonLink]) link.removeAttribute("aria-disabled");
  } catch (error) {
    if (version === revision) {
      disableExports();
      preview.hidden = true;
      stats.textContent = "Preview unavailable. " + error.message;
      retry.hidden = false;
    }
  } finally {
    if (version === revision) {
      pending = null;
      stats.removeAttribute("aria-busy");
    }
  }
}

function refresh() {
  for (const k of keys) document.getElementById("v_" + k).textContent = Number(el[k].value).toFixed(2);
  const percent = el.progress.value + "%";
  el.progress.setAttribute("aria-valuetext", percent);
  document.getElementById("v_progress").textContent = percent;
  retry.hidden = true;
  const version = ++revision;
  clearTimeout(timer);
  if (pending) pending.abort();
  disableExports();
  preview.hidden = true;
  const valid = el.seed.validity.valid;
  el.seed.setAttribute("aria-invalid", String(!valid));
  if (!valid) {
    stats.removeAttribute("aria-busy");
    stats.textContent = "Enter a non-negative integer seed.";
    return;
  }
  stats.setAttribute("aria-busy", "true");
  stats.textContent = "Updating preview…";
  timer = setTimeout(() => loadResult(q(), Number(el.progress.value) / 100, version), 120);
}

function resetControls() {
  for (const key of [...keys, "seed"]) el[key].value = defaults()[key];
  el.progress.value = 100;
  refresh();
}
for (const key of ids) {
  el[key].addEventListener("input", key === "preset" ? resetControls : refresh);
}
document.getElementById("resetBtn").onclick = resetControls;
retry.onclick = refresh;
resetControls();
</script></body></html>"""


def studio_html() -> str:
    """Return the studio page with the preset options filled in."""
    options = "\n".join(
        f'<option value="{p.preset_id}" data-seed="{p.seed}" '
        f'data-coupling="{p.coupling}" data-plasticity="{p.plasticity}" '
        f'data-gain="{p.gain}" data-noise="{p.noise}">{p.title}</option>'
        for p in list_presets()
    )
    return _HTML.replace("__OPTIONS__", options)


def parse_params(query: dict[str, list[str]]) -> dict:
    """Parse and clamp studio query parameters."""
    preset = query.get("preset", [PRESET_ORDER[0]])[0]
    get_preset(preset)
    out: dict = {"preset": preset}
    for name in SLIDERS:
        value = None
        if name in query and query[name][0] != "":
            value = float(query[name][0])
            if not math.isfinite(value):
                raise ValueError(f"{name} must be finite")
            lo, hi = LIMITS[name]
            value = min(max(value, lo), hi)
        out[name] = value
    seed = None
    if query.get("seed", [""])[0] != "":
        seed = int(query["seed"][0])
    out["seed"] = seed
    if "progress" in query:
        progress = float(query["progress"][0])
        if not 0 <= progress <= 1:
            raise ValueError("Progress must be between 0 and 1")
        out["progress"] = progress
    return out


def _run(query: dict[str, list[str]]):
    prm = parse_params(query)
    ov = SimOverrides(**{k: prm[k] for k in SLIDERS})
    t0 = time.perf_counter()
    res = simulate(prm["preset"], ov, prm["seed"])
    return prm, res, time.perf_counter() - t0


class StudioHandler(BaseHTTPRequestHandler):
    """Serve the studio page, PNG renders and JSON telemetry."""

    def log_message(self, format: str, *args) -> None:
        return

    def _send(self, status: HTTPStatus, ctype: str, body: bytes, filename: str | None = None) -> None:
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        if filename:
            self.send_header("Content-Disposition", f'attachment; filename="{filename}"')
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        query = parse_qs(parsed.query)
        if parsed.path in ("/", "/index.html"):
            self._send(HTTPStatus.OK, "text/html; charset=utf-8", studio_html().encode("utf-8"))
            return
        if parsed.path not in ("/api/render.png", "/api/analysis.json", "/api/analyze"):
            self._send(HTTPStatus.NOT_FOUND, "application/json", b'{"error":"not found"}')
            return
        try:
            prm, res, seconds = _run(query)
        except (ValueError, KeyError) as exc:
            self._send(HTTPStatus.BAD_REQUEST, "application/json", json.dumps({"error": str(exc)}).encode())
            return
        name = prm["preset"]
        if parsed.path == "/api/render.png":
            buf = io.BytesIO()
            render_frame(res, 960, 600, progress=prm.get("progress", 1.0)).save(buf, format="PNG")
            dl = f"{name}.png" if "download" in query else None
            self._send(HTTPStatus.OK, "image/png", buf.getvalue(), filename=dl)
        elif parsed.path == "/api/analysis.json":
            body = json.dumps(trajectory_json(res), indent=1).encode("utf-8")
            self._send(HTTPStatus.OK, "application/json", body, filename=f"{name}-analysis.json")
        else:
            data = telemetry(res)
            data["seconds"] = round(seconds, 4)
            self._send(HTTPStatus.OK, "application/json", json.dumps(data).encode("utf-8"))


def create_server(host: str = "127.0.0.1", port: int = 8765) -> ThreadingHTTPServer:
    """Create the studio HTTP server (port 0 picks a free port)."""
    return ThreadingHTTPServer((host, port), StudioHandler)


def run_studio(host: str = "127.0.0.1", port: int = 8765) -> None:
    """Run the studio until interrupted."""
    server = create_server(host, port)
    print(f"mindfork studio running at http://{host}:{port}  (Ctrl+C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


__all__ = ["StudioHandler", "create_server", "parse_params", "run_studio", "studio_html"]
