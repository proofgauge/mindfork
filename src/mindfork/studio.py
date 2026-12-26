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
select,input[type=range]{width:100%;background:#080a11;color:var(--text);border:1px solid var(--border);border-radius:6px;padding:7px}
input[type=range]{padding:0;accent-color:var(--accent)}
.btns{display:grid;grid-template-columns:1fr 1fr;gap:8px}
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
  select, button, .btns a { font-size: 16px; min-height: 44px; }
  input[type=range] { min-height: 32px; }
  .row { gap: 6px; flex-wrap: wrap; }
  .btns { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  .btns button { grid-column: 1 / -1; }
  .btns > span:empty { display: none; }
}
</style></head><body>
<aside>
<div><h1>MINDFORK STUDIO</h1><div class="sub">Attractor bifurcation &middot; global workspace ignition &middot; integrated information &Phi; &middot; MIT</div></div>
<label>Experiment Preset<select id="preset">__OPTIONS__</select></label>
<label><span class="row"><span>Recurrent Coupling</span><span id="v_coupling">preset</span></span><input id="coupling" type="range" min="0" max="3" step="0.05" value="1"/></label>
<label><span class="row"><span>Hebbian Plasticity &eta;</span><span id="v_plasticity">preset</span></span><input id="plasticity" type="range" min="0" max="0.4" step="0.01" value="0.1"/></label>
<label><span class="row"><span>Input / Stimulus Gain</span><span id="v_gain">preset</span></span><input id="gain" type="range" min="0.1" max="2" step="0.05" value="1"/></label>
<label><span class="row"><span>Noise Amplitude</span><span id="v_noise">preset</span></span><input id="noise" type="range" min="0" max="1" step="0.01" value="0.05"/></label>
<div class="btns">
<button id="resetBtn" type="button">Reset to Preset</button><span></span>
<a id="dlPng" class="dl primary" href="#">Export PNG</a><a id="dlJson" class="dl" href="#">Export JSON</a>
</div>
<div class="stats" id="stats" role="status" aria-live="polite">Integrating recurrent network on CPU...</div>
</aside>
<main><img id="preview" alt="mindfork simulation"/></main>
<script>
const ids=["preset","coupling","plasticity","gain","noise"];
const keys=["coupling","plasticity","gain","noise"];
const el=Object.fromEntries(ids.map(k=>[k,document.getElementById(k)]));
let touched={coupling:false,plasticity:false,gain:false,noise:false};
const dec={coupling:2,plasticity:2,gain:2,noise:2};
function q(){const p=new URLSearchParams({preset:el.preset.value});
 for(const k of keys) if(touched[k]) p.set(k,el[k].value);
 return p.toString();}
function fmt(v,k){return v===null||v===undefined?"n/a":(typeof v==="number"?v.toFixed(k):String(v));}
const stats = document.getElementById("stats");
const preview = document.getElementById("preview");
const png = document.getElementById("dlPng");
const jsonLink = document.getElementById("dlJson");
let revision = 0;
let timer;
let pending;

function showResults(d) {
  const p=d.parameters;
    for(const k of keys) if(!touched[k]) el[k].value=p[k];
    let lines=["PRESET: "+d.preset,"UNITS: "+d.n_units+"   TIME: "+fmt(d.seconds,2)+" s",
     "COUPLING: "+fmt(p.coupling,2)+"   PLASTICITY: "+fmt(p.plasticity,2),
     "GAIN: "+fmt(p.gain,2)+"   NOISE: "+fmt(p.noise,2)];
    for(const k in d){ if(typeof d[k]==="number" && k!=="seconds" && k!=="n_units" && k!=="steps") lines.push(k.toUpperCase().replace(/_/g," ")+": "+fmt(d[k],3)); }
    lines.push("REGIME: "+d.regime);
    stats.textContent=lines.join("\n");
}

// One generation owns the numbers, the preview and both download URLs.
async function loadResult(query, version) {
  pending = new AbortController();
  try {
    const response = await fetch("/api/analyze?" + query, {signal: pending.signal});
    const data = await response.json();
    if (version !== revision) return;
    if (!response.ok || data.error) throw new Error(data.error || "Analysis failed.");
    const image = new Image();
    image.src = "/api/render.png?" + query;
    await image.decode();
    if (version !== revision) return;
    showResults(data);
    preview.src = image.src;
    preview.hidden = false;
    png.href = image.src + "&download=1";
    jsonLink.href = "/api/analysis.json?" + query;
    for (const link of [png, jsonLink]) link.removeAttribute("aria-disabled");
  } catch (error) {
    if (version === revision) {
      stats.textContent = "Preview unavailable. " + error.message;
    }
  } finally {
    if (version === revision) {
      pending = null;
      stats.removeAttribute("aria-busy");
    }
  }
}

function refresh(){
 for(const k of keys) document.getElementById("v_"+k).textContent=touched[k]?Number(el[k].value).toFixed(dec[k]):"preset";
  const version = ++revision;
  clearTimeout(timer);
  if (pending) pending.abort();
  for (const link of [png, jsonLink]) {
    link.removeAttribute("href");
    link.setAttribute("aria-disabled", "true");
  }
  preview.hidden = true;
  stats.setAttribute("aria-busy", "true");
  stats.textContent = "Updating preview…";
  timer = setTimeout(() => loadResult(q(), version), 120);
}

function resetControls() {
  for (const key in touched) {
    touched[key] = false;
    el[key].value = el[key].defaultValue;
  }
  refresh();
}
for (const key of ids) {
  el[key].addEventListener("input", () => {
    if (key === "preset") {
      resetControls();
    } else {
      touched[key] = true;
      refresh();
    }
  });
}
document.getElementById("resetBtn").onclick = resetControls;
refresh();
</script></body></html>"""


def studio_html() -> str:
    """Return the studio page with the preset options filled in."""
    options = "\n".join(f'<option value="{p.preset_id}">{p.title}</option>' for p in list_presets())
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
            render_frame(res, 960, 600).save(buf, format="PNG")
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
