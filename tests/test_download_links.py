"""Run the actual Studio script without making requests or rendering a frame."""

import io
import json
import re
import shutil
import subprocess
from types import SimpleNamespace
from urllib.parse import parse_qs, urlsplit

import pytest

from mindfork import studio

_BROWSER = """
const elements = {};
const get = id => elements[id] ??= {
  validity: {valid: true},
  addEventListener(event, fn) { this[event] = fn; },
  setAttribute(key, value) { this[key] = String(value); },
  removeAttribute(key) { delete this[key]; }
};
const document = {getElementById: get};
function selectPreset(index) {
  const preset = get("preset");
  preset.value = names[index];
  preset.selectedOptions = [{textContent: names[index],
    dataset: {seed:"7", noise:"0", gain:"1", plasticity:"0", coupling:"1"}}];
}
selectPreset(0);
let update, fail = false;
const setTimeout = fn => { update = fn; };
const clearTimeout = () => { update = null; };
const fetch = async () => ({
  ok: !fail, json: async () => fail ? {error:"failed"} : {parameters:{}}
});
let decode = async () => {};
class Image { decode() { return decode(); } }
function links() {
  return ["dlPng", "dlJson"].map(id => {
    const a = get(id);
    return [a.href ?? null, a.download ?? null, a["aria-disabled"] ?? null];
  });
}
"""

_EXERCISE = """
(async () => {
  const states = {initial:links()};
  await update();
  states.first = links();

  // Finish the previous image only after the new preset has been published.
  get("progress").value = "10";
  get("progress").input();
  states.pending = links();
  let release;
  decode = () => new Promise(done => { release = done; });
  const slow = update();
  await new Promise(done => setImmediate(done));
  selectPreset(1);
  get("preset").input();
  decode = async () => {};
  await update();
  states.second = links();
  release();
  await slow;
  states.late = links();

  get("seed").validity.valid = false;
  get("seed").input();
  states.invalid = links();
  get("seed").validity.valid = true;
  get("seed").value = "23";
  get("progress").value = "25";
  get("progress").input();
  fail = true;
  await update();
  states.analysisError = links();
  fail = false;
  decode = async () => { throw Error("image failed"); };
  get("retryBtn").onclick();
  await update();
  states.imageError = links();
  decode = async () => {};
  get("retryBtn").onclick();
  await update();
  states.partial = links();
  console.log(JSON.stringify(states));
})().catch(error => { console.error(error); process.exitCode = 1; });
"""


@pytest.fixture(scope="module")
def states():
    executable = shutil.which("node")
    if not executable:
        pytest.skip("Node.js is required to execute the served script")
    page = studio.studio_html()
    names = re.findall(r'<option value="([^"]+)"', page)[:2]
    script = page.split("<script>", 1)[1].split("</script>", 1)[0]
    program = f"const names = {json.dumps(names)};\n" + _BROWSER + script + _EXERCISE
    run = subprocess.run([executable, "-"], input=program, text=True, capture_output=True)
    assert run.returncode == 0, run.stderr
    return json.loads(run.stdout)


def test_initial_markup_has_no_placeholder_downloads():
    tags = re.findall(r'<a [^>]*id="dl(?:Png|Json)"[^>]*>', studio.studio_html())
    assert len(tags) == 2
    for tag in tags:
        assert 'aria-disabled="true"' in tag
        assert "href=" not in tag and "download=" not in tag


@pytest.mark.parametrize("stage", ["initial", "pending", "invalid", "analysisError", "imageError"])
def test_inactive_exports_have_neither_destination_nor_name(states, stage):
    assert states[stage] == [[None, None, "true"], [None, None, "true"]]


def test_latest_preset_owns_both_names_even_after_late_decode(states):
    for index, stage in enumerate(("first", "second")):
        name = studio.PRESET_ORDER[index]
        assert [link[1] for link in states[stage]] == [f"{name}.png", f"{name}-analysis.json"]
    assert states["late"] == states["second"]


def test_retry_uses_edited_settings_and_http_filenames(states, monkeypatch):
    monkeypatch.setattr(studio, "_run", lambda query: (studio.parse_params(query), object(), 0.0))
    monkeypatch.setattr(studio, "trajectory_json", lambda result: {})
    frame = SimpleNamespace(save=lambda buffer, **kwargs: buffer.write(b"PNG"))
    monkeypatch.setattr(studio, "render_frame", lambda *args, **kwargs: frame)
    name = studio.PRESET_ORDER[1]
    for url, filename, disabled in states["partial"]:
        assert disabled is None
        request = urlsplit(url)
        query = parse_qs(request.query)
        assert query["preset"] == [name] and query["seed"] == ["23"]
        if request.path == "/api/render.png":
            assert query["progress"] == ["0.25"] and query["download"] == ["1"]
            assert filename == f"{name}.png"
        else:
            assert request.path == "/api/analysis.json" and "progress" not in query
            assert filename == f"{name}-analysis.json"

        headers = {}
        handler = object.__new__(studio.StudioHandler)
        handler.path = url
        handler.wfile = io.BytesIO()
        handler.send_response = lambda status: None
        handler.send_header = headers.__setitem__
        handler.end_headers = lambda: None
        handler.do_GET()
        assert headers["Content-Disposition"] == f'attachment; filename="{filename}"'
