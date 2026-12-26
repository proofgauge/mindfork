"""Tests for mindfork."""

from __future__ import annotations

import json
import threading
import time
import urllib.error
import urllib.request

import numpy as np
import pytest
from PIL import Image

from mindfork import __version__, simulate, telemetry
from mindfork.cli import main
from mindfork.dynamics import (
    SimOverrides,
    balanced_bipartitions,
    ignition_threshold,
    low_overlap_patterns,
    phi_mip,
    rk4_step,
    topology_weights,
    trajectory_json,
    workspace_sweep,
)
from mindfork.presets import PRESET_ORDER, get_preset, list_presets
from mindfork.renderer import demo_frames, render_frame, render_preset
from mindfork.studio import create_server, parse_params, studio_html

EXPECTED = (
    "twin-attractor-fork",
    "global-workspace-ignition",
    "integrated-info-phi-sweep",
    "hebbian-trait-crystallization",
    "modular-vs-integrated-net",
    "perturbation-resilience",
)


def test_version_and_presets():
    assert __version__ == "1.0.0"
    assert PRESET_ORDER == EXPECTED
    assert [p.preset_id for p in list_presets()] == list(EXPECTED)
    assert all(p.n_units == 16 for p in list_presets())
    with pytest.raises(KeyError):
        get_preset("unknown-preset")


@pytest.mark.parametrize("preset", EXPECTED)
def test_every_preset_runs_fast_and_is_finite(preset):
    t0 = time.perf_counter()
    res = simulate(preset)
    assert time.perf_counter() - t0 < 3.0
    assert res.traj_a.shape[1] == 16
    assert np.all(np.isfinite(res.traj_a))
    assert res.regime
    data = telemetry(res)
    json.dumps(data)
    json.dumps(trajectory_json(res))
    assert data["preset"] == preset


def test_rk4_matches_exponential_decay():
    x = np.array([1.0])
    for _ in range(100):
        x = rk4_step(x, lambda y: -y, 0.01)
    assert abs(x[0] - np.exp(-1.0)) < 1e-9


def test_twin_networks_start_identical_and_bifurcate():
    res = simulate("twin-attractor-fork")
    assert res.metrics["initial_weight_difference"] == 0.0
    assert res.curves["basin_separation"][0] < 0.05
    assert res.metrics["basin_separation"] > 0.4
    assert res.metrics["weight_divergence"] > 0.3
    assert res.regime == "DISTINCT ATTRACTOR BASINS"
    assert res.metrics["overlap_a_stream_a"] > 0.9
    assert res.metrics["overlap_b_stream_b"] > 0.9


def test_twin_without_plasticity_does_not_split_weights():
    res = simulate("twin-attractor-fork", SimOverrides(plasticity=0.0))
    assert res.metrics["weight_divergence"] < 1e-9


def test_workspace_ignition_is_all_or_none():
    res = simulate("global-workspace-ignition")
    gc = res.metrics["ignition_threshold"]
    assert 0.2 < gc < 1.0
    assert res.metrics["workspace_sub_final"] < 0.2
    assert res.metrics["workspace_supra_final"] > 0.5
    assert res.regime == "GLOBAL IGNITION"
    gains = np.linspace(0.0, 1.6, 17)
    resp = workspace_sweep(1.0, gains)
    assert resp[0] < 0.1 and resp[-1] > 0.9
    assert np.max(np.diff(resp)) > 0.4  # sharp threshold transition
    assert abs(ignition_threshold(gains, resp) - gc) < 0.11


def test_phi_bipartitions_are_balanced_and_fast():
    masks = balanced_bipartitions(16)
    assert masks.shape == (16, 16)
    assert np.all(masks.sum(1) == 8)
    rng = np.random.default_rng(0)
    traj = rng.normal(size=(1500, 16))
    phi_mip(traj)
    t0 = time.perf_counter()
    phi_mip(traj)
    assert time.perf_counter() - t0 < 0.05


def test_phi_near_zero_for_independent_units():
    rng = np.random.default_rng(1)
    traj = rng.normal(size=(4000, 16))
    assert phi_mip(traj) < 0.02


def test_phi_sweep_increases_with_coupling():
    res = simulate("integrated-info-phi-sweep")
    phis = res.sweep["phi"]
    assert phis[0] < 0.02
    assert res.metrics["phi_mip"] > 5 * max(res.metrics["phi_modular"], 1e-3)
    assert res.metrics["phi_peak_coupling"] > 0.5
    assert phis[-1] > phis[0]


def test_integrated_phi_exceeds_modular_phi():
    res = simulate("modular-vs-integrated-net")
    assert res.metrics["phi_integrated"] > res.metrics["phi_modular"]
    assert res.regime == "INTEGRATED PHI HIGHER"
    rng = np.random.default_rng(9)
    w_mod = topology_weights(rng, 16, 0.0, "modular")
    mods = np.repeat(np.arange(4), 4)
    cross = mods[:, None] != mods[None, :]
    assert np.all(w_mod[cross] == 0.0)


def test_low_overlap_patterns():
    pats = low_overlap_patterns(np.random.default_rng(3), 16, 3)
    gram = np.abs(pats @ pats.T / 16)
    np.fill_diagonal(gram, 0.0)
    assert gram.max() <= 0.25 + 1e-9


def test_hebbian_crystallization_deepens_wells():
    res = simulate("hebbian-trait-crystallization")
    depth = res.curves["well_depth"]
    assert depth[-1] > depth[0] + 1.0
    assert res.metrics["pattern_alignment"] > 0.9
    assert res.metrics["probe_recall_fraction"] > 0.9
    assert res.regime == "CRYSTALLIZED ATTRACTORS"


def test_perturbation_recovery_of_crystallized_attractor():
    res = simulate("perturbation-resilience")
    m = res.metrics
    assert m["perturbation_displacement"] > 0.5
    assert m["return_distance_crystallized"] < 0.2
    assert m["return_distance_untrained"] > m["return_distance_crystallized"] + 0.3
    assert m["recovery_time_crystallized"] < m["recovery_time_untrained"]
    assert res.regime == "BASIN RESTORED"


def test_overrides_and_seed_change_results():
    a = simulate("integrated-info-phi-sweep", seed=3)
    b = simulate("integrated-info-phi-sweep", seed=4)
    assert not np.allclose(a.sweep["phi"], b.sweep["phi"])
    c = simulate("global-workspace-ignition", SimOverrides(gain=0.2))
    assert c.metrics["gain_supra"] < simulate("global-workspace-ignition").metrics["gain_supra"]


@pytest.mark.parametrize("preset", EXPECTED)
def test_render_each_preset(preset):
    img = render_preset(preset, 640, 400)
    assert img.size == (640, 400)
    arr = np.asarray(img)
    assert arr.std() > 5


def test_render_progress_frames_differ():
    res = simulate("twin-attractor-fork")
    a = np.asarray(render_frame(res, 480, 270, progress=0.2))
    b = np.asarray(render_frame(res, 480, 270, progress=1.0))
    assert np.any(a != b)


def test_demo_frames_format():
    frames = demo_frames(12)
    assert len(frames) >= 12
    assert all(isinstance(f, Image.Image) and f.size == (480, 270) for f in frames)


def test_cli_list_simulate_render(tmp_path, capsys):
    assert main(["list"]) == 0
    out = capsys.readouterr().out
    assert all(p in out for p in EXPECTED)
    assert main(["simulate", "--preset", "global-workspace-ignition"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["regime"] == "GLOBAL IGNITION"
    png = tmp_path / "nested" / "frame.png"
    assert main(["render", "--preset", "perturbation-resilience", "-o", str(png), "--width", "480",
                 "--height", "300"]) == 0
    with Image.open(png) as image:
        assert image.size == (480, 300)
    js = tmp_path / "traj.json"
    assert main(["simulate", "--preset", "twin-attractor-fork", "--trajectory", "-o", str(js)]) == 0
    assert "trajectory_a" in json.loads(js.read_text())


def test_cli_sheet_and_demo(tmp_path):
    sheet = tmp_path / "sheet.png"
    assert main(["sheet", "-o", str(sheet)]) == 0
    with Image.open(sheet) as image:
        assert image.size[0] > 2000
    gif = tmp_path / "demo.gif"
    assert main(["demo", "-o", str(gif)]) == 0
    with Image.open(gif) as image:
        assert image.size == (480, 270)
    assert gif.stat().st_size < 8_000_000


def test_cli_rejects_unknown_preset():
    with pytest.raises(SystemExit):
        main(["simulate", "--preset", "nope"])


def test_studio_html_and_params():
    html = studio_html()
    assert "MINDFORK STUDIO" in html
    assert all(p in html for p in EXPECTED)
    prm = parse_params({"preset": ["twin-attractor-fork"], "coupling": ["9"], "noise": ["-1"]})
    assert prm["coupling"] == 3.0 and prm["noise"] == 0.0
    assert prm["gain"] is None
    with pytest.raises(KeyError):
        parse_params({"preset": ["bad"]})


def test_studio_endpoints():
    server = create_server("127.0.0.1", 0)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{port}"
    try:
        page = urllib.request.urlopen(base + "/", timeout=10).read().decode()
        assert "mindfork" in page
        png = urllib.request.urlopen(base + "/api/render.png?preset=modular-vs-integrated-net", timeout=20)
        assert png.headers["Content-Type"] == "image/png"
        assert png.read(8) == b"\x89PNG\r\n\x1a\n"
        png.close()
        data = json.loads(urllib.request.urlopen(
            base + "/api/analyze?preset=perturbation-resilience&gain=1.0", timeout=20).read())
        assert data["regime"] == "BASIN RESTORED" and "seconds" in data
        js = urllib.request.urlopen(base + "/api/analysis.json?preset=twin-attractor-fork&download=1",
                                    timeout=20)
        assert "attachment" in js.headers["Content-Disposition"]
        assert "curves" in json.loads(js.read())
        with pytest.raises(urllib.error.HTTPError) as err:
            urllib.request.urlopen(base + "/api/analyze?preset=bad", timeout=10)
        with err.value as response:
            assert response.code == 400
        with pytest.raises(urllib.error.HTTPError) as err:
            urllib.request.urlopen(base + "/missing", timeout=10)
        with err.value as response:
            assert response.code == 404
    finally:
        server.shutdown()
        server.server_close()
