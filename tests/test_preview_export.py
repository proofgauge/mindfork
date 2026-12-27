"""Use five synthetic points to exercise drawing and file publication."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageSequence

from mindfork import cli, renderer, studio


@pytest.fixture
def sample(monkeypatch):
    points = np.array([[0, 0], [1, 1], [2, 1], [2, 0], [3, 0]])
    result = SimpleNamespace(
        preset=studio.list_presets()[0],
        t=np.linspace(0, 79.8, 5),
        extra={"proj_a": points, "proj_b": -points},
        curves={"weight_divergence": np.linspace(0, 1, 5), "basin_separation": np.linspace(0, .5, 5)},
        metrics={"weight_divergence": 1, "basin_separation": .5, "phi_mip": 0},
        regime="SYNTHETIC EXAMPLE",
        labels={"a": "PATH A", "b": "PATH B"},
    )
    for module in (cli, studio):
        monkeypatch.setattr(module, "simulate", lambda *args: result)
        monkeypatch.setattr(module, "telemetry", lambda _: {"seed": 7})
    return result


def test_frame_zero_shows_only_the_initial_point():
    assert [renderer._prefix(5, i / 4) for i in range(5)] == [1, 2, 3, 4, 5]
    img = Image.new("L", (11, 11))
    ax = renderer.Axes((0, 0, 10, 10), (0, 1), (0, 1))
    renderer._line(ImageDraw.Draw(img), ax, [0, 1], [0, 1], 255, 1, upto=0)
    assert img.getbbox() == (0, 10, 1, 11)


def test_studio_and_cli_export_the_same_partial_chart(sample, tmp_path):
    sent = []
    request = SimpleNamespace(
        path="/api/render.png?progress=0.25&download=1",
        _send=lambda status, mime, body, filename: sent.append((status, mime, body, filename)),
    )
    studio.StudioHandler.do_GET(request)
    status, mime, payload, filename = sent[0]
    assert (status, mime, filename) == (200, "image/png", sample.preset.preset_id + ".png")
    out = tmp_path / "sub" / "frame.PNG"
    assert cli.main(["render", "--progress", "0.25", "-o", str(out)]) == 0
    assert out.read_bytes() == payload
    with Image.open(out) as partial:
        assert partial.tobytes() != renderer.render_frame(sample).tobytes()


@pytest.mark.parametrize("size", [(320, 180), (640, 100), (960, 600)])
def test_tiny_and_wide_charts_keep_ticks_and_legend_separate(sample, size, monkeypatch):
    draw_text = ImageDraw.ImageDraw.text
    labels = {}

    def measure(draw, pos, text, *args, **kw):
        box = draw.textbbox(pos, text, font=kw["font"], anchor=kw.get("anchor"))
        assert 0 <= box[0] < box[2] <= draw._image.width, text
        assert 0 <= box[1] < box[3] <= draw._image.height, text
        labels[text] = box
        return draw_text(draw, pos, text, *args, **kw)

    monkeypatch.setattr(ImageDraw.ImageDraw, "text", measure)
    assert renderer.render_frame(sample, *size, progress=.5).size == size
    assert labels["PC 1"][3] < labels["PATH A"][1]
    assert labels["mindfork"][2] < next(b[0] for s, b in labels.items() if s.startswith("recurrent "))
    assert "79.8" in labels


@pytest.mark.parametrize("value", ["nan", "-0.1", "1.01"])
def test_bad_progress_preserves_prior_output(value, tmp_path):
    out = tmp_path / "final.png"
    out.write_bytes(b"prior")
    with pytest.raises(ValueError):
        studio.parse_params({"progress": [value]})
    with pytest.raises(SystemExit) as exc:
        cli.main(["render", "--progress", value, "-o", str(out)])
    assert exc.value.code == 2 and out.read_bytes() == b"prior"


def test_partial_write_and_wrong_format_leave_report_intact(sample, tmp_path, monkeypatch):
    out = tmp_path / "run.json"
    out.write_bytes(b"prior")

    def interrupted(path, *args, **kw):
        path.write_bytes(b"partial")
        raise OSError("disk full")

    monkeypatch.setattr(Path, "write_text", interrupted)
    for command in ("simulate", "render", "demo", "sheet"):
        with pytest.raises(SystemExit) as exc:
            cli.main([command, "-o", str(out)])
        assert exc.value.code == 2 and out.read_bytes() == b"prior"
        assert list(tmp_path.iterdir()) == [out]


def test_summary_does_not_follow_symlinks(sample, tmp_path):
    out = tmp_path / "summary.json"
    original = tmp_path / "original"
    original.write_bytes(b"prior")
    try:
        out.symlink_to(original)
    except OSError:
        pytest.skip("Symlinks unavailable")
    with pytest.raises(SystemExit) as exc:
        cli.main(["simulate", "-o", str(out)])
    assert exc.value.code == 2 and original.read_bytes() == b"prior"


def test_gif_preserves_first_and_last_frames_and_dwell(tmp_path, monkeypatch):
    a = Image.new("RGB", (24, 12), "red")
    b = Image.new("RGB", (24, 12), "blue")
    monkeypatch.setattr(renderer, "demo_frames", lambda: [a, b, b, b])
    target = tmp_path / "preview.gif"
    assert renderer.render_demo_gif(target) == target
    with Image.open(target) as gif:
        frames = [(f.convert("RGB").getpixel((0, 0)), f.info["duration"]) for f in ImageSequence.Iterator(gif)]
    assert frames[0][0] == (255, 0, 0) and frames[-1][0] == (0, 0, 255)
    assert sum(delay for _, delay in frames) == 400
