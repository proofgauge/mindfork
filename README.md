# mindfork

**Computational neuroscience and dynamical systems simulator: attractor bifurcation, global workspace ignition and integrated information (Phi).**

`mindfork` integrates small continuous-time recurrent networks (`N = 16` units, classical RK4) on the
CPU with pure Python + NumPy. It studies how Hebbian plasticity shapes attractor landscapes, how a
recurrent workspace hub produces a nonlinear all-or-none ignition, and how much information a network
integrates beyond its parts, measured by a Gaussian integrated-information proxy `Phi_MI`.

![mindfork demo: twin attractor bifurcation, global workspace ignition and integrated information sweep](docs/demo.gif)

## Proof sheet

![mindfork proof sheet: six computational neuroscience presets](docs/proof-sheet.png)

## Models

- **Continuous-time recurrent rate network.** `tau dx/dt = -x + tanh(J W x + I(t)) + noise`, integrated
  with RK4 and vectorised NumPy updates. Every preset runs in well under a second.
- **Hebbian plasticity with weight decay.** `dW/dt = eta (x x^T) - lambda W`. Repeated structured input
  deepens attractor wells, measured by the continuous Hopfield-style energy `E = -1/2 x^T W x`.
- **Twin-network attractor bifurcation.** Two networks start from identical weights `W_0` and the same
  initial state. They receive slightly different structured input streams, and Hebbian plasticity
  drives them into distinct stable attractor basins. Basin separation is measured by relaxing identical
  probe states on each final weight matrix and comparing the endpoints.
- **Global workspace ignition.** Three sensory modules (4 units each) are coupled bottom-up and
  top-down to a 4-unit recurrent workspace hub with a sigmoid transfer function. Below a critical
  stimulus gain `g_c` the workspace stays silent; above `g_c` it ignites and broadcasts.
- **Integrated information proxy `Phi_MI`.** Following Barrett & Seth (2011), the stochastic
  interaction of a bipartition `{A, B}` is written in Gaussian mutual-information form as
  `SI = I(X_t; X_t+1) - I(A_t; A_t+1) - I(B_t; B_t+1) + I(A_t+1; B_t+1)`. `Phi_MI` is the minimum of
  `SI` over a fixed deterministic set of 16 balanced bipartitions (the minimum information
  partition), normalised by `N/2 - 1`. One evaluation takes a few milliseconds.

## Presets

| Preset | What it shows |
| --- | --- |
| `twin-attractor-fork` | Two identical networks diverge into distinct attractor basins under different Hebbian input streams |
| `global-workspace-ignition` | Sub-threshold decay versus supra-threshold workspace ignition, with the ignition curve and `g_c` |
| `integrated-info-phi-sweep` | `Phi_MI` as inter-module coupling `J` grows from disconnected modules |
| `hebbian-trait-crystallization` | Repeated patterns deepen attractor wells; relaxed probes settle into the stored patterns |
| `modular-vs-integrated-net` | Modular network versus recurrently integrated network: `Phi_MI` and connectivity |
| `perturbation-resilience` | Impulse perturbation: the crystallized attractor recovers, the untrained network does not |

## Install

```bash
pip install .
```

## CLI

```bash
mindfork list
mindfork render --preset twin-attractor-fork -o twin.png
mindfork simulate --preset global-workspace-ignition --trajectory
mindfork sheet -o docs/proof-sheet.png
mindfork demo -o docs/demo.gif
mindfork studio --port 8765
```

Common overrides: `--coupling`, `--plasticity`, `--gain`, `--noise`, `--seed`.

### Export a sequence of stills from one synthetic run

Keep the preset and seed fixed. Use `render --progress` to reveal the
first point, part of the curves or the entire plot. For example, these
commands create two stills and one matching trajectory file.

```sh
mindfork render --seed 23 --progress 0.25 -o build/quarter.png
mindfork render --seed 23 --progress 1 -o build/final.png
mindfork simulate --seed 23 --trajectory -o build/run.json
```

The fraction runs from 0 to 1, with 1 as the default. Each curve uses
the nearest sample between its first and last indices. Curves with
different sample counts advance independently. The fraction controls
the drawing only. The axes, reference markers and summary describe the
full run. A partial PNG is labelled accordingly. The JSON still covers
the entire run, including both endpoints. For quick checks, use
`mindfork simulate --seed 23 -o -` to write the summary to stdout.

Use 960 × 600 or larger for text. Thumbnails are reduced from a larger
layout. Extra-wide canvases include margins so the plots retain their
shape. Use `.png` for stills and sheets, `.gif` for the demo and
`.json` for data. A conflicting extension or a symbolic link at the
output name is rejected. Exports write a temporary file beside the
destination and replace the previous file only after a successful
write. Leave room for both files and avoid simultaneous writers.

## Studio

`mindfork studio` starts a dark local web UI with a preset selector and sliders for recurrent
coupling, Hebbian plasticity, input gain and noise, plus one-click PNG and JSON export.

Choose a preset to load its slider positions and seed immediately.
On the first preset, set **Random seed** to 23 and **Curve reveal** to
25% to match `quarter.png` above. **Export PNG** uses the selected
fraction. **Export JSON** keeps the full trajectory. Compute time is the
elapsed time for the summary request, separate from the plot's time axis.
The local PNG endpoint accepts the same fraction as the CLI, for example
`/api/render.png?seed=23&progress=0.25`.

Both exports download files while Studio stays open with the same seed,
sliders and preview. For the first preset the suggested names are
`twin-attractor-fork.png` and `twin-attractor-fork-analysis.json`.
Other presets use their own IDs. The browser may add a suffix if a file
already exists.

## Python API

```python
from mindfork import simulate, telemetry

result = simulate("integrated-info-phi-sweep")
print(telemetry(result))
```

## Development

```bash
pip install -e ".[dev]"
ruff check .
pytest
```

## References

- J. J. Hopfield (1984). Neurons with graded response have collective computational properties like those of two-state neurons. *PNAS*.
- S. Dehaene, M. Kerszberg, J.-P. Changeux (1998). A neuronal model of a global workspace in effortful cognitive tasks. *PNAS*.
- A. B. Barrett, A. K. Seth (2011). Practical measures of integrated information for time-series data. *PLoS Computational Biology*.

## Check the integration proxy on a known case

```python
import math
import numpy as np
from mindfork.dynamics import phi_from_covariances

r = 0.7
cross = np.array([[0, r], [r, 0]])
phi, scores, index = phi_from_covariances(np.eye(2), np.eye(2), cross)
assert len(scores) == 1 and index == 0
assert math.isclose(phi, -math.log1p(-r*r))  # 0.6733445533 nats
```

The two present variables are independent, as are the two future variables. Each predicts only its partner at the next step. There is one equal split and the joint conditional covariance is (1 − r²) times the identity. Its determinant gives the independent check above.

`balanced_bipartitions` requires an even number of units. It returns up to the requested count, capped at the number of distinct equal splits after identifying complements. The normalization denominator is `max(1, N/2 - 1)`. The default 16-unit experiment samples 16 cuts and therefore reports a minimum over that set only. This is a Gaussian network statistic. It cannot establish consciousness.

```bash
python -m mindfork simulate --preset integrated-info-phi-sweep --seed 23 --trajectory -o build/sweep.json
python -m pytest -q tests/test_partitions.py
```

The export records the seed, partition count and up to 400 time indices including the first and last sample. The same indices select every trajectory, projection and time curve. The independent coupling sweep keeps its own axis.

## Check perturbation recovery

```bash
python -m mindfork simulate --preset perturbation-resilience --trajectory -o response.json
python -m pytest -W error tests/test_resilience.py
```

The distance is the smaller root-mean-square error to the bipolar target
or its negative, measured before and after the impulse. The threshold is
10 percent of the peak distance in the first 20 post-impulse samples.
Recovery starts at the first sample that stays below this threshold
through the rest of the recorded run. Times are relative to the impulse.

With seed 13, the trained run recovers after 2.35 time units. The untrained
run does not recover within 19.95 units. A missing recovery has a JSON
time of `null` and a false `recovery_observed_*` flag. In Python the time
field holds the observation limit in that case. Exports with room for
three or more samples always include the impulse and both endpoints.

The integration sweep reports the scaled coupling passed to the network
constructor. For example, `--coupling 2` sweeps from 0 to 5. The stability
rescaling of the resulting connectivity matrix still applies.

## License

MIT (c) 2026 proofgauge

### Checking the Studio preview

Run `mindfork studio` and open the local URL printed by the command.
The preview, readings and downloads update together. Studio clears both
download links and their filenames while an update is pending, when the
seed is invalid or if the preview fails. **Retry preview** keeps the current edits
after an error. **Reset to Preset** restores the original controls, seed
and full plot. On narrow screens, use **Settings** and **Preview** to
move between sections.

Run `python -m pytest -q tests/test_studio_page.py tests/test_preview_export.py tests/test_download_links.py`
with Node.js on PATH to check the served script, layout, file protection,
matching CLI and Studio frames and agreement between browser filenames
and HTTP responses. The download link tests use local mocks.

To check the layout locally, start `mindfork studio` on the loopback address.
With Node.js, Playwright and the chosen browser installed, run a command below in a
second terminal. Set `STUDIO_URL` to the local URL printed by Studio.
The test checks eight widths from 320 to 1280 pixels, editing, retry,
reset, the actual PNG and JSON files and preservation of the edited
preview after each download. Chromium is the default and
accepts `CHROMIUM_PATH`. Playwright is only needed for this test.

```sh
node tests/check-studio.cjs "$STUDIO_URL"
STUDIO_BROWSER=webkit node tests/check-studio.cjs "$STUDIO_URL"
STUDIO_BROWSER=firefox node tests/check-studio.cjs "$STUDIO_URL"
```

### Comparing independent trials

The twin example evaluates the same 16 probes at every tenth saved state
and once more at the final weights. Each probe runs for all 150 steps.
The workspace sweep processes up to 64 gains together and averages the
last 40 of 320 steps for each gain. Changing the batch size does not change
the time step, the number of probes or the gain grid. As with other
floating-point calculations, small differences can occur between platforms.

Run `python -m pytest -q tests/test_batched_trials.py` to compare batches
with individual integrations, including the transition from one batch to
the next.
