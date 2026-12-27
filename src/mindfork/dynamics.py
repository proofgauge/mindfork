"""Recurrent attractor dynamics, Hebbian plasticity, global-workspace ignition and a Phi proxy.

All models are continuous-time rate networks

    tau dx/dt = -x + f(J W x + I(t)) + noise,

integrated with classical fourth-order Runge-Kutta (RK4) and vectorised NumPy updates.
Hebbian plasticity with weight decay follows  dW/dt = eta (x x^T) - lambda W.

The integrated-information proxy Phi_MI follows Barrett & Seth (2011): the time-lagged
Gaussian mutual information I(X_t ; X_t+1) of the whole network minus the sum of the
same quantity over the two halves of its minimum information partition (MIP).  The MIP
is searched over a fixed, deterministic set of 16 balanced bipartitions, so one
evaluation takes well under a millisecond.
"""

from __future__ import annotations

import functools
import math
from dataclasses import dataclass, field
from itertools import combinations, islice

import numpy as np

from mindfork.presets import PresetSpec, get_preset

N_UNITS = 16
TAU = 1.0
DT = 0.05
N_PARTITIONS = 16


@dataclass
class SimOverrides:
    """Optional parameter overrides (None keeps the preset value)."""

    coupling: float | None = None
    plasticity: float | None = None
    gain: float | None = None
    noise: float | None = None


@dataclass
class SimResult:
    """Everything a renderer or analysis needs for one simulated preset."""

    preset: PresetSpec
    params: dict[str, float]
    t: np.ndarray
    traj_a: np.ndarray  # primary trajectory (T, N)
    traj_b: np.ndarray | None  # secondary trajectory (twin / comparison)
    weights: np.ndarray  # connectivity shown in the graph view
    curves: dict[str, np.ndarray] = field(default_factory=dict)
    sweep_x: np.ndarray | None = None
    sweep: dict[str, np.ndarray] = field(default_factory=dict)
    metrics: dict[str, float] = field(default_factory=dict)
    regime: str = ""
    labels: dict[str, str] = field(default_factory=dict)
    extra: dict[str, np.ndarray] = field(default_factory=dict)
    seed: int | None = None


# --------------------------------------------------------------------------- helpers


def _params(spec: PresetSpec, ov: SimOverrides | None) -> dict[str, float]:
    p = {
        "coupling": spec.coupling,
        "plasticity": spec.plasticity,
        "gain": spec.gain,
        "noise": spec.noise,
    }
    if ov is not None:
        for k in p:
            v = getattr(ov, k)
            if v is not None:
                p[k] = float(v)
    if not all(np.isfinite(v) for v in p.values()):
        raise ValueError("model parameters must be finite")
    if p["noise"] < 0 or (spec.kind == "phi-sweep" and p["coupling"] < 0):
        raise ValueError("noise amplitudes and sweep coupling must be nonnegative")
    return p


def rk4_step(x: np.ndarray, f, dt: float) -> np.ndarray:
    """One classical Runge-Kutta step of x' = f(x)."""
    k1 = f(x)
    k2 = f(x + 0.5 * dt * k1)
    k3 = f(x + 0.5 * dt * k2)
    k4 = f(x + dt * k3)
    return x + dt * (k1 + 2.0 * k2 + 2.0 * k3 + k4) / 6.0


def rate_rhs(x: np.ndarray, w: np.ndarray, drive: np.ndarray) -> np.ndarray:
    """Right-hand side of the tanh rate model  tau dx/dt = -x + tanh(W x + I)."""
    return (-x + np.tanh(w @ x + drive)) / TAU


def bipolar_patterns(rng: np.random.Generator, n: int, k: int) -> np.ndarray:
    """k balanced bipolar (+-1) patterns of length n, returned as rows."""
    pats = []
    for _ in range(k):
        p = np.ones(n)
        p[: n // 2] = -1.0
        rng.shuffle(p)
        pats.append(p)
    return np.array(pats)


def low_overlap_patterns(
    rng: np.random.Generator, n: int, k: int, max_overlap: float = 0.25, tries: int = 200
) -> np.ndarray:
    """k bipolar patterns whose pairwise absolute overlap does not exceed max_overlap."""
    for _ in range(tries):
        pats = bipolar_patterns(rng, n, k)
        gram = np.abs(pats @ pats.T / n)
        np.fill_diagonal(gram, 0.0)
        if gram.max() <= max_overlap + 1e-9:
            return pats
    return pats


def hopfield_energy(x: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Continuous Hopfield-style energy  E = -1/2 x^T W x."""
    return -0.5 * np.einsum("...i,ij,...j->...", x, w, x)


def pca_projection(*arrays: np.ndarray | None) -> list[np.ndarray | None]:
    """Project arrays (rows are states) onto a joint 2-D PCA basis."""
    pooled = np.vstack([a for a in arrays if a is not None])
    mean = pooled.mean(axis=0)
    _, _, vt = np.linalg.svd(pooled - mean, full_matrices=False)
    comp = vt[:2].T.copy()
    for j in range(2):
        if comp[np.argmax(np.abs(comp[:, j])), j] < 0:
            comp[:, j] *= -1
    return [None if a is None else (a - mean) @ comp for a in arrays]


def participation_ratio(traj: np.ndarray) -> float:
    """Effective dimensionality (sum l)^2 / sum l^2 of the covariance eigenvalues."""
    c = np.atleast_2d(np.cov(np.asarray(traj).T))
    ev = np.clip(np.linalg.eigvalsh(c), 0.0, None)
    return float(ev.sum() ** 2 / max(float((ev**2).sum()), 1e-12))


def overlap(x: np.ndarray, pattern: np.ndarray) -> np.ndarray:
    """Normalised overlap m = <x, xi> / N between states and a bipolar pattern."""
    return np.asarray(x) @ pattern / len(pattern)


# --------------------------------------------------------------------------- Phi proxy


def _logdet(m: np.ndarray) -> np.ndarray:
    sign, val = np.linalg.slogdet(m)
    return np.where(sign > 0, val, -np.inf)


@functools.lru_cache(maxsize=8)
def balanced_bipartitions(n: int = N_UNITS, count: int = N_PARTITIONS) -> np.ndarray:
    """Fixed deterministic set of balanced bipartitions as boolean masks (count, n).

    The set contains the module-aligned cuts of a four-module layout (so that a
    modular network is always evaluated at a cut between its modules) together with
    evenly strided interleaved cuts, giving a representative sample of the
    bipartition space at negligible cost.
    """
    if n < 2 or n % 2 or count < 1:
        raise ValueError("need an even number of units >= 2 and a positive partition count")
    half = n // 2
    # Each cut and its complement are equivalent. Fix unit zero in A for counting.
    target = min(count, math.comb(n - 1, half - 1))
    masks: list[np.ndarray] = []
    keys: set[bytes] = set()

    def add(idx) -> None:
        m = np.zeros(n, bool)
        m[list(idx)] = True
        key = (m if m[0] else ~m).tobytes()
        if key not in keys:
            masks.append(m)
            keys.add(key)

    if n % 4 == 0:
        q = n // 4
        mods = [list(range(i * q, (i + 1) * q)) for i in range(4)]
        for other in mods[1:]:
            add(mods[0] + other)
    stride = 1
    while len(masks) < target and stride < n:
        for off in range(stride):
            order = [(off + i * stride) % n for i in range(n)]
            seen: list[int] = []
            for o in order:
                if o not in seen:
                    seen.append(o)
            seen += [o for o in range(n) if o not in seen]
            add(seen[:half])
            if len(masks) >= target:
                break
        stride += 1
    # Striding alone misses valid splits on small networks.
    if len(masks) < target:
        for rest in combinations(range(1, n), half - 1):
            add((0, *rest))
            if len(masks) == target:
                break
    # The cache shares this table across experiments. Back it with immutable bytes.
    return np.frombuffer(np.asarray(masks[:target]).tobytes(), dtype=bool).reshape(target, n)


def lag_covariances(traj: np.ndarray, reg: float = 1e-4):
    """Standardised lag-1 covariances (S_past, S_future, C_lag) of a trajectory (T, N)."""
    x = np.asarray(traj, float)
    if x.ndim != 2 or len(x) < 3 or not np.isfinite(x).all():
        raise ValueError("expected a finite T by N trajectory with at least three samples")
    if not math.isfinite(reg) or reg < 0:
        raise ValueError("covariance regularization must be finite and nonnegative")
    x = (x - x.mean(0)) / (x.std(0) + 1e-9)
    xp, xf = x[:-1], x[1:]
    n = x.shape[1]
    den = max(len(xp) - 1, 1)
    xp0, xf0 = xp - xp.mean(0), xf - xf.mean(0)
    sp = xp0.T @ xp0 / den + np.eye(n) * reg
    sf = xf0.T @ xf0 / den + np.eye(n) * reg
    c = xp0.T @ xf0 / den
    return sp, sf, c


def _subset_mi(joint: np.ndarray, n: int, masks: np.ndarray) -> np.ndarray:
    """Gaussian lag mutual information I(S_t ; S_t+1) for each subset mask (P, n)."""
    p_count = masks.shape[0]
    out = np.empty(p_count)
    for r in range(p_count):
        idx = np.where(masks[r])[0]
        both = np.concatenate([idx, idx + n])
        a = joint[np.ix_(idx, idx)]
        b = joint[np.ix_(idx + n, idx + n)]
        j = joint[np.ix_(both, both)]
        out[r] = 0.5 * (_logdet(a) + _logdet(b) - _logdet(j))
    return np.maximum(out, 0.0)


def _future_mi(sf: np.ndarray, masks: np.ndarray) -> np.ndarray:
    """Contemporaneous Gaussian mutual information I(A_t+1 ; B_t+1) for each bipartition."""
    out = np.empty(len(masks))
    for r, m in enumerate(masks):
        a, b = np.where(m)[0], np.where(~m)[0]
        both = np.concatenate([a, b])
        out[r] = 0.5 * (
            _logdet(sf[np.ix_(a, a)]) + _logdet(sf[np.ix_(b, b)]) - _logdet(sf[np.ix_(both, both)])
        )
    return np.maximum(out, 0.0)


def phi_from_covariances(sp: np.ndarray, sf: np.ndarray, c: np.ndarray) -> tuple[float, np.ndarray, int]:
    """Phi_MI from lag covariances over the fixed set of balanced bipartitions.

    For a bipartition {A, B} the integration is the stochastic interaction of
    Barrett & Seth (2011), written in mutual-information form:

        SI = I(X_t ; X_t+1) - I(A_t ; A_t+1) - I(B_t ; B_t+1) + I(A_t+1 ; B_t+1),

    i.e. the time-lagged mutual information of the whole network minus that of its
    parts, plus the contemporaneous mutual information between the parts (equal to
    H(A_t+1 | A_t) + H(B_t+1 | B_t) - H(X_t+1 | X_t)).  Phi_MI is the minimum of SI
    over the bipartitions (the minimum information partition), normalised by N/2 - 1.

    Returns (phi, integration per bipartition, index of the MIP).
    """
    sp, sf, c = (np.asarray(block, dtype=float) for block in (sp, sf, c))
    if sp.ndim != 2 or sp.shape[0] != sp.shape[1] or sp.shape != sf.shape or c.shape != sp.shape:
        raise ValueError("lag covariance blocks must be square and of equal size")
    n = sp.shape[0]
    masks = balanced_bipartitions(n)
    joint = np.block([[sp, c], [c.T, sf]])
    if not np.isfinite(joint).all() or not np.allclose(joint, joint.T, atol=1e-12, rtol=1e-10):
        raise ValueError("joint covariance must be finite and symmetric")
    try:
        np.linalg.cholesky(joint)
    except np.linalg.LinAlgError as exc:
        raise ValueError("joint covariance must be positive definite, check regularization") from exc
    whole = float(_subset_mi(joint, n, np.ones((1, n), bool))[0])
    part = _subset_mi(joint, n, masks) + _subset_mi(joint, n, ~masks)
    si = np.maximum(whole - part + _future_mi(sf, masks), 0.0)
    j = int(np.argmin(si))
    return float(si[j]) / max(n // 2 - 1, 1), si, j


def phi_mip(traj: np.ndarray) -> float:
    """Integrated-information proxy Phi_MI across the minimum information partition."""
    return phi_from_covariances(*lag_covariances(traj))[0]


def rolling_phi(traj: np.ndarray, win: int, n_eval: int = 12) -> np.ndarray:
    """Windowed Phi_MI evaluated at n_eval points and interpolated to every sample."""
    total = len(traj)
    if win < 3 or total < 3 or n_eval < 2:
        raise ValueError("need at least three samples, a window >= 3 and two evaluations")
    min_len = min(win, total, max(40, 3 * traj.shape[1]))
    idx = np.unique(np.linspace(min_len - 1, total - 1, n_eval).astype(int))
    vals = []
    for i in idx:
        seg = traj[max(0, i + 1 - win) : i + 1]
        vals.append(phi_mip(seg))
    return np.interp(np.arange(total), idx, vals)


# --------------------------------------------------------------------------- topologies


def module_ids(n: int = N_UNITS, n_modules: int = 4) -> np.ndarray:
    """Module index of every unit for a layout of equal contiguous modules."""
    return np.repeat(np.arange(n_modules), n // n_modules)


def topology_weights(
    rng: np.random.Generator, n: int, coupling: float, kind: str = "integrated"
) -> np.ndarray:
    """Linear connectivity for the integrated-information experiments.

    kind='modular': four modules with within-module coupling only.
    kind='integrated': modular base plus reciprocal between-module coupling.
    kind='feedforward': modular base plus one-directional between-module links.
    The spectral radius is rescaled to keep the linear dynamics stable.
    """
    mods = module_ids(n)
    same = mods[:, None] == mods[None, :]
    base = rng.normal(0.0, 1.0, (n, n))
    w = np.where(same, 0.8 + 0.15 * base, 0.0)
    inter = rng.normal(0.0, 1.0, (n, n))
    if kind == "integrated":
        w = w + np.where(same, 0.0, coupling * 0.45 * inter)
    elif kind == "feedforward":
        lower = mods[:, None] == mods[None, :] + 1
        w = w + np.where(lower, coupling * 0.9 * inter, 0.0)
    np.fill_diagonal(w, 0.0)
    rho = float(np.max(np.abs(np.linalg.eigvals(w))))
    if rho > 0.9:
        w *= 0.9 / rho
    return w


def linear_trajectory(
    w: np.ndarray, noise: float, steps: int, rng: np.random.Generator, leak: float = 0.5
) -> np.ndarray:
    """Discrete linear Gaussian dynamics  x_t+1 = (1 - leak) x_t + leak W x_t + noise."""
    n = w.shape[0]
    a = (1.0 - leak) * np.eye(n) + leak * w
    eps = noise * rng.normal(0.0, 1.0, (steps, n))
    x = rng.normal(0.0, 1.0, n)
    out = np.empty((steps, n))
    for t in range(steps):
        x = a @ x + eps[t]
        out[t] = x
    return out[steps // 10 :]


# --------------------------------------------------------------------------- Hebbian core


def hebbian_run(
    w0: np.ndarray,
    x0: np.ndarray,
    drives: np.ndarray,
    eta: float,
    decay: float,
    coupling: float = 1.0,
    record_every: int = 4,
    snapshots: bool = False,
) -> tuple[np.ndarray, np.ndarray, list[np.ndarray]]:
    """Integrate the rate network with Hebbian plasticity for prescribed drives (S, N).

    Returns (recorded states, recorded weight norm summary unused -> final weights, snapshots).
    """
    w = w0.copy()
    x = x0.copy()
    states, snaps = [], []
    for s in range(len(drives)):
        d = drives[s]
        wj = coupling * w
        x = rk4_step(x, lambda y, ww=wj, dd=d: rate_rhs(y, ww, dd), DT)
        w += DT * (eta * np.outer(x, x) - decay * w)
        np.fill_diagonal(w, 0.0)
        if s % record_every == 0:
            states.append(x.copy())
            if snapshots:
                snaps.append(w.copy())
    return np.array(states), w, snaps


def relax(x0: np.ndarray, w: np.ndarray, steps: int = 150) -> np.ndarray:
    """Relax probes (B, N) for one weight matrix or a stack of snapshots."""
    x = np.array(x0, float)
    wt = w.swapaxes(-1, -2)

    def rhs(y):
        return (-y + np.tanh(y @ wt)) / TAU

    for _ in range(steps):
        x = rk4_step(x, rhs, DT)
    return x


def _symmetric_init(rng: np.random.Generator, n: int, scale: float = 0.05) -> np.ndarray:
    w0 = scale * rng.normal(0.0, 1.0, (n, n))
    w0 = 0.5 * (w0 + w0.T)
    np.fill_diagonal(w0, 0.0)
    return w0


# --------------------------------------------------------------------------- workspace

WS_MODULES = 3
WS_SIZE = 4  # units per sensory module and in the workspace hub
WS_BETA = 3.0
WS_THETA = 1.3


def _ws_sig(u: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-WS_BETA * (u - WS_THETA)))


def workspace_matrix(coupling: float = 1.0) -> np.ndarray:
    """Connectivity of three 4-unit sensory modules coupled to a 4-unit workspace hub."""
    n_sens = WS_MODULES * WS_SIZE
    n = n_sens + WS_SIZE
    w = np.zeros((n, n))
    for m in range(WS_MODULES):
        idx = np.arange(WS_SIZE * m, WS_SIZE * m + WS_SIZE)
        w[np.ix_(idx, idx)] = 1.2 / (WS_SIZE - 1)
        w[idx, idx] = 0.0
    w[n_sens:, :n_sens] = coupling * 2.2 / n_sens  # bottom-up
    w[:n_sens, n_sens:] = coupling * 1.6 / WS_SIZE  # top-down broadcast
    hub = np.arange(n_sens, n)
    w[np.ix_(hub, hub)] = coupling * 3.2 / (WS_SIZE - 1)  # recurrent workspace excitation
    w[hub, hub] = 0.0
    return w


def _workspace_step(x: np.ndarray, w: np.ndarray, drive: np.ndarray) -> np.ndarray:
    # Keep the same matrix-vector product for an individual state and for a batch.
    def rhs(y):
        return -y + _ws_sig((w @ y[..., None])[..., 0] + drive)

    return np.clip(rk4_step(x, rhs, 0.1), 0.0, 1.0)


def workspace_trace(
    gain: float,
    coupling: float = 1.0,
    noise: float = 0.0,
    steps: int = 700,
    stim: tuple[int, int] = (60, 260),
    seed: int = 0,
) -> np.ndarray:
    """Wilson-Cowan-style workspace network trace (steps, 16), integrated with RK4."""
    rng = np.random.default_rng(seed)
    w = workspace_matrix(coupling)
    x = np.zeros(w.shape[0])
    out = np.empty((steps, w.shape[0]))
    z = noise * rng.normal(0.0, 1.0, (steps, w.shape[0])) if noise > 0 else np.zeros((steps, w.shape[0]))
    for k in range(steps):
        drive = np.zeros(w.shape[0])
        if stim[0] <= k < stim[1]:
            drive[:WS_SIZE] = gain
        x = _workspace_step(x, w, drive + z[k])
        out[k] = x
    return out


def workspace_sweep(coupling: float, gains: np.ndarray) -> np.ndarray:
    """Steady workspace activity for each stimulus gain (the ignition curve)."""
    n_sens = WS_MODULES * WS_SIZE
    w = workspace_matrix(coupling)
    responses = []
    remaining = iter(gains)
    # Each independent trace has the same 60-step baseline and 260 driven steps.
    # Limit the batch size even for long user-defined sweeps.
    while batch := list(islice(remaining, 64)):
        x = np.zeros((len(batch), w.shape[0]))
        drive = np.zeros_like(x)
        tail = np.empty((len(batch), 40, w.shape[0] - n_sens))
        for k in range(320):
            if k == 60:
                drive[:, :WS_SIZE] = np.asarray(batch).reshape(len(batch), -1)
            x = _workspace_step(x, w, drive)
            if k >= 280:
                tail[:, k - 280] = x[:, n_sens:]
        responses.extend(sample.mean() for sample in tail)
    return np.array(responses)


def ignition_threshold(gains: np.ndarray, resp: np.ndarray) -> float:
    """Critical gain g_c at the steepest point of the workspace response curve."""
    return float(gains[int(np.argmax(np.gradient(resp, gains)))])


# --------------------------------------------------------------------------- presets


def _twin(spec: PresetSpec, p: dict[str, float], seed: int) -> SimResult:
    """Two identical networks exposed to different structured input streams."""
    n = N_UNITS
    rng = np.random.default_rng(seed)
    pats = bipolar_patterns(rng, n, 4)
    w0 = _symmetric_init(rng, n)
    x0 = rng.normal(0.0, 0.1, n)
    steps = 1600
    eta, decay, j = p["plasticity"], 0.05, p["coupling"]
    streams = ((0, 1), (2, 3))
    ramp = np.minimum(1.0, np.arange(steps) / 200.0)
    block = (np.arange(steps) // 100) % 2
    drives = []
    for stream in streams:
        base = np.array([pats[stream[b]] for b in block])
        drives.append(ramp[:, None] * p["gain"] * 1.2 * base + p["noise"] * rng.normal(0, 1, (steps, n)))
    ta, wa, snaps_a = hebbian_run(w0, x0, drives[0], eta, decay, j, snapshots=True)
    tb, wb, snaps_b = hebbian_run(w0, x0, drives[1], eta, decay, j, snapshots=True)
    tt = np.arange(len(ta)) * 4 * DT

    probes = rng.normal(0.0, 0.5, (16, n))

    stride = 10
    # Probe every tenth recorded state and the separate final weights in one batch.
    ea = relax(probes, np.stack(snaps_a[::stride] + [wa]) * j)
    eb = relax(probes, np.stack(snaps_b[::stride] + [wb]) * j)
    separation = np.linalg.norm(ea - eb, axis=-1).mean(axis=-1) / (2.0 * np.sqrt(n))
    sep = np.repeat(separation[:-1], stride)[:len(ta)]
    basin_final, end_a, end_b = float(separation[-1]), ea[-1], eb[-1]
    wdiv = np.linalg.norm(np.array(snaps_a) - np.array(snaps_b), axis=(1, 2)) / (
        np.linalg.norm(snaps_a, axis=(1, 2)) + np.linalg.norm(snaps_b, axis=(1, 2)) + 1e-9
    )
    pa, pb, pea, peb = pca_projection(ta, tb, end_a, end_b)
    align_a = np.abs(ta @ pats.T) / n
    align_b = np.abs(tb @ pats.T) / n
    return SimResult(
        preset=spec,
        params=p,
        t=tt,
        traj_a=ta,
        traj_b=tb,
        weights=wa,
        curves={"basin_separation": sep, "weight_divergence": wdiv, "phi": rolling_phi(ta, 80)},
        metrics={
            "phi_mip": phi_mip(ta),
            "basin_separation": basin_final,
            "weight_divergence": float(wdiv[-1]),
            "initial_weight_difference": 0.0,
            "overlap_a_stream_a": float(align_a[-40:, :2].max(1).mean()),
            "overlap_b_stream_b": float(align_b[-40:, 2:].max(1).mean()),
        },
        regime="DISTINCT ATTRACTOR BASINS" if basin_final > 0.4 else "SHARED BASIN",
        labels={"a": "NETWORK A", "b": "NETWORK B"},
        extra={
            "proj_a": pa,
            "proj_b": pb,
            "endpoints_a": pea,
            "endpoints_b": peb,
            "weights_b": wb,
            "patterns": pats,
        },
    )


def _workspace(spec: PresetSpec, p: dict[str, float], seed: int) -> SimResult:
    n_sens = WS_MODULES * WS_SIZE
    gains = np.linspace(0.0, 1.6, 33)
    resp = workspace_sweep(p["coupling"], gains)
    gc = ignition_threshold(gains, resp)
    g_lo = 0.6 * gc * p["gain"]
    g_hi = min(1.6, 1.4 * gc) * p["gain"]
    lo = workspace_trace(g_lo, p["coupling"], p["noise"], seed=seed)
    hi = workspace_trace(g_hi, p["coupling"], p["noise"], seed=seed)
    w_lo, w_hi = lo[:, n_sens:].mean(1), hi[:, n_sens:].mean(1)
    ignited = bool(w_hi[-60:].mean() > 0.5 and w_lo[-60:].mean() < 0.2)
    return SimResult(
        preset=spec,
        params=p,
        t=np.arange(len(w_lo)) * 0.1,
        traj_a=hi,
        traj_b=lo,
        weights=workspace_matrix(p["coupling"]),
        curves={
            "workspace_sub": w_lo,
            "workspace_supra": w_hi,
            "sensory_supra": hi[:, :WS_SIZE].mean(1),
            "sensory_sub": lo[:, :WS_SIZE].mean(1),
        },
        sweep_x=gains,
        sweep={"ignition": resp},
        metrics={
            "ignition_threshold": gc,
            "gain_sub": g_lo,
            "gain_supra": g_hi,
            "workspace_sub_final": float(w_lo[-60:].mean()),
            "workspace_supra_final": float(w_hi[-60:].mean()),
            "phi_mip": phi_mip(hi[len(hi) // 4 :]),
            "ignition_contrast": float(w_hi[-60:].mean() - w_lo[-60:].mean()),
        },
        regime="GLOBAL IGNITION" if ignited else "LOCALISED RESPONSE",
        labels={"a": "SUPRA-THRESHOLD", "b": "SUB-THRESHOLD"},
    )


def _phi_sweep(spec: PresetSpec, p: dict[str, float], seed: int) -> SimResult:
    n = N_UNITS
    js = np.linspace(0.0, 2.5, 21) * p["coupling"]
    phis, dims = [], []
    best = -np.inf
    for jv in js:
        rng = np.random.default_rng(seed)
        w = topology_weights(rng, n, jv, "integrated")
        tr = linear_trajectory(w, p["noise"], 2400, rng)
        phis.append(phi_mip(tr))
        if phis[-1] > best:
            best, best_weights, best_trace = phis[-1], w, tr
        dims.append(participation_ratio(tr))
    phis = np.array(phis)
    k = int(np.argmax(phis))
    w, tr = best_weights, best_trace
    rng = np.random.default_rng(seed)
    w_mod = topology_weights(rng, n, 0.0, "modular")
    tr_mod = linear_trajectory(w_mod, p["noise"], 2400, rng)
    phi_mod = phi_mip(tr_mod)
    if k <= 1:
        regime = "DISCONNECTED MODULES"
    elif k >= len(js) - 2:
        regime = "STRONG COUPLING"
    else:
        regime = "INTERMEDIATE INTEGRATION"
    proj_a, proj_b = pca_projection(tr, tr_mod)
    return SimResult(
        preset=spec,
        params=p,
        t=np.arange(len(tr), dtype=float),
        traj_a=tr,
        traj_b=tr_mod,
        weights=w,
        curves={"phi": rolling_phi(tr, 500)},
        sweep_x=js,
        sweep={"phi": phis, "dimensionality": np.array(dims)},
        metrics={
            "phi_mip": float(phis[k]),
            "phi_peak_coupling": float(js[k]),
            "phi_modular": float(phi_mod),
            "phi_zero_coupling": float(phis[0]),
            "phi_high_coupling": float(phis[-1]),
            "dimensionality": float(dims[k]),
            "phi_contrast": float(phis[k] - phi_mod),
        },
        regime=regime,
        labels={"a": "INTEGRATED", "b": "MODULAR"},
        extra={"proj_a": proj_a, "proj_b": proj_b, "weights_b": w_mod},
    )


def _train_hebbian(pats, p, rng, steps, w0, record_every=4):
    n = w0.shape[0]
    block = (np.arange(steps) // 100) % len(pats)
    # Clamped Hebbian protocol: each pattern is presented as a strong teaching input and
    # the state is re-initialised at every pattern switch, so several patterns are stored.
    drives = 3.0 * p["gain"] * pats[block] + p["noise"] * rng.normal(0, 1, (steps, n))
    w = w0.copy()
    x = rng.normal(0, 0.1, n)
    eta, decay, j = p["plasticity"], 0.04, p["coupling"]
    states, snaps = [], []
    for s_i in range(steps):
        if s_i % 100 == 0:
            x = 0.3 * pats[block[s_i]] + 0.2 * rng.normal(0, 1, n)
        d = drives[s_i]
        wj = j * w
        x = rk4_step(x, lambda y, ww=wj, dd=d: rate_rhs(y, ww, dd), DT)
        w += DT * (eta * np.outer(x, x) - decay * w)
        np.fill_diagonal(w, 0.0)
        if s_i % record_every == 0:
            states.append(x.copy())
            snaps.append(w.copy())
    return np.array(states), w, snaps


def _crystallize(spec: PresetSpec, p: dict[str, float], seed: int) -> SimResult:
    n = N_UNITS
    rng = np.random.default_rng(seed)
    pats = low_overlap_patterns(rng, n, 3)
    w0 = _symmetric_init(rng, n, 0.02)
    traj, w, snaps = _train_hebbian(pats, p, rng, 2000, w0)
    j = p["coupling"]
    depth = np.array([float(-hopfield_energy(pats, j * s).mean() / n) for s in snaps])
    tt = np.arange(len(traj)) * 4 * DT
    probe_rng = np.random.default_rng(seed + 1000)
    probes = probe_rng.normal(0.0, 1.0, (48, n))
    ends_final = relax(probes, j * w)
    ends_initial = relax(probes, j * w0)
    stored = np.vstack([pats, -pats])
    recall = float(
        np.mean([np.max(np.abs(stored @ e) / n) > 0.95 and np.max(np.abs(pats @ e) / n) > 0.95
                 for e in ends_final])
    )
    proj, pproj, pend_f, pend_i = pca_projection(
        traj, stored, ends_final, ends_initial
    )
    align = float(np.max(np.abs(pats @ traj[-1]) / n))
    crystallized = depth[-1] > 3 * max(depth[0], 1e-3)
    return SimResult(
        preset=spec,
        params=p,
        t=tt,
        traj_a=traj,
        traj_b=None,
        weights=w,
        curves={"well_depth": depth, "phi": rolling_phi(traj, 100)},
        metrics={
            "phi_mip": phi_mip(traj),
            "well_depth_initial": float(depth[0]),
            "well_depth_final": float(depth[-1]),
            "depth_gain": float(depth[-1] - depth[0]),
            "pattern_alignment": align,
            "probe_recall_fraction": recall,
        },
        regime="CRYSTALLIZED ATTRACTORS" if crystallized else "FORMING ATTRACTORS",
        labels={"a": "STATE"},
        extra={
            "proj_a": proj,
            "patterns_proj": pproj,
            "patterns": pats,
            "endpoints_final": pend_f,
            "endpoints_initial": pend_i,
        },
    )


def _modular(spec: PresetSpec, p: dict[str, float], seed: int) -> SimResult:
    n = N_UNITS
    rng = np.random.default_rng(seed)
    w_mod = topology_weights(rng, n, 0.0, "modular")
    tr_mod = linear_trajectory(w_mod, p["noise"], 2400, rng)
    rng = np.random.default_rng(seed)
    w_int = topology_weights(rng, n, 1.5 * p["coupling"], "integrated")
    tr_int = linear_trajectory(w_int, p["noise"], 2400, rng)
    phi_mod, phi_int = phi_mip(tr_mod), phi_mip(tr_int)
    proj_a, proj_b = pca_projection(tr_int, tr_mod)
    return SimResult(
        preset=spec,
        params=p,
        t=np.arange(len(tr_int), dtype=float),
        traj_a=tr_int,
        traj_b=tr_mod,
        weights=w_int,
        curves={"phi_integrated": rolling_phi(tr_int, 500), "phi_modular": rolling_phi(tr_mod, 500)},
        metrics={
            "phi_mip": float(phi_int),
            "phi_integrated": float(phi_int),
            "phi_modular": float(phi_mod),
            "dimensionality_integrated": participation_ratio(tr_int),
            "dimensionality_modular": participation_ratio(tr_mod),
            "phi_contrast": float(phi_int - phi_mod),
        },
        regime="INTEGRATED PHI HIGHER" if phi_int > phi_mod else "MODULAR PHI HIGHER",
        labels={"a": "INTEGRATED", "b": "MODULAR"},
        extra={"proj_a": proj_a, "proj_b": proj_b, "weights_b": w_mod},
    )


def _sustained_recovery(after: np.ndarray) -> tuple[float, bool, float]:
    """First sample below threshold through the end, or the observation limit."""
    threshold = 0.1 * float(np.max(after[:20]))
    outside = np.flatnonzero(after >= threshold)
    first = int(outside[-1]) + 1 if outside.size else 0
    last = len(after) - 1
    return min(first, last) * DT, first <= last, threshold


def _perturb(spec: PresetSpec, p: dict[str, float], seed: int) -> SimResult:
    n = N_UNITS
    rng = np.random.default_rng(seed)
    pats = low_overlap_patterns(rng, n, 3)
    w0 = _symmetric_init(rng, n, 0.02)
    _, w, _ = _train_hebbian(pats, p, rng, 2000, w0)
    j = p["coupling"]
    target = pats[0]
    kick_t, steps = 120, 520
    direction = rng.normal(0, 1, n)
    direction /= np.linalg.norm(direction)
    impulse = 1.2 * np.sqrt(n) * direction

    def run(wm: np.ndarray):
        x = target.astype(float) * 0.9
        out = np.empty((steps, n))
        for s in range(steps):
            x = rk4_step(x, lambda y, ww=wm: rate_rhs(y, ww, 0.0), DT)
            if s == kick_t:
                x = x + impulse
            out[s] = x
        dist = np.minimum(
            np.linalg.norm(out - target, axis=1), np.linalg.norm(out + target, axis=1)
        ) / np.sqrt(n)
        return out, dist

    tr_c, d_c = run(w * j)
    tr_u, d_u = run(w0 * 3.0 * j)

    time_c, observed_c, threshold_c = _sustained_recovery(d_c[kick_t:])
    time_u, observed_u, threshold_u = _sustained_recovery(d_u[kick_t:])

    proj_a, proj_b, pproj = pca_projection(tr_c, tr_u, np.vstack([pats, -pats]))
    restored = observed_c and d_c[-1] < 0.2
    return SimResult(
        preset=spec,
        params=p,
        t=np.arange(steps) * DT,
        traj_a=tr_c,
        traj_b=tr_u,
        weights=w,
        curves={"distance_crystallized": d_c, "distance_untrained": d_u},
        metrics={
            "phi_mip": phi_mip(tr_c[:kick_t] + 0.02 * rng.normal(0, 1, (kick_t, n))),
            "recovery_time_crystallized": time_c,
            "recovery_time_untrained": time_u,
            "recovery_observed_crystallized": observed_c,
            "recovery_observed_untrained": observed_u,
            "recovery_threshold_crystallized": threshold_c,
            "recovery_threshold_untrained": threshold_u,
            "observation_span": (steps - 1 - kick_t) * DT,
            "kick_time": kick_t * DT,
            "return_distance_crystallized": float(d_c[-1]),
            "return_distance_untrained": float(d_u[-1]),
            "perturbation_displacement": float(np.linalg.norm(impulse) / np.sqrt(n)),
            "peak_target_distance": float(max(d_c[kick_t:].max(), d_u[kick_t:].max())),
        },
        regime="BASIN RESTORED" if restored else "BASIN SHIFTED",
        labels={"a": "CRYSTALLIZED", "b": "UNTRAINED"},
        extra={"proj_a": proj_a, "proj_b": proj_b, "patterns_proj": pproj, "kick_index": kick_t},
    )


_RUNNERS = {
    "twin": _twin,
    "workspace": _workspace,
    "phi-sweep": _phi_sweep,
    "crystallize": _crystallize,
    "modular": _modular,
    "perturb": _perturb,
}


def simulate(
    preset_id: str = "twin-attractor-fork",
    overrides: SimOverrides | None = None,
    seed: int | None = None,
) -> SimResult:
    """Run one preset experiment and return its SimResult."""
    spec = get_preset(preset_id)
    p = _params(spec, overrides)
    actual_seed = spec.seed if seed is None else int(seed)
    result = _RUNNERS[spec.kind](spec, p, actual_seed)
    result.seed = actual_seed
    return result


def telemetry(res: SimResult) -> dict:
    """JSON-serialisable summary of a simulation."""
    out: dict = {
        "preset": res.preset.preset_id,
        "title": res.preset.title,
        "seed": res.seed,
        "partitions": len(balanced_bipartitions(res.traj_a.shape[1])),
        "n_units": int(res.traj_a.shape[1]),
        "steps": int(res.traj_a.shape[0]),
        "parameters": {k: round(float(v), 6) for k, v in res.params.items()},
        "regime": res.regime,
    }
    out.update({k: v if isinstance(v, bool) else round(float(v), 6) for k, v in res.metrics.items()})
    if res.preset.kind == "perturb":
        out["kick_index"] = int(res.extra["kick_index"])
        for label in ("crystallized", "untrained"):
            if not out["recovery_observed_" + label]:
                out["recovery_time_" + label] = None
    if res.sweep_x is not None:
        out["sweep_x"] = res.sweep_x.tolist()
        if res.preset.kind == "phi-sweep":
            out["phi_peak_coupling"] = res.metrics["phi_peak_coupling"]
        for k, v in res.sweep.items():
            out["sweep_" + k] = [round(float(x), 6) for x in v]
    return out


def trajectory_json(res: SimResult, max_points: int = 400) -> dict:
    """Down-sampled trajectories and curves for JSON export."""
    if max_points < 2:
        raise ValueError("max_points must be at least two to include both endpoints")
    indices = np.linspace(0, len(res.t) - 1, min(max_points, len(res.t)), dtype=int)
    if "kick_index" in res.extra and len(indices) >= 3:
        # Keep the impulse itself even in a sparse export. Never move endpoints.
        kick = int(res.extra["kick_index"])
        indices[1 + np.argmin(np.abs(indices[1:-1] - kick))] = kick
    data = telemetry(res)
    data["sample_indices"] = indices.tolist()
    data["t"] = [round(float(v), 4) for v in res.t[indices]]
    data["trajectory_a"] = np.round(res.traj_a[indices], 4).tolist()
    if res.traj_b is not None and len(res.traj_b) == len(res.t):
        data["trajectory_b"] = np.round(res.traj_b[indices], 4).tolist()
    if "proj_a" in res.extra:
        data["pca_a"] = np.round(res.extra["proj_a"][indices], 4).tolist()
    if res.extra.get("proj_b") is not None:
        data["pca_b"] = np.round(res.extra["proj_b"][indices], 4).tolist()
    data["curves"] = {
        k: [round(float(v), 5) for v in np.asarray(c)[indices]] for k, c in res.curves.items()
    }
    return data


__all__ = [
    "SimOverrides",
    "SimResult",
    "balanced_bipartitions",
    "hopfield_energy",
    "ignition_threshold",
    "participation_ratio",
    "phi_mip",
    "rk4_step",
    "simulate",
    "telemetry",
    "topology_weights",
    "trajectory_json",
    "workspace_sweep",
    "workspace_trace",
]
