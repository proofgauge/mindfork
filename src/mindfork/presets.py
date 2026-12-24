"""Declarative preset table for the mindfork recurrent attractor laboratory."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class PresetSpec:
    """Declarative description of one mindfork experiment."""

    preset_id: str
    title: str
    subtitle: str
    kind: str
    n_units: int
    coupling: float
    plasticity: float
    gain: float
    noise: float
    seed: int
    accent_rgb: tuple[int, int, int]
    view: str  # "phase" or "graph"


PRESETS: dict[str, PresetSpec] = {
    "twin-attractor-fork": PresetSpec(
        "twin-attractor-fork",
        "TWIN ATTRACTOR BIFURCATION",
        "Two identical recurrent networks diverge into distinct basins under different Hebbian input regimes",
        "twin",
        16,
        1.0,
        0.12,
        1.0,
        0.04,
        7,
        (70, 235, 255),
        "phase",
    ),
    "global-workspace-ignition": PresetSpec(
        "global-workspace-ignition",
        "GLOBAL WORKSPACE IGNITION",
        "Sub-threshold decay versus supra-threshold recurrent broadcast across sensory and workspace modules",
        "workspace",
        16,
        1.0,
        0.0,
        1.0,
        0.02,
        11,
        (255, 196, 84),
        "graph",
    ),
    "integrated-info-phi-sweep": PresetSpec(
        "integrated-info-phi-sweep",
        "INTEGRATED INFORMATION SWEEP",
        "Recurrent coupling J from disconnected modules (Phi near 0) through critical integration to saturation",
        "phi-sweep",
        16,
        1.0,
        0.0,
        1.0,
        0.3,
        3,
        (255, 80, 220),
        "graph",
    ),
    "hebbian-trait-crystallization": PresetSpec(
        "hebbian-trait-crystallization",
        "HEBBIAN ATTRACTOR CRYSTALLIZATION",
        "Repeated sensory patterns progressively deepen durable attractor wells in the energy landscape",
        "crystallize",
        16,
        1.0,
        0.10,
        1.0,
        0.05,
        5,
        (130, 255, 170),
        "phase",
    ),
    "modular-vs-integrated-net": PresetSpec(
        "modular-vs-integrated-net",
        "MODULAR VS INTEGRATED NETWORK",
        "Modular network with independent modules versus recurrently integrated network: Phi (MIP) and state-space dimensionality",
        "modular",
        16,
        1.0,
        0.0,
        1.0,
        0.3,
        9,
        (120, 170, 255),
        "graph",
    ),
    "perturbation-resilience": PresetSpec(
        "perturbation-resilience",
        "PERTURBATION RESILIENCE",
        "Impulse perturbation test: recovery time and basin stability of crystallized Hebbian attractors",
        "perturb",
        16,
        1.0,
        0.10,
        1.0,
        0.03,
        13,
        (255, 140, 120),
        "phase",
    ),
}

PRESET_ORDER: tuple[str, ...] = tuple(PRESETS)


def get_preset(preset_id: str) -> PresetSpec:
    """Return the preset spec for the given id (raises KeyError if unknown)."""
    return PRESETS[preset_id]


def list_presets() -> list[PresetSpec]:
    """Return all preset specs in display order."""
    return [PRESETS[p] for p in PRESET_ORDER]
