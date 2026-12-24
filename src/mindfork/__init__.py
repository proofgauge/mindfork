"""mindfork: CPU-only computational neuroscience and dynamical systems simulator.

Continuous-time recurrent networks (N = 16, RK4) for twin-network attractor bifurcation
under Hebbian plasticity, global workspace ignition, and a Gaussian integrated-information
proxy Phi_MI evaluated at the minimum information partition.
"""

from mindfork.dynamics import SimOverrides, SimResult, phi_mip, simulate, telemetry
from mindfork.presets import PRESET_ORDER, PresetSpec, get_preset, list_presets

__version__ = "1.0.0"

__all__ = [
    "PRESET_ORDER",
    "PresetSpec",
    "SimOverrides",
    "SimResult",
    "__version__",
    "get_preset",
    "list_presets",
    "phi_mip",
    "simulate",
    "telemetry",
]
