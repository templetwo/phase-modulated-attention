"""PMA layer modules.

Imports are guarded for modules not yet implemented so that the package
loads correctly during incremental development. Unimplemented modules
will raise ImportError only when actually used, not on package import.
"""

from .rmsnorm import RMSNorm
from .ffn import SwiGLU
from .kuramoto import KuramotoOscillatorBank

try:
    from .selective_ssm import SelectiveSSM
except ImportError:
    pass  # Not yet implemented

try:
    from .phase_modulated_attn import PhaseModulatedAttention
except ImportError:
    pass  # Not yet implemented
