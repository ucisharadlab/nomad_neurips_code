"""Baseline cascade/routing methods for comparison with NOMAD."""

from .base import Baseline
from .role_model import RoleModelBaseline
from .cheapest_model import CheapestModelBaseline
from .cost_cascade import CostCascade
from .frugalgpt import FrugalGPT
from .routellm import RouteLLM
from .automix import AutoMix
from .c3po import C3PO
from .cascade_routing import CascadeRouting
from .online_cascade import OnlineCascade
from .trust_or_escalate import TrustOrEscalate

ALL_BASELINES = [
    RoleModelBaseline,
    CheapestModelBaseline,
    CostCascade,
    FrugalGPT,
    RouteLLM,
    AutoMix,
    C3PO,
    CascadeRouting,
    OnlineCascade,
    TrustOrEscalate,
]
