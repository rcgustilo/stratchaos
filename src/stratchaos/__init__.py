"""stratchaos: simulate, analyse and control learning dynamics in games.

Chaos, cycles and stability in multi-agent learning, with bifurcation diagrams,
Lyapunov exponents and non-invasive controllers including ANIS.
"""
from .coords import Chart
from .games import (MatrixGame, ContinuousGame, rps, sato_rps, matching_pennies,
                    shapley_game, random_game, cournot, bilinear)
from .dynamics import (Dynamics, LogisticMap, Replicator, MultiplicativeWeights,
                       BoltzmannQ, FictitiousPlay, GradientPlay)
from .analysis import (simulate, lyapunov, jacobian, find_fixed_point, stability,
                       detect_period, classify, bifurcation, zero_one_test)
from .control import (closed_loop_radius, spectral_design, optimal_relaxation,
                      SpectralController, Relaxation, DelayedFeedback, Extragradient, ANIS)

from . import plotting

__version__ = "0.1.0"
__all__ = [n for n in dir() if not n.startswith("_")]
