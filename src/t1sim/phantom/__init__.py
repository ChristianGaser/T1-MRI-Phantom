"""The geometric thickness phantom: an object whose cortical thickness is known by construction.

:mod:`t1sim.phantom.build` makes and writes it, :mod:`t1sim.phantom.evaluate`
checks it and scores a thickness measure on it.
"""

from .build import thickness_phantom, write_phantom
from .evaluate import evaluate_phantom

__all__ = ["evaluate_phantom", "thickness_phantom", "write_phantom"]
