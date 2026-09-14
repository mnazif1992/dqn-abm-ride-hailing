"""Minimal gymnasium shim — only the surface RideHailingEnv touches."""
from . import spaces  # noqa: F401

__version__ = "0.29.0-shim"


class Env:
    metadata = {"render_modes": []}
    observation_space = None
    action_space = None
    render_mode = None

    np_random = None

    def reset(self, *, seed=None, options=None):
        # gymnasium.Env.reset only seeds the built-in RNG; the project's env
        # calls super().reset(seed=...) and then seeds its own model.
        import numpy as _np
        if seed is not None:
            self.np_random = _np.random.default_rng(seed)
        return None

    def step(self, action):
        raise NotImplementedError

    def render(self):
        pass

    def close(self):
        pass
