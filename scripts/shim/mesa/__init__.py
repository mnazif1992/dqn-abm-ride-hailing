"""Minimal Mesa 2.x-compatible shim (Model/Agent) — API-faithful subset.

Implements only what src/abm uses: mesa.Model, mesa.Agent,
mesa.time.RandomActivation, mesa.datacollection.DataCollector.
Behaviour mirrors mesa 2.1 BaseScheduler/RandomActivation semantics.
"""
import random as _random

__version__ = "2.1.0-shim"


class Model:
    def __init__(self, *args, **kwargs):
        self.random = _random.Random()
        self.running = True
        self._seed = None

    def step(self):
        raise NotImplementedError

    def run_model(self):
        while self.running:
            self.step()


class Agent:
    def __init__(self, unique_id, model):
        self.unique_id = unique_id
        self.model = model
        self.pos = None

    def step(self):
        pass

    def advance(self):
        pass
