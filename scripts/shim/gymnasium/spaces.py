import numpy as np


class Space:
    def __init__(self, shape=None, dtype=None):
        self.shape = shape
        self.dtype = dtype


class Box(Space):
    def __init__(self, low=None, high=None, shape=None, dtype=np.float32):
        super().__init__(shape, dtype)
        self.low, self.high = low, high

    def contains(self, x):
        return True


class Discrete(Space):
    def __init__(self, n, start=0):
        super().__init__((), np.int64)
        self.n, self.start = int(n), int(start)

    def contains(self, x):
        return self.start <= int(x) < self.start + self.n


class Dict(Space):
    def __init__(self, spaces=None, **kw):
        super().__init__()
        self.spaces = dict(spaces or {}, **kw)

    def __getitem__(self, k):
        return self.spaces[k]

    def contains(self, x):
        return True
