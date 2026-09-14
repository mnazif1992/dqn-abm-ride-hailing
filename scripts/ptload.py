# -*- coding: utf-8 -*-
"""Load a PyTorch .pt checkpoint into numpy arrays without importing torch.

torch.save writes a zip archive: `<name>/data.pkl` is a pickle whose tensors
are persistent ids pointing at raw storage blobs under `<name>/data/<key>`.
We re-implement just enough of the unpickling contract to recover the arrays.
"""
import io, pickle, zipfile
import numpy as np

_DTYPES = {
    "FloatStorage": np.float32, "DoubleStorage": np.float64,
    "HalfStorage": np.float16, "LongStorage": np.int64,
    "IntStorage": np.int32, "ShortStorage": np.int16,
    "CharStorage": np.int8, "ByteStorage": np.uint8,
    "BoolStorage": np.bool_, "BFloat16Storage": np.float32,
}


class _Storage:
    __slots__ = ("dtype", "key", "numel", "zf", "prefix", "_buf")

    def __init__(self, dtype, key, numel, zf, prefix):
        self.dtype, self.key, self.numel = dtype, key, numel
        self.zf, self.prefix, self._buf = zf, prefix, None

    def array(self):
        if self._buf is None:
            raw = self.zf.read(f"{self.prefix}/data/{self.key}")
            self._buf = np.frombuffer(raw, dtype=self.dtype)
        return self._buf


def _rebuild_tensor_v2(storage, storage_offset, size, stride,
                       requires_grad=False, backward_hooks=None, metadata=None):
    flat = storage.array()
    size, stride = tuple(size), tuple(stride)
    if not size:
        return np.array(flat[storage_offset])
    itemsize = flat.dtype.itemsize
    return np.lib.stride_tricks.as_strided(
        flat[storage_offset:], shape=size,
        strides=tuple(s * itemsize for s in stride)).copy()


class _Unpickler(pickle.Unpickler):
    def __init__(self, f, zf, prefix):
        super().__init__(f, encoding="latin1")
        self.zf, self.prefix = zf, prefix

    def find_class(self, module, name):
        if module.startswith("torch"):
            if name == "_rebuild_tensor_v2":
                return _rebuild_tensor_v2
            if name.endswith("Storage"):
                return name                       # marker, used in persistent_load
            if name == "OrderedDict":
                from collections import OrderedDict
                return OrderedDict
            if name in ("_rebuild_parameter",):
                return lambda data, rg, hooks: data
            return lambda *a, **k: None
        if module == "collections" and name == "OrderedDict":
            from collections import OrderedDict
            return OrderedDict
        return super().find_class(module, name)

    def persistent_load(self, pid):
        assert pid[0] == "storage", pid
        _, storage_type, key, _location, numel = pid
        name = storage_type if isinstance(storage_type, str) else storage_type.__name__
        return _Storage(_DTYPES[name], key, numel, self.zf, self.prefix)


def load(path):
    """Return the checkpoint object with tensors as numpy arrays."""
    zf = zipfile.ZipFile(path)
    pkl = [n for n in zf.namelist() if n.endswith("/data.pkl")][0]
    prefix = pkl.rsplit("/", 1)[0]
    return _Unpickler(io.BytesIO(zf.read(pkl)), zf, prefix).load()


if __name__ == "__main__":
    import sys
    ck = load(sys.argv[1])
    def walk(o, p=""):
        if isinstance(o, dict):
            for k, v in o.items(): walk(v, f"{p}.{k}" if p else str(k))
        elif isinstance(o, np.ndarray):
            print(f"{p:44s} {str(o.shape):16s} {o.dtype}  mean={o.mean():+.5f}")
        else:
            print(f"{p:44s} {type(o).__name__} = {o}")
    walk(ck)
