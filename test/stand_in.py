"""Small stand-ins for model files: a complete header, and no weights. The files are sparse, so they take no space."""
import os
import struct
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "lib"))
from launcher import citron, gguf, nemochonk, structure, table

KINDS = {name: number for number, name in gguf.TENSOR_TYPES.items()}
MODELS = {"qwen4exp": (citron.DIMENSIONS, citron.LISTS), "nemochonk": (nemochonk.DIMENSIONS, nemochonk.LISTS)}
Q8_TABLE = table.ROW["Q8_0"] * table.SHAPE[1]


def text(value):
    data = value.encode()
    return struct.pack("<Q", len(data)) + data


def packed(value):
    if isinstance(value, list):
        form, item = (7, "<?") if isinstance(value[0], bool) else (4, "<I")
        return struct.pack("<IIQ", 9, form, len(value)) + b"".join(struct.pack(item, v) for v in value)
    form, data = {str: (8, text), bool: (7, lambda v: struct.pack("<?", v)), int: (4, lambda v: struct.pack("<I", v)),
                  float: (6, lambda v: struct.pack("<f", v))}[type(value)]
    return struct.pack("<I", form) + data(value)


def write(path, values, tensors, size=0):
    """values: the whole metadata. tensors: {name: (shape, type, bytes until the next one)}"""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    at = 0
    with open(path, "wb") as file:
        file.write(b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(values)))
        file.write(b"".join(text(key) + packed(value) for key, value in values.items()))
        for name, (shape, kind, length) in tensors.items():
            file.write(text(name) + struct.pack(f"<I{len(shape)}QIQ", len(shape), *shape, KINDS[kind], at))
            at += -(-length // 32) * 32
        end = file.tell()
    os.truncate(path, size or -(-end // 32) * 32 + at)
    return path


def model(path, architecture="qwen4exp", kind="IQ3_S", kinds=(), shapes=(), without=(), lengths=lambda name: 32, size=0, split=None, name=None, **changes):
    """A model with every tensor that its engine wants. changes: settings. without: tensors that are not there"""
    settings, lists = MODELS[architecture]
    settings = {**settings, **{k: v for k, v in lists.items() if v}, **{k.replace("__", "."): v for k, v in changes.items()}}
    values = {"general.architecture": architecture, **{f"{architecture}.{k}": v for k, v in settings.items() if v is not None}}
    if name:
        values["general.name"] = name
    if split:
        values |= {"split.no": split[0], "split.count": split[1]}
    kinds, shapes = {"token_embd.weight": "BF16", table.NAME: "Q8_0", **dict(kinds)}, dict(shapes)
    wanted = {"token_embd.weight": None, **structure.tensors(architecture), **shapes}
    tensors = {n: (shape, kinds.get(n, kind if len(shape) > 1 else "F32"), Q8_TABLE if n == table.NAME else lengths(n))
               for n, shape in wanted.items() if n not in without}
    return write(path, values, tensors, size)


def lookup_table(path, kind="Q8_0", shape=table.SHAPE, size=0, **values):
    return write(path, {"general.architecture": "qwen4exp", **values}, {table.NAME: (shape, kind, table.ROW.get(kind, 32) * shape[1])}, size)
