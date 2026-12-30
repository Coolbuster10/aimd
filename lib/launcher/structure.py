"""What an engine is made for: every setting of the model, and every tensor with its shape. A file is known by these alone, never
by its name, size or hash, so updates, fine-tunes and files of other uploaders are all found. structures.json lists the tensors."""
import functools
import json
import os


@functools.cache
def tensors(architecture):
    """{name: shape} of everything the engine reads."""
    with open(os.path.join(os.path.dirname(__file__), "structures.json"), encoding="utf-8") as file:
        rows = json.load(file)[architecture]
    found = {}
    for name, shape, layers in rows:
        if not layers:
            found[name] = shape
        for part in filter(None, layers.split(",")):
            first, _, last = part.partition("-")
            for layer in range(int(first), int(last or first) + 1):
                found[f"blk.{layer}.{name}"] = shape
    return found


def same(have, want):
    if isinstance(want, (str, list)):
        return have == want
    return isinstance(have, (int, float)) and want is not None and abs(have - want) <= abs(want) * 1e-6


def other_size(header, architecture, settings, lists):
    """The first thing that is not as wanted, as text, or None. Each must be there, and no other.

    A list that is None may have any value: the engine reads it, or the shapes of the tensors say the same.
    """
    prefix = architecture + "."
    found = {k[len(prefix):]: v for k, v in {**header.metadata, **header.lists}.items() if k.startswith(prefix) and k != prefix + "context_length"}
    # The last layers may only predict further tokens. The engines never read them, and a file may lack them.
    further, layers = found.pop("nextn_predict_layers", 0), found.get("block_count")
    if isinstance(layers, int) and isinstance(further, int):
        found = {name: value[:layers - further] if isinstance(value, list) and len(value) == layers else value for name, value in found.items()}
        found["block_count"] = layers - further
    wanted = {**settings, **lists}
    for name in sorted(wanted.keys() | found.keys()):
        if not (name in lists and lists[name] is None) and not same(found.get(name), wanted.get(name)):
            return f"{name} is {found.get(name)}, not {wanted.get(name)}"
    if not any(name.startswith("blk.0.") for name in header.kinds):
        return "it has none of the first layer, so it is only a part, such as a drafter"
    return None


def problem(kinds, shapes, architecture, layers, types, only_there):
    """Why the engine cannot read these tensors, or None. only_there: {tensor: a type that is read in this one alone}"""
    wanted = tensors(architecture)
    # What belongs to layers that the engine never loads does not matter.
    used = {name for name in shapes if not (name.startswith("blk.") and name.split(".")[1].isdigit() and int(name.split(".")[1]) >= layers)}
    missing, unknown = sorted(wanted.keys() - used), sorted(used - wanted.keys())
    if missing:
        return f"the file lacks {missing[0]}" + (f" and {len(missing) - 1} other tensors" if missing[1:] else "")
    if unknown:
        return f"it does not know the tensor {unknown[0]}"
    for name in sorted(used):
        if shapes[name] != wanted[name]:
            return f"{name} has the shape {shapes[name]}, not {wanted[name]}"
    wrong = sorted({kinds[name] for name in used if kinds[name] not in types and only_there.get(name) != kinds[name]})
    return f"it cannot read tensors of type {', '.join(wrong)}" if wrong else None
