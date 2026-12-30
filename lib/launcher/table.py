"""The lookup table of Qwen4, 22 to 41 GB that stay on disk. It can be inside the model's file, its second shard, or a file of
its own. Unsloth may download only the first shard, because an uploader keeps the table in another folder. It is then found here."""
import contextlib
import os
import re

from . import config, gguf

NAME = "per_layer_token_embd.weight"
SHAPE = [128, 160003584]
ROW = {"F32": 512, "BF16": 256, "F16": 256, "Q8_0": 136, "Q4_0": 72}  # bytes, of the types that the engine reads. Best first
FOLDER = "linked"  # in our own folder. It holds only links


def kind(path):
    """The table's type if this file holds the whole table and nothing else, or None."""
    try:
        with open(path, "rb") as file:
            start = file.read(16)
        if start[:4] != b"GGUF" or int.from_bytes(start[8:16], "little") != 1:  # most files end here, without reading their header
            return None
        header = gguf.Header(path)
    except (OSError, gguf.BadModel):
        return None
    found = header.kinds.get(NAME)
    whole = found in ROW and header.shapes[NAME] == SHAPE and header.tensor_size(NAME) >= ROW[found] * SHAPE[1]
    return found if whole else None


def repository(path):
    """The folder of everything that was downloaded with this file: a snapshot of the Hugging Face cache, or the file's own folder."""
    folder = os.path.dirname(os.path.abspath(path))
    match = re.match(r".*/snapshots/[^/]+", folder)
    return match[0] if match else folder


def find(path):
    """The best table for this model, or None: from the same download first, then from any model folder."""
    for folders in ([repository(path)], config.model_folders()):
        found = []
        for folder in folders:
            for root, _, names in sorted(os.walk(folder)):
                files = (os.path.join(root, name) for name in sorted(names) if name.endswith(".gguf"))
                found += [(list(ROW).index(of), file) for file in files if (of := kind(file))]
        if found:
            return min(found)[1]
    return None


def link(path, table, folder):
    """Links both files, and the picture part, next to each other in our own folder, as every llama.cpp and Unsloth expect them. Returns the first."""
    source = repository(path)
    match = re.search(r"/(models--[^/]+)/snapshots/", source + "/")
    where = os.path.join(folder, FOLDER, match[1] if match else os.path.basename(source) or "model")
    os.makedirs(where, exist_ok=True)
    name = os.path.basename(path)
    stem = name[:shard.start()] if (shard := gguf.SHARD.search(name)) else name.removesuffix(".gguf")
    beside = os.path.dirname(os.path.abspath(path))
    links = {f"{stem}-{number:05}-of-00002.gguf": os.path.abspath(target) for number, target in enumerate((path, table), 1)}
    links |= {file: os.path.join(beside, file) for file in os.listdir(beside) if file.startswith("mmproj") and file.endswith(".gguf")}
    for file, target in links.items():
        aside = os.path.join(where, f".{file}.{os.getpid()}")
        os.symlink(target, aside)
        os.replace(aside, os.path.join(where, file))
    return os.path.join(where, f"{stem}-00001-of-00002.gguf")


def complete(path, folder):
    """(the file to open, extra options, what to log) for a model file that is known to need a table."""
    header = gguf.Header(path)
    if NAME in header.kinds or all(map(os.path.isfile, gguf.shards(path)[1:])) and gguf.SHARD.search(path):
        return path, [], ""
    found = find(path)
    if not found:
        return path, [], ""
    note = f"its lookup table is {found}"
    if header.metadata.get("split.count") == 2:
        return link(path, found, folder), [], note
    return path, ["--ple", found], note


def remove(folder):
    """At uninstall. Only links are deleted, never what they point to."""
    for root, _, names in os.walk(os.path.join(folder, FOLDER), topdown=False):
        for name in names:
            if os.path.islink(os.path.join(root, name)):
                os.remove(os.path.join(root, name))
        with contextlib.suppress(OSError):  # something else is in there
            os.rmdir(root)
