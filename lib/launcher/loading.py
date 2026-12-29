"""How llama.cpp reads a model into memory.

"mmap" reads a file through the page cache. Here the GPU shares the RAM, so the model is briefly there twice, and once memory
is full Linux drops pages it still needs and fetches them again 4 KiB at a time. "none" copies the weights straight in, but
what stays on the CPU's side is then a real copy, which Linux cannot drop. So "none" is only for a model that fits easily.
"""
import os

from . import citron, config, gguf

SPARE = 3 << 30  # must stay free besides everything the model needs
# Compute buffers, picture part, drafter and the rest. Measured with both drafter and picture part: 1.7 GiB.
WORKING = 2 << 30
LOOKUP_TABLE = "per_layer_token_embd.weight"  # the only tensor llama.cpp can read row by row from disk
KEPT_ON_DISK = 4 << 30  # llama.cpp's own limit for doing so by itself


class No(Exception):
    """Why the loading mode stays as Unsloth asked."""


def table(path):
    """Size of this file's lookup table if it is too large to belong in memory, else 0."""
    size = gguf.Header(path).tensor_size(LOOKUP_TABLE)
    return size if size > KEPT_ON_DISK else 0


def table_on_disk(files):
    """Size of the model's lookup table if it is too large to belong in memory, else 0.

    llama.cpp leaves such a table on disk by itself, but not on a GPU that shares the RAM: there its automatic loading
    mode is "none", as is Unsloth's usual choice, and the whole table goes into memory unless told otherwise.
    """
    largest = 0
    for path in files:
        try:
            largest = max(largest, table(path))
        except (OSError, gguf.BadModel):
            pass  # llama.cpp gives the better error message
    return largest


def number(meta, *names):
    """The first of these settings that is there, as a positive whole number."""
    prefix = meta.get("general.architecture")
    value = next((meta[f"{prefix}.{name}"] for name in names if f"{prefix}.{name}" in meta), None)
    if type(value) is not int or value <= 0:
        raise No(f"the header does not say how much memory the context needs ({names[0]})")
    return value


def context_bytes(path, context, width):
    """Upper limit for a context of this many tokens (0: as many as the model can), each number taking width bytes.

    Sliding windows are counted as full context, so the real amount is often much lower.
    """
    meta = gguf.Header(path, tensors=False).metadata
    heads = number(meta, "attention.head_count_kv", "attention.head_count")
    per_layer = 0
    for name in ("attention.key_length", "attention.value_length"):
        if f"{meta.get('general.architecture')}.{name}" in meta:
            per_layer += heads * number(meta, name)
        else:
            per_layer += heads * -(-number(meta, "embedding_length") // number(meta, "attention.head_count"))
    layers = number(meta, "block_count")
    if f"{meta.get('general.architecture')}.full_attention_interval" in meta:  # the other layers keep a small fixed state
        layers = -(-layers // number(meta, "full_attention_interval"))
    if f"{meta.get('general.architecture')}.attention.indexer.head_count" in meta:
        per_layer += number(meta, "attention.indexer.head_count") * number(meta, "attention.indexer.key_length")
    return layers * per_layer * width * (context or number(meta, "context_length"))


def needed(files, others, drafts, context, width):
    """Upper limit for the memory that a launch takes: weights, picture part, drafter, contexts and working memory."""
    weights = sum(os.path.getsize(path) - table(path) for path in files)
    weights += sum(os.path.getsize(path) for path in [*others, *drafts])
    return weights + WORKING + sum(context_bytes(path, context, width) for path in [files[0], *drafts[:1]])


def check(files, others, drafts, context, width):
    """What to log if the model can be loaded without mmap, else No."""
    if not config.read().get("load_without_mmap", True):
        raise No("loading without mmap is switched off")
    need, free = needed(files, others, drafts, context, width), citron.available()
    if need + SPARE > free:
        raise No(f"it needs up to {need / 2**30:.1f} of the {free / 2**30:.1f} GiB of free memory, and {SPARE >> 30} must stay free")
    return f"loaded without mmap: needs up to {need / 2**30:.1f} of the {free / 2**30:.1f} GiB of free memory"
