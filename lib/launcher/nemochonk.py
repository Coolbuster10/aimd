"""NemoChonk Nano 95B, the one model that runs although it does not fit on the GPU.

Some of its expert layers stay on the CPU's side, mapped from the file, so Linux can drop them and read them again when memory
gets short. The router watches the memory and stops the model before the laptop runs out. Measured in bench/nemochonk-2026-12-25.md.
"""
import contextlib
import glob
import json
import os
import re
import time

from . import citron, config, gguf, gpu, memory, needs, structure
from .name import COMMAND

ARCHITECTURE = "nemochonk"
EMBEDDING = "token_embd.weight"  # always on the CPU's side
EXPERTS = re.compile(r"blk\.(\d+)\.ffn_\w+_exps\.weight")
PIECE = 8 << 20
PAGE = 4096
PART = 256 << 20
AHEAD = 1 << 30
SLOW = 5000  # pages a second, one at a time. A good start has under 500.
NOT_THERE = bytes(range(128))  # the highest bit of a page's entry says whether it is in memory
# What the engine is made for. Every number must match.
DIMENSIONS = {
    "block_count": 40, "embedding_length": 3072, "attention.head_count": 16, "rope.freq_base": 10000.0,
    "attention.layer_norm_rms_epsilon": 1e-5, "attention.layer_norm_epsilon": 1e-6, "attention.key_length": 256,
    "attention.value_length": 256, "attention.indexer.head_count": 4, "attention.indexer.key_length": 128,
    "attention.indexer.top_k": 2048, "expert_count": 512, "expert_used_count": 10, "expert_shared_count": 1,
    "expert_weights_scale": 3.16, "expert_weights_norm": True, "expert_gating_func": 2, "moe_latent_size": 768,
    "ssm.conv_kernel": 4, "ssm.group_count": 24, "ssm.state_size": 128, "ssm.time_step_rank": 24, "ssm.inner_size": 1536,
    "router_bias_space": "score", "hyper_connection.count": 3, "vocab_size": 262144,
}
LISTS = {"feed_forward_length": None, "attention.head_count_kv": None, "expert_feed_forward_length": None}  # the shapes say the same
TYPES = set("F32 BF16 Q8_0 IQ1_S IQ1_M IQ2_XXS IQ2_XS IQ2_S IQ3_XXS IQ3_S IQ4_XS".split())
SPARE = 2 << 30  # should stay available. With less, more layers go to the CPU's side, which Linux can drop.
DRAFTED = 1  # tokens at a time
OLD_PROMPTS = 1024  # MiB. The server would keep up to 8 GiB of them.
WORKING = 5 << 28  # 1.25 GiB for compute and upload buffers
CONTEXT = 65536  # on llama.cpp, unless the owner chose another size
PER_TOKEN = 10 << 10  # of context
gpu_limit = gpu.limit

# Drafts text that was in the chat before. Editing a file is a third faster, a new story 2% slower.
NGRAM = ["--spec-type", "ngram-mod", "--spec-ngram-mod-n-match", "24", "--spec-ngram-mod-n-min", "48", "--spec-ngram-mod-n-max", "64"]
PHOTOS = {"-mm", "--mmproj"}

# An engine made for this model, which keeps all of it on the GPU. It is a third faster, but Linux cannot drop any of its memory,
# so it only starts when there is enough. Otherwise the owner is told why. llama.cpp runs the model if the owner chose that.
ENGINE = "NemoChonk engine"
ENGINE_ITSELF = 300 << 20  # the program, and what the kernel needs to manage so much GPU memory: 181 MiB while loading, then 100 more
ENGINE_CONTEXTS = (65536, 49152, 32768)  # the largest that fits, unless the owner chose a smaller one
EFFORTS = ("low", "high", "max")
DRAFTING = {"-md", "--model-draft", "--spec-draft-model", "--spec-type", "--spec-draft-n-max", "--spec-draft-n-min", "--spec-draft-device",
            "--spec-draft-n-ubatch", "--spec-draft-sampling", "--spec-draft-ngl", "-ngld"}


class No(Exception):
    """Why the model cannot be started."""


class Unfit(No):
    """The engine cannot run this file at all, whatever the free memory."""


def drafter_beside(files):
    """The drafter in the model's folder, or None. Unsloth does not pass it on by itself."""
    found = sorted(glob.glob(os.path.join(glob.escape(os.path.dirname(files[0])), "mtp-*.gguf")))
    return found[0] if found else None


def is_it(files):
    """Whether this is NemoChonk Nano 95B, in any compression."""
    try:
        header = gguf.Header(files[0]) if files else None
        return bool(header) and header.metadata.get("general.architecture") == ARCHITECTURE and not structure.other_size(header, ARCHITECTURE, DIMENSIONS, LISTS)
    except (OSError, gguf.BadModel):
        return False


def check_model(files):
    """Raises for a file that the engine cannot run."""
    if len(files) > 1:
        raise Unfit("it cannot read a model that is split into several files")
    header = gguf.Header(files[0])
    if header.kinds.get(EMBEDDING, "BF16") != "BF16":
        raise Unfit(f"it reads {EMBEDDING} only as BF16, not {header.kinds[EMBEDDING]}")
    problem = structure.problem(header.kinds, header.shapes, ARCHITECTURE, DIMENSIONS["block_count"], TYPES, {})
    if problem:
        raise Unfit(problem)


def without(args, options, flags=()):
    """The arguments without these options and their values."""
    kept, skip = [], False
    for arg in args:
        if skip:
            skip = False
        elif arg in options:
            skip = True
        elif arg not in flags and arg.partition("=")[0] not in options:
            kept.append(arg)
    return kept


def expert_layers(headers):
    """[(layer, bytes of its experts)] in order."""
    sizes = {}
    for header in headers:
        for name in header.names():
            match = EXPERTS.fullmatch(name)
            if match:
                sizes[int(match[1])] = sizes.get(int(match[1]), 0) + header.tensor_size(name)
    return sorted(sizes.items())


def layers_on_cpu(files, context, extra, room):
    """(expert layers on the CPU, value for --n-cpu-moe): the fewest that fit in this much GPU memory."""
    headers = [gguf.Header(path) for path in files]
    need = sum(map(os.path.getsize, files)) - sum(header.tensor_size(EMBEDDING) for header in headers) + WORKING + PER_TOKEN * context + extra
    if need <= room:
        return 0, 0
    for count, (layer, size) in enumerate(expert_layers(headers), 1):
        need -= size
        if need <= room:
            return count, layer + 1
    raise No(f"it needs at least {need / 2**30:.1f} GiB of memory for the GPU, and {max(room, 0) / 2**30:.1f} GiB can be used. "
             "Close other apps and models, or choose a smaller context")


def too_large_for_core(files, context):
    """Why llama.cpp could not hold all of this model in memory, or None."""
    need = sum(map(os.path.getsize, files)) + WORKING + PER_TOKEN * context + memory.mode().least
    missing = need - citron.available()
    if missing <= 0:
        return None
    return "it is too large for this computer" if need > needs.ram() else f"{missing / 2**30:.1f} GiB of memory is missing for slower llama.cpp too"


def major_faults(pid):
    """How often this process had to wait for the disk because a page of the file was not in memory."""
    with open(f"/proc/{pid}/stat", encoding="utf-8", errors="replace") as file:
        return int(file.read().rpartition(")")[2].split()[9])


def mapped(pid, path):
    """How many pages of each PART of the file this process has in memory. Linux shows that to the parent."""
    counts = {}
    with open(f"/proc/{pid}/maps", encoding="utf-8") as maps, open(f"/proc/{pid}/pagemap", "rb", buffering=0) as pages:
        for line in maps:
            area, _, first, _, _, *name = line.rstrip("\n").split(maxsplit=5)
            if name != [path]:
                continue
            start, end = (int(number, 16) for number in area.split("-"))
            offset = int(first, 16)
            while start < end:
                part = offset // PART
                size = min((part + 1) * PART - offset, end - start)
                entries = os.pread(pages.fileno(), size // PAGE * 8, start // PAGE * 8)
                counts[part] = counts.get(part, 0) + len(entries[7::8].translate(None, NOT_THERE))
                start, offset = start + size, offset + size
    return counts


def read(file, start, end):
    """Into the page cache, in large pieces."""
    buffer = memoryview(bytearray(PIECE))
    while start < end and (got := os.preadv(file.fileno(), [buffer[:end - start]], start)):
        start += got


def help_loading(path, count, pid, ready):
    """Steps in when the server reads the file 4 KiB at a time, and reads the CPU's part once more when it is ready.

    The server maps the file, has Linux read all of it, and then copies the GPU's part, whose beginning has been dropped again by
    then. Usually it comes back quickly. In one of six starts Linux stopped reading ahead, and loading took 3 minutes instead of 35
    seconds. The part whose pages increase is where the server is, so the next ones are read before it gets there.
    """
    with contextlib.suppress(OSError), open(path, "rb", buffering=0) as file:  # the server may end at any time
        faults = major_faults(pid)
        while not ready.wait(1):
            before, faults = faults, major_faults(pid)
            if faults - before < SLOW:
                continue
            old = mapped(pid, path)
            time.sleep(0.3)
            grown = {part: pages - old.get(part, 0) for part, pages in mapped(pid, path).items()}
            here = max(grown, key=grown.get, default=0) * PART
            read(file, here, here + AHEAD)
        header = gguf.Header(path)
        on_cpu = {layer for layer, _ in expert_layers([header])[:count]}
        for name in sorted(header.names(), key=header.start):
            expert = EXPERTS.fullmatch(name)
            if name == EMBEDDING or expert and int(expert[1]) in on_cpu:
                read(file, header.start(name), header.start(name) + header.tensor_size(name))


def context(asked, chosen, otherwise=CONTEXT):
    """The context to use. Unsloth's automatic size is made for models that fit: here it was 443,648 tokens, and the memory ran out.

    It names --fit-ctx only for a size that the owner chose.
    """
    return asked if chosen and asked > 0 else otherwise


def engine():
    """The program, or No."""
    folder = config.path("nemochonk_engine")
    if not folder:
        raise No("it is not installed")
    if not config.read().get("nemochonk_engine_on", True):
        raise No(f"it is switched off ({COMMAND} engine on)")
    path = os.path.join(folder, "bin", "nemochonk")
    if not os.access(path, os.X_OK):
        raise No(f"{path} is missing or cannot be run")
    return path


def effort(args):
    """How much to think unless a request says it, or None. That is all this model's chat template can be told."""
    level = None
    for number, arg in enumerate(args):
        option, equals, value = arg.partition("=")
        if option != "--chat-template-kwargs":
            continue
        try:
            told = json.loads(value if equals else args[number + 1])
        except (ValueError, IndexError):
            told = None
        if not isinstance(told, dict):
            raise No("the options for the chat template cannot be read")
        level = told.pop("reasoning_effort", level)
        if level not in (None, *EFFORTS) or told.keys() - {"preserve_thinking", "enable_thinking"}:
            raise No("it does not know these options for the chat template")
    return level


def engine_command(args, files, size, photos, drafter, ngram=True):
    """(command, port, what to log, what `status` needs to know about its memory) if the special engine can take this launch, else No."""
    line = [engine()]
    if photos:
        raise No("it cannot see photos")
    if drafter:
        raise No("it has no drafter")
    try:
        level = effort(args)
        given = citron.options(without(args, {"--chat-template-kwargs", *DRAFTING, *NGRAM[2::2]}, {"--spec-default"}))
        port = int(given.get("--port", 8080))
        citron.check_gpu()
    except (citron.No, ValueError) as error:
        raise No(str(error)) from None
    try:
        check_model(files)
        said = json.loads(citron.ask([*line, "--model", files[0], "--context-size", str(ENGINE_CONTEXTS[-1]), *(["--draft"] if ngram else [])],
                                     config.path("nemochonk_engine"), "nemochonk"))
    except citron.Unfit as error:
        raise Unfit(str(error)) from None
    except citron.No as error:
        raise No(str(error)) from None
    per_token = said["bytes_per_token"]
    itself = said["gpu_bytes"] - per_token * ENGINE_CONTEXTS[-1]  # exact, calculated from the header
    asked = size
    mode = memory.mode()
    free, room = citron.available() - ENGINE_ITSELF - mode.start, gpu_limit() - gpu.used() - gpu.MARGIN
    most = (min(free, room) - itself) // per_token
    others = [memory.whole(most)] if mode is memory.FULL else ENGINE_CONTEXTS
    size = next((n for n in (asked, *others) if min(asked, ENGINE_CONTEXTS[-1]) <= n <= min(asked, most)), None)
    if size is None:
        least = itself + per_token * min(asked, ENGINE_CONTEXTS[-1])
        if least + ENGINE_ITSELF + mode.start > needs.ram():
            raise No(f"it is too large for this computer: it takes {least / 2**30:.1f} GiB of graphics memory")
        missing = least - min(free, room)
        advice = "Close some apps, then load the model again"
        if gpu_limit() - gpu.MARGIN < least:
            advice = f"Linux lets the graphics chip use only {gpu_limit() / 2**30:.1f} GiB. This shows how to change that: {COMMAND} doctor"
        raise No(f"{missing / 2**30:.2f} GiB of {'memory' if free < room else 'graphics memory'} is missing. {advice}")
    line += ["--listen", f"{given.get('--host', '127.0.0.1')}:{port}", "--model", given["--model"], "--context-size", str(size)]
    for option, value in (("--model-id", given.get("--alias")), ("--api-key-file", given.get("--api-key-file")),
                          ("--reasoning", level)):
        if value:
            line += [option, value]
    if ngram:
        line.append("--draft")
    context = f"context {size}" + (f" because {asked} does not fit" if size < asked else "")
    if mode is memory.FULL and size < asked and (limit := memory.limited(asked, per_token, free - itself, room - itself, gpu_limit())):
        context += f"; {limit}"
    return line, port, f"{context}, all layers on the GPU, no drafter{', only repeated text is drafted' if ngram else ''}, photos are off ({COMMAND} photos on)", {
        "kind": "nemochonk", "gpu": itself, "besides": ENGINE_ITSELF, "per_token": per_token, "most": mode.auto["nemochonk"]}


def arrange(args, files, size, photos, drafter, ngram=True):
    """(arguments, expert layers on the CPU, what to log) for this model."""
    args = without(args, DRAFTING, {"--spec-default"})
    args = without(args, PHOTOS) if not photos else args
    extra = os.path.getsize(drafter) if drafter else 0
    free = citron.available() - SPARE - sum(os.path.getsize(path) for path in photos)
    count, blocks = layers_on_cpu(files, size, extra, min(gpu_limit() - gpu.used() - gpu.MARGIN, free))
    args = [*args, "--ctx-size", str(size), "--load-mode", "mmap", "--fit", "off", "--n-gpu-layers", "99", "--n-cpu-moe", str(blocks), "--parallel", "1",
            "--cache-ram", str(OLD_PROMPTS)]
    if photos:
        args.append("--no-mmproj-offload")
    if drafter:
        args += ["--model-draft", drafter, "--spec-type", "draft-mtp", "--spec-draft-n-max", str(DRAFTED), "--spec-draft-ngl", "99"]
    elif ngram:
        args += NGRAM
    return args, count, f"context {size}, expert layers on the CPU: {count}, " + ("photos are on" if photos else f"photos are off ({COMMAND} photos on)")
