"""Citron, the special engine for Qwen4: whether it can take a launch, and the command that starts it."""
import json
import os
import subprocess

from . import config, gguf, gpu, memory, structure, table, turn
from .name import COMMAND
from .name import NAME as PROJECT

NAME = "Citron"
ARCHITECTURE = "qwen4exp"
# Qwen4-35B-A3B. Other models share the architecture name, so every number must match.
DIMENSIONS = {
    "block_count": 40, "embedding_length": 2048, "attention.head_count": 16,
    "attention.head_count_kv": 2, "attention.key_length": 256, "attention.value_length": 256,
    "attention.layer_norm_rms_epsilon": 1e-6, "attention.indexer.head_count": 4, "attention.indexer.key_length": 128,
    "attention.indexer.top_k": 2048, "rope.freq_base": 1e7, "rope.dimension_count": 64, "expert_count": 256,
    "expert_used_count": 8, "expert_feed_forward_length": 512, "expert_shared_feed_forward_length": 512,
    "ssm.conv_kernel": 4, "ssm.state_size": 128, "ssm.group_count": 16, "ssm.time_step_rank": 32,
    "ssm.inner_size": 4096, "full_attention_interval": 4, "hyper_connection.count": 4, "hyper_connection.low_rank": 256,
    "ple.ngram_size": 3, "ple.heads_per_ngram": 8, "ple.conv_kernel": 4, "ple.eos_token_id": 248044,
    "ple.image_token_id": 248056, "embedding_length_per_layer_input": 128,
}
LISTS = {"rope.dimension_sections": [11, 11, 10, 0], "ple.layers": [1], "attention.compress_ratios": [0, 0, 0, 4] * 10,
         "attention.recurrent_layers": [True, True, True, False] * 10,
         "ple.layer_multipliers": None, "ple.head_offsets": None, "ple.head_vocab_sizes": None}  # the engine reads these
TYPES = set("F32 BF16 Q2_K Q3_K Q4_K Q5_K Q6_K Q8_0 IQ1_S IQ1_M IQ2_XXS IQ2_XS IQ2_S IQ3_XXS IQ3_S IQ4_XS".split())
ONLY_THERE = {table.NAME: "Q4_0", "blk.1.ple_conv1d.weight": "F16"}  # types that the engine reads in this tensor and in no other
DRAFTER_TYPES = {"F32", "BF16", "Q8_0"}
GPUS = gpu.TESTED

MEMORY = "/proc/meminfo"
MIB = 1 << 20
CHAT_CACHE = 1024  # MiB of RAM for chats that are not the current one
# Measured on the 880M with drafter, image part and a full chat cache, 32K to 142K tokens. The size of the files covers the
# fixed part. The closest case is a full 142K chat: 18.8 GiB measured, 19.1 estimated.
PER_TOKEN = 17 << 10
CORE_WORKING = 5 << 28  # what llama.cpp needs besides the weights, with a short context
CHECK = 60  # seconds, at most. It takes one to four


class No(Exception):
    """Citron cannot take this launch. The text says why."""


class Unfit(No):
    """An engine cannot run this file at all, whatever the options and the free memory."""


def anything(value):
    return True


def one_of(*allowed):
    return allowed.__contains__


def harmless_template(value):
    """Keeping earlier reasoning is what Citron does anyway."""
    try:
        return json.loads(value) == {"preserve_thinking": True}
    except ValueError:
        return False


# Options that may be left out because nothing the owner asked for gets lost: (accepted value or None, reason).
SAFE_TO_IGNORE = {
    "--jinja": (None, "Citron always formats chats, exactly as this model's own template does"),
    "--chat-template-kwargs": (harmless_template, "keeping earlier reasoning is what Citron does"),
    "--reasoning": (one_of("on", "auto"), "each request says whether to think"),
    "--reasoning-format": (one_of("auto", "deepseek"), "reasoning is always sent separately"),
    "--parallel": (anything, "there is one slot, Citron reports one, and further requests wait in line"),
    "--kv-unified": (None, "it divides memory between slots, and there is one"),
    "--no-context-shift": (None, "Citron never drops the start of a chat"),
    "--fit": (anything, "it fits a model to the memory, which the router checks itself"),
    "--fit-ctx": (anything, "as --fit"),
    "--fit-target": (anything, "as --fit"),
    "--flash-attn": (anything, "it changes speed only"),
    "--threads": (anything, "it changes speed only, and the GPU does the work"),
    "--threads-batch": (anything, "as --threads"),
    "--batch-size": (anything, "it changes speed only, and Citron adapts its batches"),
    "--ubatch-size": (anything, "as --batch-size"),
    "--ctx-checkpoints": (anything, "Citron spaces its own checkpoints within a memory budget"),
    "--slot-save-path": (anything, "saving a chat to disk is refused with an error, and Unsloth then reads the chat again"),
    "--metrics": (None, "the statistics page gets an error"),
    "--verbosity": (anything, "it changes the log only"),
    "--load-mode": (anything, "Citron copies the weights to the GPU and leaves the lookup table on disk"),
    "--lazy-mode": (anything, "as --load-mode"),
    "--no-mmproj-auto": (None, "Citron never looks for an image part by itself"),
    "--video-fps": (anything, "Citron reports that it cannot read video"),
    "--video-timestamp-interval": (anything, "as --video-fps"),
    "--video-ffmpeg-dir": (anything, "as --video-fps"),
    "--device": (one_of("Vulkan0"), "it is the only GPU, and Citron uses it"),
    "--n-gpu-layers": (one_of("all", "auto", "-1", "99", "999"), "Citron always puts every layer on the GPU"),
}
# How to draft. Citron decides that itself; only whether to draft and the drafter matter.
DRAFTING = {
    "--spec-default": None, "--spec-type": anything, "--model-draft": anything, "--spec-draft-device": one_of("Vulkan0"),
    "--spec-draft-n-max": anything, "--spec-draft-n-min": anything, "--spec-draft-n-ubatch": anything,
    "--spec-draft-sampling": anything,
}
USED = {"--model", "--port", "--host", "--ctx-size", "--alias", "--api-key-file", "--mmproj", "--ple"}
SHORT = {
    "-m": "--model", "-c": "--ctx-size", "-a": "--alias", "-mm": "--mmproj", "-np": "--parallel", "-kvu": "--kv-unified",
    "-fa": "--flash-attn", "-t": "--threads", "-tb": "--threads-batch", "-b": "--batch-size", "-ub": "--ubatch-size",
    "-lv": "--verbosity", "-lm": "--load-mode", "-dev": "--device", "-ngl": "--n-gpu-layers", "-md": "--model-draft",
    "--spec-draft-model": "--model-draft", "--shard": "--ple",
}


def options(args):
    """{option: value} for a launch that Citron can honour completely, else No."""
    found = {}
    rest = iter(args)
    for arg in rest:
        name, equals, value = arg.partition("=")
        name = SHORT.get(name, name)
        if name in USED:
            accepts = anything
        elif name in SAFE_TO_IGNORE:
            accepts = SAFE_TO_IGNORE[name][0]
        elif name in DRAFTING:
            accepts = DRAFTING[name]
        else:
            raise No(f"it does not know the option {name}")
        if accepts is None:
            if equals:
                raise No(f"{name} takes no value")
        elif not equals:
            value = next(rest, None)
        if accepts and value is None:
            raise No(f"{name} has no value")
        if accepts and not accepts(value):
            raise No(f"it cannot do {name} {value}")
        found[name] = value  # the last one wins, as in llama.cpp
    return found


def other_model(path):
    """Why this is not Qwen4-35B-A3B, or None."""
    header = gguf.Header(path)
    architecture = header.metadata.get("general.architecture")
    if architecture != ARCHITECTURE:
        return f"it is made for Qwen4, not {architecture}"
    other = structure.other_size(header, ARCHITECTURE, DIMENSIONS, LISTS)
    return other and f"this is another Qwen4 size: {other}"


def is_it(files):
    try:
        return bool(files) and other_model(files[0]) is None
    except (OSError, gguf.BadModel):
        return False


def table_file(path, given=None):
    """The file with the lookup table: the one that is given, the model's own, or its second shard."""
    if given:
        return given
    return next((file for file in gguf.shards(path) if os.path.isfile(file) and table.NAME in gguf.Header(file).kinds), None)


def check_model(path, given=None):
    """Raises for a file that the engine cannot run. given: a separate file with the lookup table"""
    other = other_model(path)
    if other:
        raise No(other)
    header, at = gguf.Header(path), table_file(path, given)
    if not at:
        raise Unfit("its lookup table is missing, and no model folder has one that fits")
    kinds, shapes = dict(header.kinds), dict(header.shapes)
    if given and table.NAME in kinds:
        raise Unfit("there are two lookup tables, one in the model and one besides")
    if at != path:
        one = gguf.Header(at)
        kinds[table.NAME], shapes[table.NAME] = one.kinds.get(table.NAME, "nothing"), one.shapes.get(table.NAME, [])
    problem = structure.problem(kinds, shapes, ARCHITECTURE, DIMENSIONS["block_count"], TYPES, ONLY_THERE)
    if problem:
        raise Unfit(problem + (f" (the model is split into {len(gguf.shards(path))} files)" if len(gguf.shards(path)) > 2 else ""))


def ask(line, folder, engine):
    """The engine's own answer to whether it can run these files: it reads the tokenizer, compares the chat format with the file's
    template and lays out every tensor, without taking memory for the model. Raises Unfit, or returns what it says."""
    try:
        run = subprocess.run([*line, turn.CHECK], capture_output=True, text=True, errors="replace", timeout=CHECK, env=environment(os.environ, folder), check=False)
    except subprocess.TimeoutExpired:
        raise No(f"its check of the file took more than {CHECK} seconds") from None
    if run.returncode == 0:
        return run.stdout
    why = (run.stderr.strip().splitlines() or ["no reason given"])[-1]
    if "invalid option: --check" in run.stderr:
        raise No(f"it is older than {PROJECT}. Build it again: {COMMAND} build {engine}")
    raise Unfit(why.removeprefix(f"{os.path.basename(line[0])}: "))


def check_gpu():
    if not gpu.tested() and not (gpu.amd() and config.read().get("untested_gpu")):
        raise No("it was not tested on this GPU")


def available():
    """Bytes that programs can still get. The graphics driver keeps some of what a closed program had, often 1 GiB. It gives that to
    the next one that needs it, but Linux does not count it as available. GPUReclaim is missing on Linux older than 6.19."""
    with open(MEMORY, encoding="ascii") as file:
        return sum(int(line.split()[1]) << 10 for line in file if line.startswith(("MemAvailable:", "GPUReclaim:")))


def weights(files):
    """Bytes of these files without the lookup table, which stays on disk."""
    return sum(os.path.getsize(f) - gguf.Header(f).tensor_size(table.NAME) for f in files)


def room(files):
    """Bytes for the context: (in the free memory, in what the graphics chip may use). Below zero if not even the model fits."""
    model = weights(files)
    graphics = gpu.limit() - gpu.used() - gpu.MARGIN - model
    return available() - memory.mode().qwen4 - model - CHAT_CACHE * MIB, graphics if memory.mode() is memory.FULL else 1 << 60


def largest_context(files):
    """What fits now. Below zero if not even the model does."""
    return min(room(files)) // PER_TOKEN // 1024 * 1024


def too_large_for_core(files, least):
    """Why llama.cpp could not hold this model in memory either, or None. least: bytes that must stay available"""
    missing = weights(files) + CORE_WORKING + least - available()
    return f"{missing / 2**30:.1f} GiB of memory is missing for slower llama.cpp too" if missing > 0 else None


def check_memory(files, context, chosen):
    left, graphics = room(files)
    if min(left, graphics) < PER_TOKEN * context:
        largest = largest_context(files)
        advice = f"The largest context that fits now is {largest}" if largest >= 4096 else "No context fits now"
        if left >= PER_TOKEN * context:
            raise No(f"{memory.limited(context, PER_TOKEN, left, graphics, gpu.limit())}. {advice}")
        spare = memory.mode().qwen4
        raise No(f"a context of {context} tokens ({chosen}) would leave {(spare + left - PER_TOKEN * context) / 2**30:.2f} GiB of "
                 f"memory free, and {spare / 2**30:.2g} must stay free. {advice}")


def drafter(given):
    """(file or None, what to log). The owner's drafter goes first, then the one Unsloth names."""
    if not DRAFTING.keys() & given.keys():
        return None, "drafting is off in Unsloth"  # Unsloth's automatic mode always passes --spec-type
    for path, whose in ((config.path("drafter"), f"from the {PROJECT} settings"), (given.get("--model-draft"), "from Unsloth")):
        if not path:
            continue
        try:
            header = gguf.Header(path)
        except (OSError, gguf.BadModel) as error:
            raise No(f"the drafter {os.path.basename(path)} {whose} cannot be read: {error}") from None
        if header.metadata.get("general.architecture") == "dflash" and set(header.types) <= DRAFTER_TYPES:
            return path, f"drafter {os.path.basename(path)} {whose}"
    return None, "no drafter that Citron can use is set"


def program():
    folder = config.path("citron")
    if not folder:
        raise No("it is not installed")
    path = os.path.join(folder, "bin", "citron")
    if not os.access(path, os.X_OK):
        raise No(f"{path} is missing or cannot be run")
    return path


def command(args, env):
    """(command, port, what to log, what `status` needs to know about its memory) for this launch, or No."""
    given = options(args)
    folder, line = config.path("citron"), [program()]
    model = given.get("--model")
    if not model:
        raise No("no model file is named")
    check_model(model, given.get("--ple"))
    # A leaked variable changes llama.cpp's behaviour just like an option.
    leaked = sorted(name for name in env if name.startswith("LLAMA_ARG_"))
    if leaked:
        raise No(f"it does not know the variable {leaked[0]}")
    check_gpu()
    try:
        port, context = int(given.get("--port", 8080)), int(given.get("--ctx-size", 0))
    except ValueError:
        raise No("the port or the context size is not a number") from None
    longest = gguf.Header(model, tensors=False).metadata.get(ARCHITECTURE + ".context_length", 0)
    most = min(memory.mode().auto["qwen4"] or longest, longest or 1 << 60)
    fitted = memory.mode().auto["qwen4"] and "--fit-ctx" not in given  # Unsloth's Auto: the largest that fits is chosen here
    if context <= 0 or fitted:
        context = most
    draft, note = drafter(given)
    image = given.get("--mmproj")
    chosen = "set in Unsloth" if "--fit-ctx" in given else "Unsloth's Auto"  # Unsloth sends --fit-ctx only with a size you set
    files = ["--model", model, *(["--ngram", given["--ple"]] if given.get("--ple") else []), "--context-size", str(context)]
    try:
        ask([*line, *files, *(["--draft", draft] if draft else [])], folder, "qwen4")
    except Unfit as error:
        if not draft:
            raise
        ask([*line, *files], folder, "qwen4")  # only the drafter does not go with this file
        draft, note = None, f"no drafter: {os.path.basename(draft)} does not go with this model ({error})"
    read = [f for f in (model, draft, image) if f]
    limit = ""
    if fitted:
        left, graphics = room(read)
        context = min(context, max(4096, memory.whole(min(left, graphics) // PER_TOKEN)))
        files[-1] = str(context)
        limit = memory.limited(most, PER_TOKEN, left, graphics, gpu.limit())
        chosen = "the largest that fits" if context < most else "the most that is used with Unsloth's Auto"
    check_memory(read, context, chosen)
    note = f"{note}, context {context} ({chosen}){'; ' + limit if limit else ''}, {'pictures work' if image else 'no pictures: no image file next to the model'}"
    line += ["--listen", f"{given.get('--host', '127.0.0.1')}:{port}", *files, "--cache-ram", str(CHAT_CACHE)]
    for option, value in (("--model-id", given.get("--alias")), ("--api-key-file", given.get("--api-key-file")),
                          ("--mmproj", image), ("--draft", draft)):
        if value:
            line += [option, value]
    fit = {"kind": "qwen4", "gpu": weights(read), "besides": CHAT_CACHE * MIB, "per_token": PER_TOKEN, "most": most}
    return line, port, note, fit


def environment(env, folder=None):
    """For the engine in this folder. It brings its own llama.cpp, so Unsloth's library folder must not get in the way."""
    folder = folder or config.path("citron") or ""
    dropped = ("LD_LIBRARY_PATH", "LD_PRELOAD", "RUBYOPT", "RUBYLIB")
    env = {**{k: v for k, v in env.items() if k not in dropped}, "CITRON_ANY_GPU": "1"}
    # Both are there if engines.py built it.
    gems, ruby = os.path.join(folder, "gems"), os.path.join(folder, "ruby")
    if os.path.isdir(gems):
        env["GEM_PATH"] = gems
    if os.path.isdir(ruby):
        env["PATH"] = f"{ruby}:{env.get('PATH', os.defpath)}"
    return env
