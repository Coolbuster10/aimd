"""Picks an engine for one launch and becomes it."""
import os
import sys
import threading
import time

from . import child, citron, config, core, gguf, loading, needs, nemochonk, notify, reclaim, status, turn
from .name import COMMAND, NAME

PROBES = {"-h", "--help", "--usage", "--version", "--list-devices"}
MODEL_OPTIONS = {"-m", "--model"}
DRAFTER_OPTIONS = {"-md", "--model-draft", "--spec-draft-model"}
OTHER_FILES = {"-mm", "--mmproj", "--lora"}
CACHE_TYPES = {"-ctk", "-ctv", "-ctkd", "-ctvd", "--cache-type-k", "--cache-type-v", "--cache-type-k-draft", "--cache-type-v-draft",
               "--spec-draft-type-k", "--spec-draft-type-v"}
SHARD_OPTIONS = {"--ple", "--shard"}
NO_CHAT = turn.NO_CHAT
CORE = f"{NAME} Core (llama.cpp)"
PATCHED = f"{NAME} Core (patched llama.cpp)"


def values(args, options):
    """Every value given for these options, in order."""
    found = []
    for i, arg in enumerate(args):
        name, equals, value = arg.partition("=")
        if arg in options and i + 1 < len(args):
            found.append(args[i + 1])
        elif equals and name in options:
            found.append(value)
    return found


def model_files(args):
    """The model's files, the one to open first in front. Empty if none is named. The last -m wins, as in llama.cpp."""
    models = values(args, MODEL_OPTIONS)
    if not models:
        return []
    return gguf.shards(models[-1]) + [f for value in values(args, SHARD_OPTIONS) for f in value.split(",")]


def choose(path):
    """(engine, reason) for a model file, before the options and the free memory are known."""
    try:
        citron.program()
        citron.check_model(path)
    except (citron.No, OSError, ValueError) as error:
        return CORE, f"not Citron: {error}"
    return citron.NAME, "it is the fastest engine for this model, if the options and the free memory allow it"


def say(args, files, engine, reason, context=None):
    """For the server's log, and for `status`."""
    # Unsloth's build keeps this process number, Citron and the patched build run right below it, so the line can be matched to a running server.
    print(f"{COMMAND}: pid {os.getpid()}, {time.strftime('%Y-%m-%d %H:%M:%S')}: {os.path.basename(files[0])}: "
          f"{engine}, {reason}", file=sys.stderr, flush=True)
    if not NO_CHAT.intersection(args):
        status.note(model=name(args, files), engine=engine, reason=reason, context=context or asked_context(args), port=port(args))


def name(args, files):
    """What Unsloth calls the model."""
    return (values(args, {"-a", "--alias"}) or [""])[-1] or os.path.basename(files[0])


def asked_context(args):
    """The context size in the options, 0 if llama.cpp or the model decides."""
    try:
        return int((values(args, {"-c", "--ctx-size", "--context-size"}) or [0])[-1])
    except ValueError:
        return 0


def on_its_engine(model, engine):
    """What to do when a special engine is ready."""
    def ready():
        notify.fixed(model, "fallback", "failed", "start")
        notify.news(f"{model} runs on {engine}")
    return ready


def slower(kind, model, why):
    notify.problem(kind, model, f"{model} runs on slower llama.cpp: {why.partition('. ')[0]}")


def drafting(args):
    """What drafts in this launch on llama.cpp."""
    kind = (values(args, {"--spec-type"}) or [""])[-1]
    drafter = values(args, DRAFTER_OPTIONS)[-1:]
    if drafter and kind != "none":
        return f"drafter {os.path.basename(drafter[0])}"
    if "draft-mtp" in kind:
        return "drafter inside the model"
    return "no drafter" + (", only repeated text is drafted" if "ngram" in kind else "")


def special(args, files):
    """Run Citron if it can take this launch. Returns ("fallback", why not) or ("failed", why it was not ready)."""
    try:
        command, where, note = citron.command(args, os.environ)
    except (citron.No, OSError, ValueError) as error:
        return "fallback", f"not Citron: {error}"
    say(args, files, citron.NAME, note, asked_context(command))
    model = name(args, files)
    failure = child.run(command, where, citron.environment(os.environ), on_its_engine(model, citron.NAME), model=model)
    if needs.low(["qwen4"]):
        failure += f", probably because of the low graphics memory limit, see {COMMAND} doctor"
    return "failed", f"Citron failed before it was ready ({failure}) and its memory is free again"


def port(args):
    """Where Unsloth will look for the server, or None if that is not a number."""
    try:
        return int((values(args, {"--port"}) or [8080])[-1])
    except ValueError:
        return None


def without_mmap(args, files):
    """What to log if everything this launch reads fits in memory, else loading.No."""
    context = int((values(args, {"-c", "--ctx-size"}) or [0])[-1])
    drafts = [file for path in values(args, DRAFTER_OPTIONS)[-1:] for file in gguf.shards(path)]
    others = [path for value in values(args, OTHER_FILES) for path in value.split(",")]
    return loading.check(files, others, drafts, context, 4 if "f32" in values(args, CACHE_TYPES) else 2)


def made_for_it(args, files, context, photos, drafter, ngram):
    """Run NemoChonk on its own engine if that can take this launch. Returns ("fallback" or "failed", why), or (None, "") if
    the owner did not install it."""
    try:
        command, where, note = nemochonk.engine_command(args, context, photos, drafter, ngram)
    except (nemochonk.No, OSError, ValueError) as error:
        return ("fallback", f"not the {nemochonk.ENGINE}: {error}") if config.path("nemochonk_engine") else (None, "")
    say(args, files, nemochonk.ENGINE, note, asked_context(command))
    model = name(args, files)
    failure = child.run(command, where, citron.environment(os.environ, config.path("nemochonk_engine")), on_its_engine(model, f"the {nemochonk.ENGINE}"),
                        nemochonk.LEAST, warn=nemochonk.ENGINE_WARN, relieve=reclaim.idle_apps, model=model)
    return "failed", f"the {nemochonk.ENGINE} failed before it was ready ({failure}) and its memory is free again"


def too_large(args, files):
    """Run NemoChonk with its own rule, and end with it. Unsloth's options alone could take all the memory, so there is no fallback.
    llama.cpp runs it only for an owner who chose that: a start that turns out slow surprises more than a clear message."""
    model = name(args, files)
    try:
        settings = config.read()
        photos = values(args, nemochonk.PHOTOS)[-1:] if settings.get("nemochonk_photos") else []
        drafter = nemochonk.drafter_beside(files) if settings.get("nemochonk_drafter") else None
        context = nemochonk.context(int((values(args, {"-c", "--ctx-size"}) or [0])[-1]), bool(values(args, {"-fitc", "--fit-ctx"})))
        moved = reclaim.idle_apps()
        ngram = settings.get("nemochonk_ngram", True)
        kind, why = made_for_it(args, files, context, photos, drafter, ngram)
        if kind and not photos and not drafter and settings.get("nemochonk_engine_on", True):
            raise nemochonk.No(why.removeprefix(f"not the {nemochonk.ENGINE}: "))
        args, count, note = nemochonk.arrange(args, files, context, photos, drafter, ngram)
        note = f"{why + '; ' if why else ''}{drafting(args)}, {note}, {moved / 2**20:.0f} MiB of open apps moved to swap"
        say(args, files, CORE, note)
        ready = threading.Event()

        def started():
            ready.set()
            notify.fixed(model, "start")
            notify.news(f"{model} runs on llama.cpp")

        failure = child.run([core.server(), *args], int((values(args, {"--port"}) or [8080])[-1]), core.environment(os.environ),
                            started, nemochonk.LEAST, lambda pid: nemochonk.help_loading(files[0], count, pid, ready), nemochonk.WARN, model=model)
    except (nemochonk.No, OSError, ValueError) as error:
        failure = str(error)
    notify.problem("start", model, f"{model} did not start: {failure.partition('. ')[0]}")
    sys.exit(f"{COMMAND}: {model} did not start: {failure}")


def main(args, folder):
    problem = core.problem()
    if problem:
        sys.exit(f"{COMMAND}: {problem}")
    patched, _ = core.patched()
    core.link(folder, patched or core.folder())
    files = model_files(args)
    if PROBES.intersection(args):
        # Unsloth parses what a probe prints, so stay silent. The build that runs the models must be the one that answers.
        if patched and core.answered(patched, args):
            sys.exit(0)
    elif files:
        args = start(args, files)
    server = core.server()
    os.execve(server, [server, *args], core.environment(os.environ))


def start(args, files):
    """Run the model on the best engine that works. Returns the arguments for Unsloth's own build if it is that one's turn."""
    chat, model = not NO_CHAT.intersection(args), name(args, files)
    if chat:
        try:
            turn.take()
        except turn.Busy as busy:
            notify.problem("busy", model, f"{model} did not start: {str(busy).partition('. ')[0]}")
            sys.exit(f"{COMMAND}: {model} did not start: {busy}")
        notify.fixed(model, "busy")
    if chat and nemochonk.is_it(files):
        too_large(args, files)
    kind, reason = special(args, files)
    patched, why = core.build_for(files)
    if patched and not chat:
        patched, why = None, "helpers run on Unsloth's own build"
    if patched and port(args) is None:
        patched, why = None, "the port is not a number"
    if why:
        reason += f"; {why}"
    if chat:
        # A model that Citron is made for should never end up here unnoticed.
        if choose(files[0])[0] == citron.NAME:
            slower(kind, model, reason.removeprefix("not Citron: "))
        else:
            notify.news(f"{model} runs on llama.cpp")
        reason = f"{drafting(args)}; {reason}"
    table = loading.table_on_disk(files)
    if table:
        if values(args, {"--lazy-mode"})[-1:] != ["on"]:
            args = [*args, "--lazy-mode", "on"]  # works with every load mode, and the last one wins
        reason += f"; its {table / 2**30:.1f} GiB lookup table stays on disk"
    if values(args, {"-lm", "--load-mode"})[-1:] == ["mmap"]:  # without this option llama.cpp already uses "none" here
        try:
            reason += f"; {without_mmap(args, files)}"
            args = [*args, "--load-mode", "none"]
        except (loading.No, OSError, ValueError) as error:
            reason += f"; loaded with mmap: {error}"
    if patched:
        say(args, files, PATCHED, reason)
        # An option it does not know ends it at once, before it loads anything. Unsloth's own build knows them all.
        failure = child.run([core.server(patched), *args], port(args), core.environment(os.environ, patched),
                            lambda: notify.fixed(model, "patched"), model=model)
        reason = f"the patched build failed before it was ready ({failure}) and its memory is free again"
        notify.problem("patched", model, f"{model} runs on Unsloth's llama.cpp: the patched build failed")
    say(args, files, CORE, reason)
    return args
