"""Picks an engine for one launch and becomes it."""
import contextlib
import os
import sys
import threading
import time
import typing

from . import child, citron, config, core, gguf, loading, memory, needs, nemochonk, notify, reclaim, status, table, turn, update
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


class Plan(typing.NamedTuple):
    """What a launch will do."""
    engine: str | None  # None: the model does not start
    why: str  # for the log
    command: list = ()  # for a special engine: the whole command. For llama.cpp: the arguments
    port: int = 0
    instead: bool = False  # llama.cpp, because the engine made for this model cannot take it
    layers: int = 0  # of NemoChonk's experts, on the CPU
    fit: dict | None = None  # for `status`: what the model takes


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


def plan(args, files):
    """What a launch with these arguments does. start() carries it out, and `explain` shows it."""
    if nemochonk.is_it(files):
        return plan_nemochonk(args, files)
    qwen4 = citron.is_it(files)
    if qwen4 and not citron.table_file(files[0], (values(args, SHARD_OPTIONS) or [None])[-1]):
        return Plan(None, "its lookup table is missing, and no model folder has one that fits. Download the uploader's ngram file too")
    made_for_it = False
    try:
        made_for_it = qwen4 and bool(config.path("citron"))
        command, where, note, fit = citron.command(args, os.environ)
        return Plan(citron.NAME, note, command, where, fit=fit)
    except (citron.No, OSError, ValueError) as error:
        why = f"not Citron: {error}"
    missing = citron.too_large_for_core(there(files), memory.mode().least) if made_for_it else None
    if missing:
        return Plan(None, f"{why.removeprefix('not ')}. {missing}")
    return Plan(CORE, why, args, instead=made_for_it)


def plan_nemochonk(args, files):
    """NemoChonk has a rule of its own. Unsloth's options alone could take all the memory.

    With too little memory for its engine it does not start: a start that turns out slow surprises more than a clear message.
    llama.cpp runs it if the owner chose that, or if the engine cannot run the file and all of it fits in memory."""
    try:
        settings = config.read()
        photos = values(args, nemochonk.PHOTOS)[-1:] if settings.get("nemochonk_photos") else []
        drafter = nemochonk.drafter_beside(files) if settings.get("nemochonk_drafter") else None
        asked = int((values(args, {"-c", "--ctx-size"}) or [0])[-1]), bool(values(args, {"-fitc", "--fit-ctx"}))
        context = nemochonk.context(*asked)
        ngram = settings.get("nemochonk_ngram", True)
        why, unfit = "", False
        try:
            command, where, note, fit = nemochonk.engine_command(args, files, nemochonk.context(*asked, memory.mode().auto["nemochonk"]), photos, drafter, ngram)
            return Plan(nemochonk.ENGINE, note, command, where, fit=fit)
        except (nemochonk.No, OSError, ValueError) as error:
            unfit = isinstance(error, nemochonk.Unfit)
            if unfit:
                missing = nemochonk.too_large_for_core(files, context)
                if missing:
                    raise nemochonk.No(f"{nemochonk.ENGINE}: {error}. {missing}") from None
            elif config.path("nemochonk_engine") and settings.get("nemochonk_engine_on", True) and not photos and not drafter:
                raise
            if config.path("nemochonk_engine"):
                why = f"not the {nemochonk.ENGINE}: {error}; "
        args, count, note = nemochonk.arrange(args, files, context, photos, drafter, ngram)
        return Plan(CORE, f"{why}{drafting(args)}, {note}", args, port(args) or 8080, unfit, count)
    except (nemochonk.No, OSError, ValueError) as error:
        return Plan(None, str(error))


def there(files):
    return [file for file in files if os.path.isfile(file)]


def with_table(args, files, folder):
    """(arguments, files, what to log). Finds the lookup table of a Qwen4 whose uploader keeps it somewhere else."""
    if not citron.is_it(files) or values(args, SHARD_OPTIONS):
        return args, files, ""
    path, extra, note = table.complete(files[0], folder)
    if not note:
        return args, files, ""
    args = [*nemochonk.without(args, MODEL_OPTIONS), "--model", path, *extra]
    return args, model_files(args), note


def say(args, files, engine, reason, context=None, fit=None):
    """For the server's log, and for `status`."""
    # Unsloth's build keeps this process number, Citron and the patched build run right below it, so the line can be matched to a running server.
    print(f"{COMMAND}: pid {os.getpid()}, {time.strftime('%Y-%m-%d %H:%M:%S')}: {os.path.basename(files[0])}: "
          f"{engine}, {reason}", file=sys.stderr, flush=True)
    if not NO_CHAT.intersection(args):
        status.note(model=name(args, files), engine=engine, reason=reason, context=context or asked_context(args), port=port(args), fit=fit)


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


def run_special(args, files, chosen):
    """Run the model on the engine made for it, and end with it. Returns why it was not ready."""
    say(args, files, chosen.engine, chosen.why, asked_context(chosen.command), chosen.fit)
    model, mode = name(args, files), memory.mode()
    watch = {"least": mode.least, "warn": mode.warn, "relieve": reclaim.idle_apps, "every": mode.every, "patience": mode.patience}
    if chosen.engine == citron.NAME:
        failure = child.run(chosen.command, chosen.port, citron.environment(os.environ), on_its_engine(model, citron.NAME), model=model, **(watch if mode.watch_qwen4 else {}))
        if needs.low(["qwen4"]):
            failure += f", probably because of the low graphics memory limit, see {COMMAND} doctor"
        return f"Citron failed before it was ready ({failure}) and its memory is free again"
    failure = child.run(chosen.command, chosen.port, citron.environment(os.environ, config.path("nemochonk_engine")), on_its_engine(model, f"the {nemochonk.ENGINE}"),
                        model=model, **watch)
    return f"the {nemochonk.ENGINE} failed before it was ready ({failure}) and its memory is free again"


def stop(model, why):
    notify.problem("start", model, f"{model} did not start: {why.partition('. ')[0]}")
    sys.exit(f"{COMMAND}: {model} did not start: {why}")


def run_nemochonk_on_core(args, files, chosen):
    """With its own rule and its own watch over the memory, and end with it. Returns why it was not ready."""
    model, ready, mode = name(args, files), threading.Event(), memory.mode()
    say(chosen.command, files, CORE, chosen.why)
    if chosen.instead:
        slower("fallback", model, chosen.why.partition("; ")[0].removeprefix(f"not the {nemochonk.ENGINE}: "))

    def started():
        ready.set()
        notify.fixed(model, "start")
        notify.news(f"{model} runs on llama.cpp")

    def help_loading(pid):
        if len(files) == 1:
            nemochonk.help_loading(files[0], chosen.layers, pid, ready)

    try:
        failure = child.run([core.server(), *chosen.command], chosen.port, core.environment(os.environ), started, mode.least,
                            help_loading, mode.core_warn, model=model, every=mode.every, patience=mode.patience)
    except OSError as error:
        failure = str(error)
    return failure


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
        args = start(args, files, folder)
    server = core.server()
    os.execve(server, [server, *args], core.environment(os.environ))


def updated(args, files):
    """The model if it was updated and has not answered yet, else None. An update never keeps a model from loading."""
    try:
        path = update.before_launch(files)
    except Exception as error:  # whatever is wrong with what the updater remembers
        print(f"{COMMAND}: the update of this model does not go on: {error}", file=sys.stderr, flush=True)
        path = None
    child.on_ready[:] = [lambda: update.try_out(path, port(args) or 8080, api_key(args))] if path else []
    return path


def api_key(args):
    for key_file in values(args, {"--api-key-file"})[-1:]:
        with contextlib.suppress(OSError, IndexError), open(key_file, encoding="utf-8") as file:
            return file.read().split()[0]
    return (values(args, {"--api-key"}) or [""])[-1].partition(",")[0]


def start(args, files, folder):
    """Run the model on the best engine that works. Returns the arguments for Unsloth's own build if it is that one's turn."""
    chat, model = not NO_CHAT.intersection(args), name(args, files)
    if chat:
        try:
            turn.take()
        except turn.Busy as busy:
            notify.problem("busy", model, f"{model} did not start: {str(busy).partition('. ')[0]}")
            sys.exit(f"{COMMAND}: {model} did not start: {busy}")
        notify.fixed(model, "busy")
    asked, trial = (args, files, folder), updated(args, files) if chat else None

    def bad(failure):
        """An updated model that cannot be loaded gives way to its old version. Too little memory is not its fault."""
        if not trial or child.NO_MEMORY in failure:
            return False
        try:
            update.failed(trial, failure)
        except Exception as error:  # the old version is not back, so another start would fail as well
            print(f"{COMMAND}: the old version of this model cannot be put back: {error}", file=sys.stderr, flush=True)
            return False
        turn.give_back()
        return True

    try:
        args, files, found = with_table(args, files, folder)
    except (OSError, ValueError) as error:
        found = f"the search for the model's lookup table failed: {error}"
    if found:
        print(f"{COMMAND}: {found}", file=sys.stderr, flush=True)
    nemo = chat and nemochonk.is_it(files)
    if nemo:
        reclaim.idle_apps()
    kind, chosen = "fallback", plan(args, files) if chat else Plan(CORE, "a helper of Unsloth", args)
    if chosen.engine is None:
        stop(model, chosen.why)
    if nemo and chosen.engine == CORE:
        failure = run_nemochonk_on_core(args, files, chosen)
        if bad(failure):
            return start(*asked)
        stop(model, failure)
    reason = chosen.why
    if chosen.engine != CORE:
        reason = run_special(args, files, chosen)
        if bad(reason):
            return start(*asked)
        missing = "" if nemo else citron.too_large_for_core(files, memory.mode().least)
        if nemo or missing:
            stop(model, reason + (f". {missing}" if missing else ""))
        kind, chosen = "failed", chosen._replace(instead=True)
    patched, why = core.build_for(files)
    if patched and not chat:
        patched, why = None, "helpers run on Unsloth's own build"
    if patched and port(args) is None:
        patched, why = None, "the port is not a number"
    if why:
        reason += f"; {why}"
    if chat:
        # A model that Citron is made for should never end up here unnoticed.
        if chosen.instead:
            slower(kind, model, reason.removeprefix("not Citron: "))
        else:
            notify.news(f"{model} runs on llama.cpp")
        reason = f"{drafting(args)}; {reason}"
    kept = loading.table_on_disk(files)
    if kept:
        if values(args, {"--lazy-mode"})[-1:] != ["on"]:
            args = [*args, "--lazy-mode", "on"]  # works with every load mode, and the last one wins
        reason += f"; its {kept / 2**30:.1f} GiB lookup table stays on disk"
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
        if bad(failure):
            return start(*asked)
        reason = f"the patched build failed before it was ready ({failure}) and its memory is free again"
        notify.problem("patched", model, f"{model} runs on Unsloth's llama.cpp: the patched build failed")
    say(args, files, CORE, reason)
    if trial:  # to see whether it works. Otherwise Unsloth's build takes the place of this process
        failure = child.run([core.server(), *args], port(args) or 8080, core.environment(os.environ), lambda: None, model=model)
        if bad(failure):
            return start(*asked)
        stop(model, failure)
    return args
