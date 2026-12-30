"""The command. What it changes is in the settings file, and `build` also makes the engines."""
import os
import sys

from . import citron, config, core, doctor, drafter as qwen4_drafter, engines, gguf, loading, memory as memory_modes, nemochonk, notify, reclaim, router, status, table, turn, update as updates
from .name import COMMAND, NAME

PARTS = {"clip": "image part", "dflash": "drafter"}
BESIDE = ("dflash-", "mtp-")  # drafters in the model's folder

USAGE = f"""usage: {COMMAND} status         the model that runs now, its engine and context, and the free memory
       {COMMAND} explain FILE   which engine runs this model, and why
       {COMMAND} models         the models on this laptop
       {COMMAND} link FILE      a Qwen4 whose second file is missing: put it together with links, so that Unsloth can load it
       {COMMAND} doctor         checks everything {NAME} needs, and says how to fix a problem
       {COMMAND} build qwen4|nemochonk|muse  download and build the faster engine for this model, and use it
       {COMMAND} drafter        download and convert the drafter for Qwen4, which makes writing code faster. Asks first
       {COMMAND} update FOLDER  run models on the patched llama.cpp in this folder from now on
       {COMMAND} rollback       go back to the one before
       {COMMAND} photos on|off  whether NemoChonk can see photos. Off saves memory
       {COMMAND} ngram on|off   whether NemoChonk drafts text that was in the chat before. On is faster for editing
       {COMMAND} engine on|off  whether NemoChonk runs on the engine made for it. Off: always on llama.cpp
       {COMMAND} memory full|safe  how much memory stays free. Full: larger chats, but the model is stopped if other apps need much
       {COMMAND} models update  looks for new versions of your models, and asks before it downloads one
       {COMMAND} updates on|off the same once a week, with a notification
       {COMMAND} notify off|problems|all  which notifications to show. Without this setting: problems

Settings in {config.PATH}, all optional:
  "model_folders"  where to look besides the Hugging Face cache
  "citron"         the folder of Citron, the engine for Qwen4
  "drafter"        the drafter file for Qwen4 on Citron
  "core"           the folder of the patched llama.cpp, or "unsloth" to switch back to Unsloth's own
  "load_without_mmap"  false: load models exactly as Unsloth asks
  "nemochonk_drafter"  true: use the drafter with NemoChonk
  "nemochonk_engine"   the folder of the engine made for NemoChonk
  "untested_gpu"   true: also try the engines on an AMD graphics chip that was never tested"""


def main(args, folder):
    try:
        if len(args) == 2 and args[0] == "explain":
            return explain(args[1], folder)
        if len(args) == 2 and args[0] == "link":
            return link(args[1], folder)
        if args == ["status"]:
            return status.main()
        if args == ["models"]:
            return models()
        if args == ["models", "update"]:
            return updates.by_hand(input)
        if args == ["models", "check"]:  # what the timer starts
            return updates.by_timer()
        if args in (["updates", "on"], ["updates", "off"]):
            return weekly(args[1] == "on", os.path.dirname(folder))
        if args == ["doctor"]:
            return doctor.main(folder)
        if len(args) == 2 and args[0] == "build" and args[1] in engines.SETTINGS:
            engines.build(args[1])
            return 0
        if args == ["drafter"]:
            return qwen4_drafter.get(lambda: input("Download it now? yes or no [no]: "))
        if len(args) == 2 and args[0] == "update":
            return update(args[1])
        if args == ["rollback"]:
            return rollback()
        if args in (["photos", "on"], ["photos", "off"]):
            return photos(args[1] == "on")
        if args in (["ngram", "on"], ["ngram", "off"]):
            return ngram(args[1] == "on")
        if args in (["engine", "on"], ["engine", "off"]):
            return engine(args[1] == "on")
        if len(args) == 2 and args[0] == "memory" and args[1] in memory_modes.MODES:
            return memory(args[1])
        if len(args) == 2 and args[0] == "notify" and args[1] in notify.LEVELS:
            return notifications(args[1])
    except BrokenPipeError:
        return 0
    except EOFError:
        print(f"{COMMAND}: no answer, so nothing was done", file=sys.stderr)
        return 1
    except (OSError, ValueError, doctor.Problem, updates.Problem) as error:
        print(f"{COMMAND}: {error}", file=sys.stderr)
        return 1
    print(USAGE, file=sys.stderr)
    return 2


def update(where):
    """Each build keeps its own folder, so the one before stays as it is."""
    where = os.path.realpath(os.path.expanduser(where))
    now = config.path("core") or core.OFF
    if now != core.OFF and os.path.realpath(now) == where:
        print("This build is already in use.")
        return 0
    version = doctor.runs(where)  # a build that does not work never gets this far
    config.write(core=where, core_before=now)
    return changed(version)


def rollback():
    settings = config.read()
    before = settings.get("core_before", core.OFF)
    if before == settings.get("core", core.OFF):
        print("Unsloth's own build is already in use, and there is none before it.")
        return 0
    version = doctor.runs(core.folder() if before == core.OFF else os.path.expanduser(before))
    config.write(core=before, core_before=settings.get("core", core.OFF))
    return changed(version)


def weekly(on, folder):
    if not on:
        print("Off." if updates.turn_off(folder) else "It was not on.")
        return 0
    updates.turn_on(folder)
    print(f"On. Once a week {NAME} compares your models with those of {updates.AUTHOR} on Hugging Face. Nothing is downloaded before you click Update.")
    return 0


def photos(on):
    config.write(nemochonk_photos=on)
    print(f"Photos are {'on' if on else 'off'} for NemoChonk. Load the model again to apply this.")
    return 0


def ngram(on):
    config.write(nemochonk_ngram=on)
    print(f"N-gram drafting is {'on' if on else 'off'} for NemoChonk. Load the model again to apply this.")
    return 0


def engine(on):
    config.write(nemochonk_engine_on=on)
    try:
        nemochonk.engine()
        print("NemoChonk runs on the engine made for it when there is enough free memory. Load the model again to apply this.")
    except nemochonk.No as no:
        print(f"NemoChonk runs on llama.cpp: {no}." + (" Load the model again to apply this." if not on else ""))
    return 0


def memory(name):
    config.write(memory=name)
    mode = memory_modes.MODES[name]
    print(f"Memory mode: {name}. NemoChonk starts if {memory_modes.amount(mode.start)} stays available and is stopped below {memory_modes.amount(mode.least)}. "
          f"Qwen4 leaves {memory_modes.amount(mode.qwen4)} free." + (" Close other apps before you load a model." if mode is memory_modes.FULL else "") + " Load the model again to apply this.")
    return 0


def notifications(level):
    config.write(notify=level)
    print({"off": "No notifications.", "all": "Notifications for everything: loading, unloading and problems.",
           "problems": "Notifications only for problems: slower llama.cpp instead of the best engine, no memory left, or a failure."}[level])
    return 0


def changed(version):
    where = config.path("core")
    name = "Unsloth's own llama.cpp" if where == core.OFF else where
    print(f"Models now run on {name} ({version}).\n"
          "A model that is loaded keeps running as it is. Restart Unsloth once: it remembers what a server can do.\n"
          f"To undo this: {COMMAND} rollback")
    return 0


def size(path):
    """(GiB of the whole model, number of missing files)."""
    files = gguf.shards(path)
    there = [f for f in files if os.path.isfile(f)]
    return sum(os.path.getsize(f) for f in there) / 2**30, len(files) - len(there)


def drafter(path, engine):
    """The one that will be used, as far as that is known before Unsloth starts the model."""
    if engine == citron.NAME:
        try:
            return citron.drafter({"--spec-type": ""})[1].removeprefix("drafter ")
        except citron.No as problem:
            return str(problem)
    if nemochonk.is_it([path]):
        settings = config.read()
        found = nemochonk.drafter_beside([path]) if settings.get("nemochonk_drafter") else None
        if found:
            return os.path.basename(found)
        return "none" + (", only repeated text is drafted" if settings.get("nemochonk_ngram", True) else "")
    beside = [name for name in sorted(os.listdir(os.path.dirname(path) or ".")) if name.endswith(".gguf") and name.startswith(BESIDE)]
    return f"{beside[0]}, if Unsloth passes it on" if beside else "none, unless one is chosen in Unsloth"


def link(path, folder):
    """Unsloth does not offer a model that lacks its second file. It does offer links to both, in a folder that the owner adds."""
    if not citron.is_it([path]):
        raise ValueError(f"{os.path.basename(path)} is not Qwen4-35B-A3B, so it needs no lookup table")
    where, extra, note = table.complete(path, folder)
    if not note:
        problem = None if citron.table_file(path) else "no model folder has a lookup table that fits. Download the uploader's ngram file"
        print(f"{COMMAND}: {problem}" if problem else "Nothing to do: this model already has its lookup table.", file=sys.stderr if problem else sys.stdout)
        return 1 if problem else 0
    if extra:
        print(f"Nothing to link: {note}, and {NAME} passes it on by itself.")
        return 0
    print(f"Linked: {where}\nNow {note}\nIn Unsloth, add this model folder once: {os.path.join(folder, table.FOLDER)}")
    return 0


def as_unsloth(path):
    """The options that decide which engine runs a model, as far as they are known before Unsloth starts it."""
    folder = os.path.dirname(os.path.abspath(path))
    images = [os.path.join(folder, name) for name in sorted(os.listdir(folder)) if name.startswith("mmproj") and name.endswith(".gguf")]
    return ["--model", path, "--ctx-size", "4096" if citron.is_it([path]) else "0", "--spec-type", "none", *(["--mmproj", images[0]] if images else [])]


def explain(path, folder):
    header = gguf.Header(path)
    meta = header.metadata
    architecture = str(meta.get("general.architecture", "unknown"))
    gib, missing = size(path)
    # The same steps as in a real launch, which first moves idle apps to swap for this model.
    if nemochonk.is_it([path]) and not turn.others():
        reclaim.idle_apps()
    args, files, found = router.with_table(as_unsloth(path), gguf.shards(path), folder)
    chosen = router.plan(args, files)
    engine, reason = chosen.engine or "none, it does NOT START", chosen.why
    print(f"File:          {os.path.basename(path)}")
    print(f"Name:          {meta.get('general.name', 'not given')}")
    print(f"Architecture:  {architecture}")
    print(f"Layers:        {meta.get(f'{architecture}.block_count', 'not given')}")
    print(f"Max context:   {meta.get(f'{architecture}.context_length', 'not given')}")
    print(f"Size:          {gib:.1f} GiB" + (f", {missing} file(s) missing" if missing else ""))
    print("Tensor types:  " + ", ".join(f"{n} {c}" for n, c in sorted(header.types.items(), key=lambda t: -t[1])))
    if architecture in PARTS:
        print(f"Engine:        none, this is a {PARTS[architecture]} used together with a model")
    else:
        print(f"Engine:        {engine}\nWhy:           {reason}")
        if engine == citron.NAME:
            files = [value for option in ("--model", "--draft", "--mmproj") for value in router.values(chosen.command, {option})]
            print(f"Context:       up to {citron.largest_context(files)} tokens fit in the free memory now. With more it runs on llama.cpp")
        if found:
            print(f"Lookup table:  {found.removeprefix('its lookup table is ')}")
        for other in turn.others():
            print(f"Note:          {other} is loaded now and counts as used memory. Unload it, then ask again")
        print(f"Drafter:       {drafter(path, engine)}")
        _, why = core.build_for([path])
        print("llama.cpp:     " + (f"Unsloth's own: {why}" if why else "patched") + (", if Citron cannot run it" if engine != router.CORE else ""))
        kept = loading.table_on_disk(files if found else router.there(gguf.shards(path)))
        if kept:
            print(f"Loading:       its {kept / 2**30:.1f} GiB lookup table stays on disk")
    return 0


def models():
    seen = set()
    for folder in config.model_folders():
        if not os.path.isdir(folder):
            print(f"{COMMAND}: no such folder: {folder}", file=sys.stderr)
            continue
        for root, _, names in sorted(os.walk(folder)):
            for name in sorted(names):
                path = os.path.join(root, name)
                match = gguf.SHARD.search(name)
                if not name.endswith(".gguf") or (match and match[1] != "00001"):
                    continue
                real = os.path.realpath(path)
                if real in seen:
                    continue
                seen.add(real)
                show(path)
    if not seen:
        print("No models found.")
    return 0


def made_for(path):
    """The engine for this model if there is enough free memory. `explain` looks more closely."""
    if citron.is_it([path]) and config.path("citron"):
        return citron.NAME
    return nemochonk.ENGINE if nemochonk.is_it([path]) and config.path("nemochonk_engine") else router.CORE


def show(path):
    try:
        architecture = str(gguf.Header(path, tensors=False).metadata.get("general.architecture", "unknown"))
        gib, missing = size(path)
        if missing and citron.is_it([path]) and (found := table.find(path)):  # a launch finds it there too
            gib, missing = gib + os.path.getsize(found) / 2**30, 0
    except (OSError, gguf.BadModel) as error:
        print(f"  cannot read  {os.path.basename(path)}: {error}")
        return
    use = PARTS.get(architecture) or made_for(path)
    print(f"{gib:6.1f} GiB  {architecture:<13} {use:<22} {os.path.basename(path)}" + ("  (files missing)" if missing else ""))
