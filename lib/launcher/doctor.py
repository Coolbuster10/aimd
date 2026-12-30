"""Checks everything that is needed and shows the commands that fix each problem. It changes nothing and never runs sudo."""
import os
import re
import subprocess

from . import citron, config, core, engines, gguf, gpu, memory as memory_modes, needs, nemochonk, unsloth, update
from .name import NAME

ROOM = 16 << 30  # what Qwen4 and Muse need, besides what stays free for the laptop


class Problem(Exception):
    """What is wrong, and how to fix it."""


class Note(Exception):
    """Something worth knowing that needs no repair."""


def chosen():
    """The engines that the settings name."""
    return [name for name in needs.MODELS if config.path(engines.SETTINGS[name]) not in (None, core.OFF)
            and (name != "nemochonk" or config.read().get("nemochonk_engine_on", True))]


def settings():
    config.read(strict=True)
    for folder in config.read().get("model_folders", []):
        if not os.path.isdir(os.path.expanduser(folder)):
            raise Problem(f"the model folder {folder} is missing. Connect or mount its drive, or correct {config.PATH}")
    return "readable, and every model folder is there"


def graphics_card():
    if gpu.tested():
        return gpu.name()
    if gpu.amd() and config.read().get("untested_gpu"):
        raise Note(f"{gpu.name()}, UNTESTED. {NAME} tries its engines because you chose that")
    raise Problem(f"{gpu.name()}. {NAME} was only tested on a Radeon 880M. llama.cpp still works, the engines for Qwen4 and NemoChonk are not used."
                  + (f" To try one anyway:\n    {needs.command()} build qwen4" if gpu.amd() else ""))


def graphics_memory():
    limit = f"{gpu.limit() / needs.GIB:.1f} GiB allowed"
    if not gpu.limit():
        raise Note("unknown, because this driver does not say it")
    wanted = chosen() or needs.suggested()
    low = needs.low(wanted)
    if low:
        raise Problem(needs.limit_help(low))
    small = [name for name in wanted if not needs.fits(name)]
    if small:
        raise Problem(f"{limit}, but {needs.names(small)} probably does not fit in {needs.ram() / needs.GIB:.0f} GiB of RAM (an estimate). A higher limit would not "
                      "help. Use smaller models")
    if not wanted:
        raise Note(f"{limit}. None of the faster engines is suggested here, so there is nothing to change")
    return f"{limit}, enough for {needs.names(wanted)}"


def runs(folder):
    """The build's version, if it starts and finds a graphics card through Vulkan."""
    said = {}
    for question in ("--version", "--list-devices"):
        try:
            done = subprocess.run([core.server(folder), question], env=core.environment(os.environ, folder),
                                  capture_output=True, text=True, timeout=10)
        except (OSError, subprocess.TimeoutExpired) as error:
            raise Problem(f"{core.server(folder)} does not run: {error}") from None
        said[question] = done.stdout + done.stderr
        if done.returncode:
            raise Problem(f"{core.server(folder)} {question} fails: {said[question].strip()[-200:]}")
    if "Vulkan0" not in said["--list-devices"]:
        raise Problem("it finds no graphics card. Install the Vulkan driver, then restart the laptop:\n" + "\n".join(needs.indented(needs.tool_commands())))
    return next((line for line in said["--version"].splitlines() if line.startswith("version")), "runs")


def unsloths_build():
    if core.problem():
        raise Problem(core.problem())
    return runs(core.folder())


def patched_build():
    folder, why = core.patched()
    if folder:
        try:
            return runs(folder)
        except Problem as problem:
            raise Problem(f"{problem}. Unsloth's own build runs the models meanwhile. To go back:\n    {needs.command()} rollback") from None
    if config.path("core") in (None, core.OFF):
        raise Note(f"{why}, so Unsloth's own build runs the models. It helps Muse. To get it:\n    {needs.command()} build muse")
    raise Problem(f"{why}. Unsloth's own build runs the models meanwhile. To go back:\n    {needs.command()} rollback")


def citron_engine():
    if not config.path("citron"):
        raise Note(f"not set, so Qwen4 runs on llama.cpp, which is slower. For the faster engine:\n    {needs.command()} build qwen4")
    try:
        citron.program()
    except citron.No as no:
        raise Problem(f"{no}. Build it again:\n    {needs.command()} build qwen4\nOr correct \"citron\" in {config.PATH}") from None
    drafter = config.path("drafter")
    if drafter:
        try:
            gguf.Header(drafter, tensors=False)
        except (OSError, gguf.BadModel) as error:
            raise Problem(f"the drafter cannot be read: {error}. Connect its drive, or correct \"drafter\" in {config.PATH}") from None
    other_ruby(config.path("citron"), "qwen4")
    if not drafter:
        raise Note(f"there, but without a drafter. One makes writing code much faster:\n    {needs.command()} drafter")
    return "there, with its drafter"


def nemochonk_engine():
    if not config.path("nemochonk_engine") or not config.read().get("nemochonk_engine_on", True):
        raise Note(f"not in use, so NemoChonk runs on llama.cpp, which is slower. For the faster engine:\n    {needs.command()} {'engine on' if config.path('nemochonk_engine') else 'build nemochonk'}")
    try:
        nemochonk.engine()
    except nemochonk.No as no:
        raise Problem(f"{no}. Until then NemoChonk does not start. Build it again:\n    {needs.command()} build nemochonk\nOr use llama.cpp:\n    {needs.command()} engine off") from None
    other_ruby(config.path("nemochonk_engine"), "nemochonk")
    return "there"


def other_ruby(folder, name):
    """Problem if this engine was built with another Ruby than the one that would run it. The name of its folder says with which."""
    built = re.search(r"-ruby([\d.]+)(/|$)", folder)
    if built:
        try:
            now = needs.Ruby(os.path.join(folder, "ruby", "ruby")).abi
        except (OSError, ValueError, subprocess.SubprocessError):
            now = "missing"
        if now != built[1]:
            raise Problem(f"it was built with Ruby {built[1]}, and that is now {now}. Build it again:\n    {needs.command()} build {name}")


def ruby():
    users = [name for name in chosen() or needs.suggested() if name != "muse"]
    if not users:
        raise Note("not needed: no engine that uses it is chosen")
    if needs.missing_ruby():
        raise Problem(f"{' and '.join(needs.missing_ruby())} is missing. {needs.names(users)} cannot use the faster engine without it:\n"
                      + "\n".join(needs.indented(needs.ruby_commands())))
    found = needs.ruby()
    if found.numbers > needs.RUBY_LEAST:
        raise Note(f"{found.version}. Models were only ever run with 3.4. If an engine fails, get that Ruby, then build the engine again:\n"
                   + "\n".join(needs.indented(needs.RUBY_BUILD)))
    return found.version


def build_tools():
    wanted = chosen() or needs.suggested()
    missing = needs.missing_tools(wanted)
    if missing:
        text = f"missing: {', '.join(missing)}.{{}} To get what is missing:\n" + "\n".join(needs.indented(needs.tool_commands()))
        raise Note(text.format(" Needed only to build an engine again.")) if chosen() else Problem(text.format(""))
    return "all there" if wanted else "not needed"


def model_updates(folder):
    try:
        return update.health(folder)
    except update.Problem as problem:
        raise Problem(str(problem)) from None


def unsloth_setting(folder):
    try:
        chosen = unsloth.llama_folder()
    except OSError as error:
        raise Problem(f"{error}. Look in Unsloth's settings: the custom llama.cpp folder should be {folder}") from None
    if not chosen or os.path.realpath(chosen) != os.path.realpath(folder):
        raise Problem(f"{NAME} is off. In Unsloth's settings, choose this as the custom llama.cpp folder, then restart Unsloth:\n    {folder}")
    return f"{NAME} is on"


def memory():
    free = citron.available()
    text = f"{free / 2**30:.1f} GiB free"
    wanted = [name for name in chosen() if needs.fits(name)]
    room = ROOM + memory_modes.mode().qwen4
    if wanted and free < room:
        raise Problem(f"{text}. {needs.names(wanted)} needs more, about {memory_modes.amount(room)} or above. Unload the model that is running, or close other apps. This shows the largest:\n"
                      "    ps -eo rss,comm --sort=-rss | head")
    return text


def engines_used():
    """[(model, what really runs it now)]"""
    if core.problem():
        return [("Every model", "nothing: Unsloth's llama.cpp is missing")]
    plain, free = "Unsloth's llama.cpp", citron.available()
    limit = f"the graphics memory limit is only {gpu.limit() / needs.GIB:.1f} GiB"

    def qwen4():
        citron.program()
        citron.check_gpu()
        other_ruby(config.path("citron"), "qwen4")
        if needs.low(["qwen4"]):
            return f"{citron.NAME} is tried, but may fail: {limit}. Then {plain}, SLOWER"
        return citron.NAME if free >= ROOM + memory_modes.mode().qwen4 else f"{plain}, SLOWER, unless you free some memory first"

    def nemo():
        if not chosen().count("nemochonk"):
            return f"{plain}, SLOWER, with a part of it on the processor"
        nemochonk.engine()
        citron.check_gpu()
        other_ruby(config.path("nemochonk_engine"), "nemochonk")
        if gpu.limit() < needs.LIMIT["nemochonk"] * needs.GIB:
            return f"it does NOT START: {limit}, and it needs {needs.LIMIT['nemochonk']}"
        least = needs.NEMOCHONK * needs.GIB - memory_modes.SAFE.start + memory_modes.mode().start
        return f"the {nemochonk.ENGINE}" if free >= least else f"it does NOT START now: it needs {least / needs.GIB:.1f} GiB of free memory"

    def answer(ask, otherwise):
        try:
            return ask()
        except (citron.No, nemochonk.No, Problem, OSError, ValueError) as error:
            return otherwise + f": {str(error).partition(chr(10))[0]}"

    folder, why = core.patched()
    others = "the patched llama.cpp" if folder else f"{plain}: {why}"
    return [(needs.MODELS["qwen4"], answer(qwen4, f"{plain}, SLOWER")), (needs.MODELS["nemochonk"], answer(nemo, "it does NOT START")),
            (f"{needs.MODELS['muse']} and models like it", others), ("Everything else", plain)]


def main(folder):
    """Prints one line per check. Returns 1 if there is a problem."""
    checks = ((f"{NAME} settings", settings), ("Graphics chip", graphics_card), ("Graphics memory", graphics_memory), ("Free memory", memory),
              ("Unsloth's llama.cpp", unsloths_build), ("Patched llama.cpp", patched_build), ("Citron", citron_engine), ("NemoChonk engine", nemochonk_engine),
              ("Ruby", ruby), ("Build tools", build_tools), ("Model updates", lambda: model_updates(os.path.dirname(folder))), ("Unsloth's setting", lambda: unsloth_setting(folder)))
    failed, off = 0, False
    for name, check in checks:
        try:
            result = "ok       " + check()
        except Note as note:
            result = f"note     {note}"
        except (Problem, OSError, ValueError) as problem:
            failed += 1
            off = name == "Unsloth's setting"  # the last check
            result = f"PROBLEM  {problem}"
        print(f"{name + ':':<21}{result.replace(chr(10), chr(10) + ' ' * 30)}")
    print("\nWhat really runs your models" + (f", once {NAME} is on:" if off else ":"))
    try:
        for model, engine in engines_used():
            print(f"  {model:<30}{engine}")
    except (OSError, ValueError):
        print("  unknown until the settings can be read")
    print("\nEverything is fine." if not failed else f"\n{failed} problem(s) found. The commands above fix them. {NAME} never runs them itself.")
    return 1 if failed else 0
