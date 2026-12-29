"""Checks everything that is needed and says how to fix each problem. It changes nothing."""
import os
import subprocess

from . import citron, config, core, gguf, gpu, nemochonk, unsloth
from .name import COMMAND, NAME

ROOM = 20 << 30  # what the largest models here need, with 4 GiB left for the laptop


class Problem(Exception):
    """What is wrong, and how to fix it."""


def settings():
    config.read()
    for folder in config.read().get("model_folders", []):
        if not os.path.isdir(os.path.expanduser(folder)):
            raise Problem(f"the model folder {folder} is missing. Connect or mount its drive, or correct {config.PATH}")
    return "readable, and every model folder is there"


def graphics_card():
    if not any(card.kind in citron.GPUS for card in gpu.cards()):
        raise Problem(f"no Radeon 880M or 890M found. {NAME} was tested on nothing else. llama.cpp still works, Citron will not be used")
    return "Radeon 880M or 890M"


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
        raise Problem("it finds no graphics card. Check the Vulkan driver (vulkan-radeon), then restart the laptop")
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
            raise Problem(f"{problem}. Unsloth's own build runs the models meanwhile. To go back: {COMMAND} rollback") from None
    if config.path("core") in (None, core.OFF):
        return f"{why}, so Unsloth's own build runs the models"
    raise Problem(f"{why}. Unsloth's own build runs the models meanwhile. To go back: {COMMAND} rollback")


def citron_engine():
    if not config.path("citron"):
        return "not set, so Qwen4 runs on llama.cpp"
    try:
        citron.program()
    except citron.No as no:
        raise Problem(f"{no}. Build it again: {COMMAND} build qwen4. Or correct \"citron\" in {config.PATH}") from None
    drafter = config.path("drafter")
    if drafter:
        try:
            gguf.Header(drafter, tensors=False)
        except (OSError, gguf.BadModel) as error:
            raise Problem(f"the drafter cannot be read: {error}. Connect its drive, or correct \"drafter\" in {config.PATH}") from None
    return "there, " + ("with its drafter" if drafter else "no drafter set")


def nemochonk_engine():
    if not config.path("nemochonk_engine") or not config.read().get("nemochonk_engine_on", True):
        return "not in use, so NemoChonk runs on llama.cpp"
    try:
        nemochonk.engine()
    except nemochonk.No as no:
        raise Problem(f"{no}. Build it again: {COMMAND} build nemochonk. Or correct \"nemochonk_engine\" in {config.PATH}. Until then NemoChonk does not start, or use llama.cpp: {COMMAND} engine off") from None
    return "there"


def unsloth_setting(folder):
    try:
        chosen = unsloth.llama_folder()
    except OSError as error:
        raise Problem(f"{error}. Look in Unsloth's settings: the custom llama.cpp folder should be {folder}") from None
    if not chosen or os.path.realpath(chosen) != os.path.realpath(folder):
        raise Problem(f"{NAME} is off. In Unsloth's settings, choose {folder} as the custom llama.cpp folder")
    return f"{NAME} is on"


def memory():
    free = citron.available()
    text = f"{free / 2**30:.1f} GiB free"
    if free < ROOM:
        raise Problem(f"{text}. The largest models need about {ROOM >> 30}. Unload the model that is running, or close other apps")
    return text


def main(folder):
    """Prints one line per check. Returns 1 if there is a problem."""
    checks = ((f"{NAME} settings", settings), ("Graphics card", graphics_card), ("Unsloth's llama.cpp", unsloths_build),
              ("Patched llama.cpp", patched_build), ("Citron", citron_engine),
              ("NemoChonk engine", nemochonk_engine),
              ("Unsloth's setting", lambda: unsloth_setting(folder)), ("Memory", memory))
    failed = 0
    for name, check in checks:
        try:
            result = "ok       " + check()
        except (Problem, OSError, ValueError) as problem:
            failed += 1
            result = f"PROBLEM  {problem}"
        print(f"{name + ':':<21}{result}")
    print("\nEverything is fine." if not failed else f"\n{failed} problem(s) found.")
    return 1 if failed else 0
