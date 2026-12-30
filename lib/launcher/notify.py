"""Desktop notifications. Unsloth shows nothing an engine says about itself, so problems are shown here, and nothing else by default.

One short line, silent, which replaces the one before and does not stay in the list. A problem is shown once, until it is
fixed or the laptop restarts: what was shown is kept in the session's runtime folder, which the system empties.
"""
import functools
import json
import os
import subprocess
import sys
import textwrap

from . import config
from .name import COMMAND, NAME

LEVELS = ("off", "problems", "all")
LONGEST = 110


def optional(helper):
    """For what a model can do without: a failure is logged and never stops the model."""
    @functools.wraps(helper)
    def tried(*args, **kwargs):
        try:
            return helper(*args, **kwargs)
        except Exception as error:  # whatever it is
            print(f"{COMMAND}: {helper.__module__.rpartition('.')[2]}.{helper.__name__} failed, the model goes on without it: {error!r}", file=sys.stderr, flush=True)
            return None
    return tried


def level():
    try:
        chosen = config.read().get("notify")
    except (OSError, ValueError):
        chosen = None
    return chosen if chosen in LEVELS else "problems"


@optional
def news(text):
    """Something normal, only for an owner who asked for everything."""
    if level() == "all":
        show(text)


def told_before():
    known = remembered("shown").get("problems")
    return known if isinstance(known, list) else []


@optional
def problem(kind, model, text):
    told = told_before()
    if level() != "off" and [kind, model] not in told:
        show(text)
        remember("shown", {**remembered("shown"), "problems": [*told, [kind, model]]})


@optional
def fixed(model, *kinds):
    told = told_before()
    left = [p for p in told if p not in [[kind, model] for kind in kinds]]
    if left != told:
        remember("shown", {**remembered("shown"), "problems": left})


@optional
def show(text):
    env = {k: v for k, v in os.environ.items() if not k.startswith("LD_")}  # Unsloth's libraries are not for this program
    command = ["notify-send", "--app-name", NAME, "--transient", "--hint", "boolean:suppress-sound:true", "--print-id"]
    last = remembered("shown").get("id")
    if isinstance(last, int):
        command += ["--replace-id", str(last)]
    line = textwrap.shorten(text, LONGEST, placeholder=" ...")
    done = subprocess.run([*command, "--", line], env=env, timeout=2, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    remember("shown", {**remembered("shown"), "id": int(done.stdout)})


def place(name):
    return os.path.join(os.environ.get("XDG_RUNTIME_DIR") or f"/run/user/{os.getuid()}", COMMAND, f"{name}.json")


def remembered(name):
    """What `remember` wrote since the laptop started, or nothing."""
    try:
        with open(place(name), encoding="utf-8") as file:
            data = json.load(file)
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


@optional
def remember(name, data):
    path = place(name)
    aside = f"{path}.{os.getpid()}"
    os.makedirs(os.path.dirname(path), mode=0o700, exist_ok=True)
    with open(aside, "w", encoding="utf-8") as file:
        json.dump(data, file)
    os.replace(aside, path)
