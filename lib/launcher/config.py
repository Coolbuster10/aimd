"""The owner's settings, in ~/.config/<command>/config.json. Nothing in it is ever committed."""
import json
import os

from .name import COMMAND

PATH = f"~/.config/{COMMAND}/config.json"
HUB = "~/.cache/huggingface/hub"
SETTINGS = {"model_folders": list, "citron": str, "drafter": str, "core": str, "core_before": str, "load_without_mmap": bool,
            "nemochonk_photos": bool, "nemochonk_drafter": bool, "nemochonk_ngram": bool,
            "nemochonk_engine": str, "nemochonk_engine_on": bool, "notify": str, "memory": str, "untested_gpu": bool}
WANTED = {list: "a list of folders", str: "a text", bool: "true or false"}


def read():
    """The settings that are there. ValueError if the file makes no sense."""
    path = os.path.expanduser(PATH)
    try:
        with open(path, encoding="utf-8") as file:
            config = json.load(file)
    except FileNotFoundError:
        return {}
    except ValueError as error:
        raise ValueError(f"{path}: {error}") from None
    if not isinstance(config, dict):
        raise ValueError(f"{path}: expected an object")
    for name, value in config.items():
        if name not in SETTINGS:
            raise ValueError(f"{path}: unknown setting {name!r}, expected {', '.join(SETTINGS)}")
        if not isinstance(value, SETTINGS[name]) or (name == "model_folders" and not all(isinstance(f, str) for f in value)):
            raise ValueError(f"{path}: {name!r} must be {WANTED[SETTINGS[name]]}")
    return config


def model_folders():
    return [os.path.expanduser(folder) for folder in [HUB, *read().get("model_folders", [])]]


def path(name):
    """A setting that holds a path, or None."""
    value = read().get(name)
    return os.path.expanduser(value) if value else None


def write(**changes):
    """Change settings and keep the rest. None removes one. The file is replaced in one step, so it is never half written."""
    path = os.path.realpath(os.path.expanduser(PATH))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    aside = f"{path}.{os.getpid()}"
    with open(aside, "w", encoding="utf-8") as file:
        json.dump({name: value for name, value in {**read(), **changes}.items() if value is not None}, file, indent=2, ensure_ascii=False)
        file.write("\n")
    os.replace(aside, path)
