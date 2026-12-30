"""The llama.cpp that runs every model. The patched build if the settings name one, else the one Unsloth installed."""
import os
import subprocess
import sys

from . import config, gguf
from .name import COMMAND, NAME

FOLDER = "~/.unsloth/llama.cpp/build/bin"  # Unsloth's own, always the fallback
OFF = "unsloth"  # the value of the "core" setting that switches the patched build off


def folder():
    return os.path.expanduser(FOLDER)


def server(where=None):
    return os.path.join(where or folder(), "llama-server")


def patched():
    """(folder of the patched build, None), or (None, why it is not used)."""
    try:
        where = config.path("core")
    except (OSError, ValueError) as error:
        return None, str(error)
    if not where or where == OFF:
        return None, "the patched build is switched off"
    if not os.access(server(where), os.X_OK):
        return None, f"the patched build {server(where)} is missing or cannot be run"
    return where, None


def answered(where, args):
    """Let the patched build answer one of Unsloth's questions. False if it cannot even start."""
    try:
        return subprocess.run([server(where), *args], env=environment(os.environ, where)).returncode == 0
    except OSError:
        return False


def problem():
    """Why Core cannot start, or None."""
    path = server()
    if not os.path.isfile(path):
        what = "is missing"
    elif not os.access(path, os.X_OK):
        what = "cannot be run"
    else:
        return None
    return (
        f"Unsloth's llama.cpp {what}: {path}. In Unsloth, clear the custom llama.cpp folder, "
        f"let Unsloth repair or update llama.cpp, then select the {NAME} folder again."
    )


def environment(env, where=None):
    """Each build must load its own libraries, whatever folder the caller put first."""
    return {**env, "LD_LIBRARY_PATH": where or folder()}


def experts(files):
    """True for a mixture-of-experts model. Unsloth's build reads and writes with those up to 4% faster than the patched one."""
    try:
        meta = gguf.Header(files[0], tensors=False).metadata
    except (OSError, gguf.BadModel):
        return False  # llama.cpp gives the better error message
    return bool(meta.get(f"{meta.get('general.architecture')}.expert_count"))


def build_for(files):
    """(folder of the patched build, None) if it should run this model, or (None, why not)."""
    where, why = patched()
    if where and experts(files):
        return None, "Unsloth's own build is faster for mixture-of-experts models"
    return where, why


def link(target, where):
    """Point target/core at the folder of the build in use.

    Unsloth follows the marked line at the top of bin/llama-server through this link to the real
    server and its libraries, to see which options it can send. It names a folder, so it stays right
    when Unsloth updates llama.cpp.
    """
    path = os.path.join(target, "core")
    try:
        if os.path.islink(path) and os.readlink(path) == where:
            return
        # Unsloth can start several probes at once: build aside, then swap in.
        aside = f"{path}.{os.getpid()}"
        os.symlink(where, aside)
        os.replace(aside, path)
    except OSError as error:
        print(f"{COMMAND}: cannot link {path}: {error}", file=sys.stderr)
