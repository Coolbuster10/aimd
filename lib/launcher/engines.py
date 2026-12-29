"""Downloads and builds the faster engines, each at one fixed public commit, and writes them into the settings.

Everything stays in the engines folder next to bin: sources, Ruby gems and results. No sudo, nothing in the system changes.
"""
import hashlib
import os
import shutil
import subprocess

from . import config, core
from .name import COMMAND

HERE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.realpath(__file__))))
FOLDER = os.path.join(HERE, "engines")
DONE = "built"  # an empty file, written last. A folder without it is an attempt that was interrupted.
GITHUB = "https://github.com/Coolbuster10/"
SETTINGS = {"qwen4": "citron", "nemochonk": "nemochonk_engine", "muse": "core"}

# (folder, repository, commit), then the Ruby gems. Change a commit only together with a test of that engine.
CITRON = [("", GITHUB + "citron", "33114a9545462635b693c246c87e8715936fb424")]
CITRON_GEMS = ["rake:13.4.2", "webrick:1.9.2"]
NEMOCHONK = [("engine", GITHUB + "citri-museglimmer15-rx7900xtx", "25655700ae0201dacc6b9a20b2b0ba3e9bb1554b"),
             ("core", GITHUB + "citri", "bb90285a8510e63be6792b101642b0b815fe0080")]
NEMOCHONK_GEMS = ["rake:13.4.2", "base64:0.3.0", "nio4r:2.8.1", "puma:8.2.1", "rack:3.2.9"]
LLAMA = "deps/llama.cpp"  # the submodule that both need. The other one is for an option that is not used here.

TOOLS = {"qwen4": ("git", "cmake", "make", "cc", "c++", "glslc", "ruby", "gem"), "muse": ("git", "cmake", "ninja", "c++", "glslc")}
TOOLS["nemochonk"] = TOOLS["qwen4"]


class Failed(ValueError):
    """What went wrong, and what to do."""


def run(*command, folder=None, gems=None):
    # LD_LIBRARY_PATH and Ruby's own variables may belong to the program that started this one.
    env = {k: v for k, v in os.environ.items() if k not in ("LD_LIBRARY_PATH", "RUBYOPT", "RUBYLIB", "GEM_HOME", "GEM_PATH")}
    if gems:
        env.update(GEM_PATH=gems, GEM_HOME=gems)
    try:
        subprocess.run(["nice", *command], cwd=folder, env=env, check=True)
    except (OSError, subprocess.CalledProcessError):
        raise Failed(f"this step failed: {' '.join(command)}\nIts message is above. The models run as before. To try again: {COMMAND} build") from None


def answer(*command):
    return subprocess.run(command, capture_output=True, text=True, check=True).stdout.strip()


def check_tools(name):
    missing = [tool for tool in TOOLS[name] if not shutil.which(tool)]
    if "ruby" in TOOLS[name] and "ruby" not in missing:
        major, minor = map(int, answer("ruby", "-e", "print RUBY_VERSION[/\\d+\\.\\d+/]").split("."))
        if (major, minor) < (3, 4):
            missing.append("Ruby 3.4 or later")
        if not os.path.isfile(answer("ruby", "-e", "print File.join(RbConfig::CONFIG['rubyhdrdir'], 'ruby.h')")):
            missing.append("Ruby's development headers")
    if not any(os.path.isfile(f"{root}/include/vulkan/vulkan.h") for root in ("/usr", "/usr/local")):
        missing.append("the Vulkan headers")
    if missing:
        raise Failed(f"missing: {', '.join(missing)}. Install this with your package manager, then run: {COMMAND} build {name}")


def fetch(folder, address, commit):
    """One commit without its history."""
    os.makedirs(folder, exist_ok=True)
    run("git", "init", "-q", folder)
    run("git", "-C", folder, "fetch", "-q", "--depth", "1", address, commit)
    run("git", "-C", folder, "-c", "advice.detachedHead=false", "checkout", "-q", commit)


def ruby_engine(target, sources, wanted):
    gems = os.path.join(target, "gems")
    for name, address, commit in sources:
        fetch(os.path.join(target, name), address, commit)
    run("gem", "install", "--no-document", "--install-dir", gems, *wanted, gems=gems)
    main = os.path.join(target, sources[0][0])
    run("git", "submodule", "update", "--init", "--depth", "1", LLAMA, folder=main)
    run("ruby", os.path.join(gems, "bin", "rake"), "compile", folder=main, gems=gems)
    return main


def ruby():
    """Compiled Ruby extensions only fit the version they were built for."""
    return answer("ruby", "-e", "print RbConfig::CONFIG['ruby_version']")


def place(name):
    """The folder of this version of an engine."""
    if name == "muse":
        digest = hashlib.sha256()
        patches = os.path.join(HERE, "patches")
        for file in sorted(os.listdir(patches)):
            with open(os.path.join(patches, file), "rb") as patch:
                digest.update(patch.read())
        return os.path.join(FOLDER, f"llama-{digest.hexdigest()[:8]}")
    commits = "-".join(commit[:7] for _, _, commit in (CITRON if name == "qwen4" else NEMOCHONK))
    return os.path.join(FOLDER, f"{name}-{commits}-ruby{ruby()}")


def build(name):
    check_tools(name)
    target = place(name)
    main = os.path.join(target, "engine") if name == "nemochonk" else target
    if os.path.exists(os.path.join(target, DONE)):
        print(f"{name}: this version is already built.")
    else:
        if os.path.isdir(target):
            shutil.rmtree(target)
        print(f"{name}: downloading and building. This takes some minutes.", flush=True)
        os.makedirs(FOLDER, exist_ok=True)
        if name == "muse":
            run(os.path.join(HERE, "build-llama"), target)
        elif name == "qwen4":
            ruby_engine(target, CITRON, CITRON_GEMS)
        else:
            ruby_engine(target, NEMOCHONK, NEMOCHONK_GEMS)
        with open(os.path.join(target, DONE), "w", encoding="utf-8"):
            pass
    changes = {SETTINGS[name]: main}
    if name == "muse":
        before = config.path("core") or core.OFF
        if before != main:
            changes["core_before"] = before
    config.write(**changes)
    print(f"{name}: ready. Restart Unsloth, then load the model.", flush=True)


def remove(folder):
    """At uninstall: everything that was built in here, and the settings that name it."""
    built = os.path.join(folder, "engines")
    if not os.path.isdir(built):
        return
    inside = [name for name in (*SETTINGS.values(), "core_before") if (config.path(name) or "").startswith(built + os.sep)]
    if inside:
        config.write(**dict.fromkeys(inside))
    shutil.rmtree(built)
