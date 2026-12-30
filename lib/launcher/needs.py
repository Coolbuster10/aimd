"""What this computer needs for the faster engines, and the commands that put it right. They are only shown, never run."""
import glob
import os
import re
import shlex
import shutil
import subprocess

from . import gpu
from .name import COMMAND

MODELS = {"qwen4": "Qwen4-35B", "muse": "Muse 30B", "nemochonk": "NemoChonk 95B"}
GIB = 1 << 30
# GiB that the graphics chip must be allowed to use, with room for the desktop. Measured on the 880M: Qwen4 used up to 16.9, and
# NemoChonk's engine needs 25 for itself. Muse is an estimate from the size of its files.
LIMIT = {"qwen4": 20, "muse": 20, "nemochonk": 26}
# GiB that stay for everything else. NemoChonk was tested with 4.5, and needs the other apps closed.
LEAVE = {"qwen4": 8, "muse": 8, "nemochonk": 4}
NEMOCHONK = 26.4  # GiB of free memory for its smallest version, IQ2_XXS, with the shortest context. A launch calculates it exactly

MODPROBE = "/etc/modprobe.d"
OUR_FILE = f"{MODPROBE}/{COMMAND}-gpu-memory.conf"
OS_RELEASE = "/etc/os-release"
INCLUDE = ("/usr/include", "/usr/local/include")

RUBY = "3.4.13"
RUBY_FOLDER = "~/.local/ruby-3.4"  # where the commands below put it, and the first place to look
RUBY_LEAST = (3, 4)
RUBY_BUILD = ("git clone https://github.com/rbenv/ruby-build ~/.cache/ruby-build", f"~/.cache/ruby-build/bin/ruby-build {RUBY} {RUBY_FOLDER}")
TOOLS = {"qwen4": ("git", "cmake", "make", "cc", "c++", "glslc"), "muse": ("git", "cmake", "ninja", "c++", "glslc")}
TOOLS["nemochonk"] = TOOLS["qwen4"]
HEADERS = {"the Vulkan headers": "vulkan/vulkan.h", "the SPIR-V headers": "spirv/unified1/spirv.hpp"}
# Only the Arch line was tested.
PACKAGES = {
    "arch": "sudo pacman -S --needed git cmake ninja base-devel shaderc vulkan-headers spirv-headers vulkan-radeon",
    "debian": "sudo apt install git cmake ninja-build build-essential glslc libvulkan-dev spirv-headers mesa-vulkan-drivers",
    "fedora": "sudo dnf install git cmake ninja-build gcc gcc-c++ make glslc vulkan-headers vulkan-loader-devel spirv-headers-devel mesa-vulkan-drivers",
}
# What Ruby itself needs to be built.
RUBY_PACKAGES = {
    "debian": "sudo apt install git build-essential autoconf patch rustc libssl-dev libyaml-dev zlib1g-dev libffi-dev libgmp-dev libreadline-dev",
    "fedora": "sudo dnf install git autoconf gcc rust patch make bzip2 openssl-devel libyaml-devel libffi-devel readline-devel zlib-devel perl-FindBin",
}
# The first one that is there rebuilds the files that Linux starts from.
STARTUP = (("limine-mkinitcpio", "sudo limine-mkinitcpio"), ("mkinitcpio", "sudo mkinitcpio -P"),
           ("update-initramfs", "sudo update-initramfs -u -k all"), ("dracut", "sudo dracut --force --regenerate-all"))


def command():
    """How to type this project's command: with its folder, unless the shell finds it without."""
    if shutil.which(COMMAND):
        return COMMAND
    path = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.realpath(__file__)))), "bin", COMMAND)
    home = os.path.expanduser("~")
    return path.replace(home, "~", 1) if path.startswith(home + os.sep) and " " not in path else shlex.quote(path)


def read(path):
    try:
        with open(path, encoding="utf-8", errors="replace") as file:
            return file.read()
    except OSError:
        return ""


def which(tool):
    return shutil.which(tool, path=f"{os.environ.get('PATH', '')}:/usr/sbin:/sbin")


def ram():
    """Bytes of RAM that Linux has. The part that the firmware gives to the graphics chip is not in it."""
    return int(re.search(r"MemTotal:\s+(\d+)", read("/proc/meminfo"))[1]) << 10


def names(engines):
    found = [MODELS[name] for name in engines]
    return " and ".join([", ".join(found[:-1]), found[-1]] if len(found) > 1 else found)


# Graphics memory

def fits(engine):
    """Whether this computer has enough memory for the engine's model at all."""
    return ram() + gpu.own() >= (LIMIT[engine] + LEAVE[engine]) * GIB


def low(engines):
    """Those that would fit, but not with today's limit. None if the driver does not say it."""
    return [name for name in engines if fits(name) and 0 < gpu.limit() < LIMIT[name] * GIB]


def right_limit(engines):
    """GiB of RAM that the graphics chip should be allowed to use."""
    return max(ram() // GIB - LEAVE["qwen4"], *(LIMIT[name] - gpu.own() // GIB for name in engines))


def limit_commands(gib):
    """The commands that set the limit."""
    pages = gib * GIB // 4096
    line = f"options ttm pages_limit={pages}"
    now = {path: re.search(r"^\s*options\s+ttm\b.*\bpages_limit=(\d+)", read(path), re.M) for path in sorted(glob.glob(f"{MODPROBE}/*.conf"))}
    now = [(path, int(found[1])) for path, found in now.items() if found]
    if not now:
        change = [f'echo "{line}" | sudo tee {OUR_FILE}']
    else:
        change = [f"sudo sed -i 's/pages_limit=[0-9]*/pages_limit={pages}/' {path}" for path, value in now if value != pages]
    rebuild = next((command for tool, command in STARTUP if which(tool)), "# rebuild your initramfs, as your distribution describes it")
    return [*change, rebuild, "systemctl reboot"]


def limit_help(engines):
    """What to say when the limit is too low for these engines."""
    gib = right_limit(engines)
    lines = [f"Linux lets the graphics chip use {gpu.limit() / GIB:.1f} GiB. {names(engines)} may need {max(LIMIT[n] for n in engines)}.",
             f"You have {ram() / GIB:.0f} GiB of RAM, so allow {gib}. That is only a limit: it takes nothing until a model needs it.",
             "These commands do it. They need your password and end with a RESTART, so save your work first:", *indented(limit_commands(gib))]
    if re.search(r"ttm\.pages_limit|amdgpu\.gttsize", read("/proc/cmdline")):
        lines.append("A limit is also set in your kernel's command line (ttm.pages_limit or amdgpu.gttsize). Change or remove that one too.")
    return "\n".join(lines)


def indented(commands):
    return [f"    {command}" for command in commands]


# Programs

def family():
    """arch, debian, fedora or None."""
    found = dict(re.findall(r'^(ID|ID_LIKE)="?([^"\n]*)', read(OS_RELEASE), re.M))
    words = f"{found.get('ID', '')} {found.get('ID_LIKE', '')}".split()
    return next((name for name in ("arch", "debian", "fedora") if name in words), None)


class Ruby:
    def __init__(self, program):
        """OSError or ValueError if it does not answer."""
        done = subprocess.run([program, "-e", "puts RbConfig.ruby, RUBY_VERSION, RbConfig::CONFIG['ruby_version'], RbConfig::CONFIG['rubyhdrdir']"],
                              capture_output=True, text=True, timeout=20, env={k: v for k, v in os.environ.items() if k not in ("RUBYOPT", "RUBYLIB")})
        self.program, self.version, self.abi, headers = done.stdout.split("\n")[:4]
        self.folder = os.path.dirname(self.program)
        self.numbers = tuple(map(int, self.version.split(".")[:2]))
        self.missing = [what for what, there in (("Ruby's development headers", os.path.isfile(os.path.join(headers, "ruby.h"))),
                                                 ("the gem command", os.path.isfile(os.path.join(self.folder, "gem")))) if not there]


def rubies():
    """Every Ruby to consider, the best place first."""
    for program in (os.path.expanduser(f"{RUBY_FOLDER}/bin/ruby"), shutil.which("ruby")):
        if program and os.path.isfile(program):
            try:
                yield Ruby(program)
            except (OSError, ValueError, subprocess.SubprocessError):
                pass


def ruby():
    """The Ruby to build and run the engines with, or None."""
    return next((found for found in rubies() if found.numbers >= RUBY_LEAST and not found.missing), None)


def missing_ruby():
    if ruby():
        return []
    found = next(rubies(), None)
    if found and found.numbers >= RUBY_LEAST:
        return found.missing
    return ["Ruby 3.4" + (f" (yours is {found.version})" if found else "")]


def missing_tools(engines):
    tools = [tool for tool in dict.fromkeys(tool for name in engines for tool in TOOLS[name]) if not shutil.which(tool)]
    return tools + ([what for what, file in HEADERS.items() if not any(os.path.isfile(f"{root}/{file}") for root in INCLUDE)] if engines else [])


def uses_ruby(engines):
    return any(name != "muse" for name in engines)


def missing(engines):
    return missing_tools(engines) + (missing_ruby() if uses_ruby(engines) else [])


def ruby_commands():
    if family() == "arch":
        return ["sudo pacman -S --needed ruby rubygems"]
    first = RUBY_PACKAGES.get(family(), "# first install git, a C compiler, make, autoconf, patch, and the development packages of openssl, libyaml, zlib and libffi")
    return [first, *RUBY_BUILD]


def tool_commands():
    return [PACKAGES.get(family(), "# install with your package manager: git cmake ninja make, a C and C++ compiler, glslc, and the Vulkan and SPIR-V headers")]


def missing_help(engines):
    """What is missing to build these engines and how to get it, or None."""
    tools, no_ruby = missing_tools(engines), missing_ruby() if uses_ruby(engines) else []
    if not tools and not no_ruby:
        return None
    note = "" if family() == "arch" else f"\n(These commands are untested: {'this distribution is unknown here' if not family() else 'only Arch was tested'}.)"
    return "\n".join([f"Missing: {', '.join(tools + no_ruby)}. To get {'it' if len(tools + no_ruby) == 1 else 'them'}:",
                      *indented((tool_commands() if tools else []) + (ruby_commands() if no_ruby else []))]) + note


# What to build

def suggested():
    """The engines that make sense here, for an answer that is only Enter."""
    if not gpu.tested():
        return []
    return [name for name in ("qwen4", "muse") if fits(name)] + (["nemochonk"] if fits("nemochonk") and not low(["nemochonk"]) else [])


def about():
    """This computer in a few words, before that question."""
    lines = [f"Graphics chip: {gpu.name()}. Memory: {(ram() + gpu.own()) / GIB:.0f} GiB."]
    if not gpu.tested():
        lines.append("UNTESTED: this project was only ever tested on a Radeon 880M.")
        lines.append("The engines may fail, be slower or write wrong text here. You can still try them: type their names." if gpu.amd() else
                     "The engines for Qwen4 and NemoChonk need an AMD chip. You can still try muse.")
    small = [name for name in MODELS if not fits(name)]
    if small:
        lines.append(f"Probably too little memory for {names(small)} (an estimate).")
    if gpu.tested() and fits("nemochonk") and low(["nemochonk"]):
        lines.append(f"Add nemochonk only if you want that model: it needs a graphics memory limit of {LIMIT['nemochonk']} GiB and all other apps closed.")
    return "\n".join(lines)
