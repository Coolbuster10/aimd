"""Moves the memory that open apps are not using into swap, before a model that needs nearly everything is loaded.

It writes only to the control groups of the user's own apps, which needs no special rights. Terminals and the desktop are
not among them, and an app that already runs a model is left alone.
"""
import glob
import os

APPS = "/sys/fs/cgroup/user.slice/user-{0}.slice/user@{0}.service/app.slice"
SHARE = 0.9  # of what an app keeps in memory, least recently used first
KEEP_OUT = {"llama-server", "citron", "gnome-shell"}
WORTH_IT = 16 << 20


def read(path):
    with open(path, encoding="utf-8") as file:
        return file.read()


def names(group):
    """The programs in this group, without this one."""
    pids = [pid for pid in read(f"{group}/cgroup.procs").split() if int(pid) != os.getpid()]
    return {read(f"/proc/{pid}/comm").strip() for pid in pids if os.path.exists(f"/proc/{pid}/comm")}


def idle_apps():
    """Returns how many bytes went to swap. Never stops a model from loading."""
    moved = 0
    for group in glob.glob(f"{APPS.format(os.getuid())}/**/app-*.scope", recursive=True):
        try:
            if names(group) & KEEP_OUT:
                continue
            used = next(int(line.split()[1]) for line in read(f"{group}/memory.stat").splitlines() if line.startswith("anon "))
            if used < WORTH_IT:
                continue
            before = int(read(f"{group}/memory.swap.current"))
            try:
                with open(f"{group}/memory.reclaim", "w", encoding="ascii") as file:
                    file.write(f"{int(used * SHARE)} swappiness=max")
            except OSError:
                pass  # it moved less than asked for, or this kernel cannot do it
            moved += max(0, int(read(f"{group}/memory.swap.current")) - before)
        except (OSError, StopIteration, ValueError):
            continue  # the app has just been closed
    return moved
