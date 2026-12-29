"""Which model runs now. The router notes it when it starts one, since only the router knows why it picked an engine."""
import os

from . import child, citron, notify


def started(pid):
    """When this process started, so that a later process with the same number is not taken for it. None if it is gone."""
    try:
        with open(f"/proc/{pid}/stat", encoding="utf-8", errors="replace") as file:
            fields = file.read().rpartition(")")[2].split()
    except OSError:
        return None
    return None if fields[0] == "Z" else int(fields[19])


def note(**what):
    notify.remember("running", {"pid": os.getpid(), "started": started(os.getpid()), **what})


def main():
    now = notify.remembered("running")
    if now and now.get("started") == started(now.get("pid")):
        ready = isinstance(now.get("port"), int) and child.healthy(now["port"])
        context = f"{now['context']:,} tokens" if now.get("context") else "chosen by llama.cpp"
        print(f"Model:        {now['model']} ({'ready' if ready else 'loading, or busy'})\nEngine:       {now['engine']}\n"
              f"Context:      {context}\nDetails:      {now['reason']}")
    else:
        print("Model:        none is loaded")
    print(f"Free memory:  {citron.available() / 2**30:.1f} GiB")
    return 0
