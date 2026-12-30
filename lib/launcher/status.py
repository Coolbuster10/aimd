"""Which model runs now. The router notes it when it starts one, since only the router knows why it picked an engine."""
import os

from . import child, citron, gpu, memory, notify
from .name import COMMAND


def started(pid):
    """When this process started, so that a later process with the same number is not taken for it. None if it is gone."""
    try:
        with open(f"/proc/{pid}/stat", encoding="utf-8", errors="replace") as file:
            fields = file.read().rpartition(")")[2].split()
    except OSError:
        return None
    return None if fields[0] == "Z" else int(fields[19])


@notify.optional
def note(**what):
    notify.remember("running", {"pid": os.getpid(), "started": started(os.getpid()), **what})


def largest(fit, loaded):
    """(the largest context that would fit now, what to tell if the graphics memory limit is in the way). loaded: the context that is in use, or 0"""
    spare = memory.mode().qwen4 if fit["kind"] == "qwen4" else memory.mode().start
    free, graphics = citron.available() - spare, gpu.limit() - gpu.used() - gpu.MARGIN
    if loaded:  # the model has its memory already, only the kept chats of Qwen4 may still grow
        free, graphics = (room + loaded * fit["per_token"] for room in (free - (fit["besides"] if fit["kind"] == "qwen4" else 0), graphics))
    else:
        free, graphics = free - fit["gpu"] - fit["besides"], graphics - fit["gpu"]
    most = max(memory.mode().auto[fit["kind"]] or fit["most"], loaded)
    return min(most, memory.whole(min(free, graphics) // fit["per_token"])), memory.limited(most, fit["per_token"], free, graphics, gpu.limit())


def main():
    now = notify.remembered("running")
    loaded = bool(now) and now.get("started") == started(now.get("pid"))
    if loaded:
        ready = isinstance(now.get("port"), int) and child.healthy(now["port"])
        context = f"{now['context']:,} tokens" if now.get("context") else "chosen by llama.cpp"
        print(f"Model:        {now['model']} ({'ready' if ready else 'loading, or busy'})\nEngine:       {now['engine']}\n"
              f"Context:      {context}\nDetails:      {now['reason']}")
    else:
        print("Model:        none is loaded")
    if now.get("fit"):
        size, limit = largest(now["fit"], now["context"] if loaded else 0)
        print(f"Fits now:     {f'a context of up to {size:,} tokens' if size else 'no context'}" + ("" if loaded else f", for {now['model']}"))
        if limit:
            print(f"Limit:        {limit}")
    else:
        print(f"Fits now:     not known. For a file: {COMMAND} explain FILE")
    print(f"Memory mode:  {memory.mode().name}")
    print(f"Free memory:  {citron.available() / 2**30:.1f} GiB")
    return 0
