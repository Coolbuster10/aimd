"""Runs a special engine under the router, which steps in if the engine fails before it is ready."""
import ctypes
import http.client
import signal
import subprocess
import sys
import threading
import time

from . import citron, gpu, memory, notify, turn
from .name import COMMAND

STOP = (signal.SIGTERM, signal.SIGINT, signal.SIGHUP)
FREE_WITHIN = 10  # seconds
RELIEF = 4  # seconds more while `relieve` is at work
RELIEVE_AGAIN = 15  # seconds between two tries
AGAIN = 1 << 29  # this much above the limit, a warning may come again
MARGIN = 256 << 20  # other programs' windows come and go
PR_SET_PDEATHSIG = 1
NO_MEMORY = "not enough memory"

on_ready = []  # what else to do when an engine is ready


def die_with_the_router():
    """Unsloth kills a server that does not stop in time. The engine must not outlive the router then."""
    ctypes.CDLL(None).prctl(PR_SET_PDEATHSIG, signal.SIGKILL)


def healthy(port, timeout=1):
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    try:
        connection.request("GET", "/health")
        return connection.getresponse().status == 200
    except (OSError, http.client.HTTPException):
        return False
    finally:
        connection.close()


def run(command, port, env, when_ready, least=0, alongside=None, warn=0, relieve=None, model="The model", every=memory.SAFE.every, patience=memory.SAFE.patience):
    """Ends this process along with the engine. Returns only if the engine failed before it was ready, with the reason,
    once it has exited and its GPU memory is free. Stops the engine if less than `least` bytes of memory are available,
    and writes to the log, or tells an owner who wants to see everything, when less than `warn` are.
    `alongside` runs in the background from the start and is given the engine's process number.
    `relieve` is tried before that, again and again while memory is low: open apps take back what they need. `model` is its name in notifications.
    `every`: seconds between two looks at the memory. `patience`: seconds that it may be below `least`."""
    before = gpu.used()
    engine = None
    stopping = low = warned = False
    short_since = None
    relieving, relieved = threading.Lock(), 0

    def stop(*_):
        nonlocal stopping
        stopping = True
        if engine:
            engine.terminate()

    def make_room():
        nonlocal relieved
        with relieving:
            relieve()
            relieved = time.monotonic()

    def tell(text):
        if relieve:
            make_room()
            if low or citron.available() >= warn:
                return
        notify.news(text)

    def short_of_memory():
        nonlocal low, warned, short_since
        available = citron.available()
        if available >= warn + AGAIN:
            warned = False
        elif available < warn and not warned and not low:
            warned = True
            text = (f"Only {memory.amount(available)} is available. Close some apps or browser tabs. "
                    f"Below {memory.amount(least)} the model is stopped, so that the laptop does not freeze.")
            print(f"{COMMAND}: memory is getting low. {text}", file=sys.stderr, flush=True)
            # In the background: showing it can take 2 seconds, and the memory must be watched meanwhile.
            threading.Thread(target=tell, args=(f"Memory is low, {memory.amount(available)} is left. Close some apps",), daemon=True).start()
        elif relieve and available < warn and not low and not relieving.locked() and time.monotonic() - relieved > RELIEVE_AGAIN:
            threading.Thread(target=make_room, args=(), daemon=True).start()
        if available >= least:
            short_since = None
        elif short_since is None:
            short_since = time.monotonic()
        if short_since is None:
            return
        waited = time.monotonic() - short_since
        if relieving.locked():
            waited = max(0, waited - RELIEF)
        if available < least * 0.75 or waited >= 2 * patience:
            engine.kill()  # there is no time to ask, or it was asked and is still there
        elif waited >= patience and not low:
            engine.terminate()
        else:
            return
        if not low:
            low = True
            text = f"Less than {memory.amount(least)} of memory was available. Close other apps, then load the model again."
            print(f"{COMMAND}: the model was stopped. {text}", file=sys.stderr, flush=True)
            if ready:  # else the caller says what happens next
                notify.problem("memory", model, f"{model} was unloaded: memory ran out")

    old = {number: signal.signal(number, stop) for number in STOP}
    try:
        engine = subprocess.Popen(command, env=env, preexec_fn=die_with_the_router, pass_fds=turn.held)
    except OSError as error:
        restore(old)
        return str(error)
    if stopping:
        engine.terminate()
    if alongside:
        threading.Thread(target=alongside, args=(engine.pid,), daemon=True).start()
    ready = False
    while engine.poll() is None and not ready:
        ready = healthy(port, 10 * every)  # an engine that does not answer must not hold up the look at the memory
        short_of_memory()
        time.sleep(0 if ready else every)
    if ready:
        for do in (when_ready, *on_ready):
            notify.optional(do)()
    while least and engine.poll() is None:
        short_of_memory()
        time.sleep(every)
    status = engine.wait()
    if stopping:
        if ready and not low:
            notify.fixed(model, "memory", "stopped")
            notify.news(f"{model} was unloaded")
        sys.exit(0)
    how = NO_MEMORY if low else f"exit code {status}" if status >= 0 else f"stopped by {signal.Signals(-status).name}"
    if ready:
        if not low:
            notify.problem("stopped", model, f"{model} stopped unexpectedly: {how}")
        print(f"{COMMAND}: the engine ended while it was serving, {how}", file=sys.stderr, flush=True)
        sys.exit(status if status > 0 else 1)
    wait_until_free(before, how)
    if stopping:
        sys.exit(0)
    restore(old)
    return how


def restore(handlers):
    for number, handler in handlers.items():
        signal.signal(number, handler)


def wait_until_free(before, how):
    """Two models never fit, so the next engine must not start on top of what is left of this one."""
    end = time.monotonic() + FREE_WITHIN
    while (left := gpu.used() - before) > MARGIN:
        if time.monotonic() > end:
            sys.exit(f"{COMMAND}: the engine failed ({how}) and {left / 2**30:.1f} GiB of GPU memory is still in use, "
                     "so no other engine was started. Try again in a moment.")
        time.sleep(0.1)
