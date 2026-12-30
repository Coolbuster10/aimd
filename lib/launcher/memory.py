"""How much memory stays free: `safe`, or `full` for an owner who wants the largest chats and closes other apps.

Graphics memory cannot be moved to swap, so without a stop in time the whole laptop can freeze. Both modes have one. The smaller
margin of `full` is checked more often.
"""
import typing

from . import config

MIB = 1 << 20


class Mode(typing.NamedTuple):
    name: str
    least: int  # with less available than this, the model is stopped
    start: int  # NemoChonk's engine starts if this much stays available. Its memory does not grow
    warn: int  # below this, idle apps are moved to swap and the owner is told
    core_warn: int  # the same for NemoChonk on llama.cpp, whose memory does grow
    qwen4: int  # must stay free besides Qwen4
    watch_qwen4: bool
    every: float  # seconds between two checks
    patience: float  # seconds below the limit before the model is stopped. Below three quarters of the limit it stops at once
    auto: dict  # the largest context that Unsloth's Auto gets, None: what Unsloth asks for


SAFE = Mode("safe", 1024 * MIB, 1152 * MIB, 1088 * MIB, 1536 * MIB, 4096 * MIB, False, 0.1, 1, {"nemochonk": 65536, "qwen4": None})
FULL = Mode("full", 384 * MIB, 512 * MIB, 448 * MIB, 576 * MIB, 1536 * MIB, True, 0.02, 0.25, {"nemochonk": 131072, "qwen4": 262144})
MODES = {mode.name: mode for mode in (SAFE, FULL)}


def mode():
    try:
        return MODES.get(config.read().get("memory"), SAFE)
    except (OSError, ValueError):
        return SAFE


def amount(size):
    return f"{size / 2**30:.3g} GiB" if size >= 1 << 30 else f"{int(size) >> 20} MiB"


def whole(tokens):
    return max(0, int(tokens) // 1024 * 1024)


def limited(wanted, per_token, memory, graphics, limit):
    """What to tell if the graphics memory limit, and not the free memory, is in the way of a larger context. Else nothing.

    memory, graphics: bytes that each of the two has left for the context."""
    target = min(wanted, whole(memory // per_token))
    missing = target * per_token - graphics
    if not target or missing <= 0:
        return ""
    return (f"the graphics memory limit of {limit / 2**30:.1f} GiB allows only {whole(graphics // per_token)} tokens, and the free memory {target}. "
            f"That needs a limit of {-(-(limit + missing) * 10 // 2**30) / 10:.1f} GiB")
