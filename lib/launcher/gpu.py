"""What the kernel says about the graphics cards."""
import os
import re

DRM = "/sys/class/drm"
AMD = "0x1002"
VENDORS = {AMD: "AMD", "0x8086": "Intel", "0x10de": "NVIDIA"}
TESTED = {(AMD, "0x150e")}  # Radeon 880M and 890M share this number. Only the 880M was tested


class Card:
    def __init__(self, folder):
        self._folder = folder
        self.kind = (self._read("vendor"), self._read("device"))

    def _read(self, name):
        try:
            with open(os.path.join(self._folder, name), encoding="ascii") as file:
                return file.read().strip()
        except OSError:
            return None

    def bytes(self, *names):
        return sum(int(self._read(f"mem_info_{name}") or 0) for name in names)


def cards():
    try:
        names = sorted(n for n in os.listdir(DRM) if re.fullmatch(r"card\d+", n))
    except OSError:
        return []
    return [Card(os.path.join(DRM, name, "device")) for name in names]


MARGIN = 256 << 20  # the desktop's share of the graphics memory changes all the time


def used():
    """Bytes in use, the chip's own memory and the shared RAM together."""
    return sum(card.bytes("vram_used", "gtt_used") for card in cards())


def limit():
    """What the GPU may use, its own memory and the shared RAM together."""
    return sum(card.bytes("vram_total", "gtt_total") for card in cards())


def own():
    """The memory that belongs to the chip alone."""
    return sum(card.bytes("vram_total") for card in cards())


def tested():
    return any(card.kind in TESTED for card in cards())


def amd():
    return any(card.kind[0] == AMD for card in cards())


def name():
    if tested():
        return "Radeon 880M or 890M"
    return " and ".join(f"{VENDORS.get(vendor, vendor)} {device}" for vendor, device in (card.kind for card in cards()) if vendor) or "none found"
