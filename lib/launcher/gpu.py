"""What the kernel says about the graphics cards."""
import os
import re

DRM = "/sys/class/drm"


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

    def used(self):
        """Bytes in use, its own memory and the shared RAM together."""
        return sum(int(self._read(name) or 0) for name in ("mem_info_vram_used", "mem_info_gtt_used"))


def cards():
    try:
        names = sorted(n for n in os.listdir(DRM) if re.fullmatch(r"card\d+", n))
    except OSError:
        return []
    return [Card(os.path.join(DRM, name, "device")) for name in names]


def used():
    return sum(card.used() for card in cards())
