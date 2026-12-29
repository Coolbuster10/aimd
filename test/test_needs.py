"""What is suggested and shown on computers that are not here: the graphics chip, the memory, the distribution and Ruby are made up."""
import os
import shutil
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "lib"))
from launcher import needs

GIB = 1 << 30
OURS, OTHER, NVIDIA = ("0x1002", "0x150e"), ("0x1002", "0x15bf"), ("0x10de", "0x2684")


class Needs(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.folder)
        self.change(needs, MODPROBE=self.folder, OUR_FILE=f"{self.folder}/aimd-gpu-memory.conf", OS_RELEASE=f"{self.folder}/os-release",
                    RUBY_FOLDER=f"{self.folder}/ruby-3.4")

    def change(self, where, **values):
        for name, value in values.items():
            patch = mock.patch.object(where, name, value)
            patch.start()
            self.addCleanup(patch.stop)

    def computer(self, ram, limit=None, chip=OURS, own=0.5):
        """RAM as Linux counts it, and the usual limit of half of it unless another is given."""
        card = mock.Mock(kind=chip)
        card.bytes = lambda *names: round(sum({"vram_total": own, "gtt_total": limit or ram / 2}.get(n, 0) for n in names) * GIB)
        self.change(needs.gpu, cards=lambda: [card])
        self.change(needs, ram=lambda: round(ram * GIB))

    def system(self, text, *tools):
        with open(needs.OS_RELEASE, "w") as file:
            file.write(text)
        self.change(needs, which=lambda tool: tool in tools)

    def test_the_suggestion_follows_the_memory(self):
        for ram, limit, engines, low in ((14.5, None, [], []), (22.5, None, [], []), (30.5, None, ["qwen4", "muse"], ["qwen4", "muse"]),
                                         (30.5, 22, ["qwen4", "muse"], []), (30.5, 26, ["qwen4", "muse", "nemochonk"], []),
                                         (62, None, ["qwen4", "muse", "nemochonk"], [])):
            self.computer(ram, limit)
            self.assertEqual((needs.suggested(), needs.low(needs.suggested())), (engines, low), (ram, limit))

    def test_the_limit_leaves_room_for_the_system(self):
        for ram, own, engines, gib in ((30.5, 0.5, ["qwen4"], 22), (30.5, 0.5, ["qwen4", "nemochonk"], 26), (27, 4, ["qwen4"], 19), (46, 0.5, ["nemochonk"], 38)):
            self.computer(ram, own=own)
            self.assertEqual(needs.right_limit(engines), gib)
            self.assertGreaterEqual(ram - gib, 4)

    def test_the_commands_for_the_limit(self):
        self.computer(30.5)
        self.system("ID=ubuntu\nID_LIKE=debian\n", "update-initramfs")
        self.assertEqual(needs.limit_commands(22), [f'echo "options ttm pages_limit=5767168" | sudo tee {needs.OUR_FILE}',
                                                    "sudo update-initramfs -u -k all", "systemctl reboot"])
        self.assertIn("RESTART", needs.limit_help(["qwen4"]))
        with open(f"{self.folder}/mine.conf", "w") as file:
            file.write("# a note\noptions ttm pages_limit=1000\n")
        self.assertEqual(needs.limit_commands(22)[0], f"sudo sed -i 's/pages_limit=[0-9]*/pages_limit=5767168/' {self.folder}/mine.conf")
        with open(f"{self.folder}/mine.conf", "w") as file:
            file.write("options ttm pages_limit=5767168\n")
        self.assertEqual(len(needs.limit_commands(22)), 2)  # set, but Linux was not restarted since

    def test_other_graphics_chips_get_no_suggestion_and_are_told(self):
        for chip, text in ((OTHER, "You can still try them"), (NVIDIA, "need an AMD chip")):
            self.computer(62, chip=chip)
            self.assertEqual(needs.suggested(), [])
            self.assertIn("UNTESTED", needs.about())
            self.assertIn(text, needs.about())

    def test_an_untested_chip_is_used_only_if_the_owner_chose_it(self):
        from launcher import citron
        for chip, chosen, works in ((OURS, False, True), (OTHER, False, False), (OTHER, True, True), (NVIDIA, True, False)):
            self.computer(62, chip=chip)
            with mock.patch.object(citron.config, "read", lambda: {"untested_gpu": chosen}):
                if works:
                    citron.check_gpu()
                else:
                    self.assertRaises(citron.No, citron.check_gpu)

    def ruby(self, folder, version, headers=True):
        os.makedirs(f"{folder}/bin")
        path = f"{folder}/bin/ruby"
        with open(path, "w") as file:
            file.write(f"#!/bin/sh\nprintf '%s\\n' {path} {version} {version} {folder}\n")
        os.chmod(path, 0o755)
        for name in ("bin/gem", *(["ruby.h"] if headers else [])):
            open(f"{folder}/{name}", "w").close()
        return path

    def test_ruby_from_the_shown_commands_is_found_before_an_old_one(self):
        self.system("ID=ubuntu\nID_LIKE=debian\n")
        old = self.ruby(f"{self.folder}/system", "3.3.8")
        with mock.patch.object(needs.shutil, "which", lambda tool, **_: old if tool == "ruby" else f"/bin/{tool}"):
            self.assertEqual(needs.missing_ruby(), ["Ruby 3.4 (yours is 3.3.8)"])
            said = needs.missing_help(["qwen4"])
            for text in ("sudo apt install", "ruby-build 3.4.13", "untested"):
                self.assertIn(text, said)
            self.assertEqual(needs.missing_ruby() and needs.uses_ruby(["muse"]), False)
            new = self.ruby(needs.RUBY_FOLDER, "3.4.13")
            self.assertEqual((needs.missing_ruby(), needs.ruby().program), ([], new))

    def test_every_distribution_gets_commands(self):
        with mock.patch.object(needs.shutil, "which", lambda tool, **_: None):
            for text, command in (("ID=cachyos\nID_LIKE=arch\n", "pacman"), ("ID=debian\n", "apt"), ("ID=fedora\n", "dnf"), ("ID=void\n", "package manager")):
                self.system(text)
                said = needs.missing_help(["qwen4", "muse"])
                self.assertIn(command, said)
                self.assertEqual("untested" in said, "arch" not in text)


if __name__ == "__main__":
    unittest.main()
