# AIMD

**Beta.** Pick a GGUF model in [Unsloth](https://github.com/unslothai/unsloth)'s desktop app, and AIMD runs it on the fastest engine that works for it on an AMD laptop.

> **Unofficial hobby project.** Not affiliated with, or endorsed by, AMD or Unsloth. The name is "AI" plus "MD". AMD and Radeon are trademarks of Advanced Micro Devices, Inc.

> **Tested on one laptop only:** Radeon 880M (Ryzen AI 9 365), 32 GB of shared memory, CachyOS Linux, GNOME, Unsloth 2026.12.15. Anything else is untested.

## What it does

Unsloth starts AIMD in place of its own `llama-server`. AIMD looks at the model, picks an engine and says which one and why. It knows a model by its structure and never by its file name, so updates, fine-tunes and files of other uploaders work too, if the engine can read their compression.

| Model | Engine |
|---|---|
| Qwen4-35B-A3B and its fine-tunes | A Radeon 880M version of [Citron](https://github.com/kazuho/citron) by Kazuho Oku |
| NemoChonk Nano 95B and its fine-tunes, if they fit in memory | An engine made for it, built on Kazuho Oku's [Citri](https://github.com/kazuho/citri) |
| Models without experts, such as Muse Glimmer 30B | [llama.cpp](https://github.com/ggml-org/llama.cpp) with five patches |
| Everything else, and whenever Citron or the patched llama.cpp cannot run | The llama.cpp that Unsloth installed |

## Speed, before and after

"Before" is Unsloth's own llama.cpp. Balanced power profile, charger in, medians of three runs unless noted.

| | Before | With AIMD | |
|---|---|---|---|
| Qwen4-35B, writing code | 30.4 tok/s | 31.8 tok/s | +5% |
| Qwen4-35B, writing code, with a drafter | 54.8 tok/s | 76.3 tok/s | +39% |
| Qwen4-35B, writing English, with a drafter | 34.5 tok/s | 39.2 tok/s | +14% |
| Qwen4-35B, writing after 15,000 tokens, with a drafter | 31.7 tok/s | 31.8 tok/s | no gain |
| Qwen4-35B, reading 15,000 tokens | 339 tok/s | 509 tok/s | +50% |
| Muse 30B, writing | 8.80 tok/s | 8.92 tok/s | +1% |
| Muse 30B, time per drafting step | 204.6 ms | 163.6 ms | 25% faster |
| NemoChonk 95B, writing code (one run) | 23.1 tok/s * | 28.8 tok/s | +25% |

\* llama.cpp with some layers on the CPU, a setting that AIMD chose. At Unsloth's default settings the model did not fit.

Every run is in [`bench/`](bench). Your numbers will differ.

## Before you install: the graphics memory limit

A laptop chip like the Radeon 880M uses your normal RAM, but Linux only lets it have about half. **On a 32 GB laptop that is too little for Qwen4:** it may fail to load, or run on slower llama.cpp.

**1. Check your limit:**

```sh
awk '{printf "%.1f GiB\n", $1/2^30}' /sys/class/drm/card*/device/mem_info_gtt_total
```

**2. See what you need:**

| Your RAM | Usual limit | What fits | What to do |
|---|---|---|---|
| 16 GB | about 7 GiB | None of the three models below (estimate) | Leave it. Use smaller models |
| 32 GB | about 15 GiB | Qwen4 and Muse with a limit of 22 GiB (estimate). NemoChonk only with 26 GiB and all other apps closed (tested) | Raise it |
| 64 GB | about 31 GiB | All three, one at a time (estimate) | Leave it |

Only 32 GB with a limit of 26 GiB was tested. The limit takes nothing by itself, but a model that uses it all leaves less for your other apps. So don't set more than you need, and always leave at least 4 GiB.

**3. Raise it.** This needs `sudo` and a restart. The first command works out your size, your RAM minus 8 GiB, and writes it to one new file:

```sh
awk '/MemTotal/ {print "options ttm pages_limit=" (int($2/1048576)-8)*262144}' /proc/meminfo | sudo tee /etc/modprobe.d/aimd-gpu-memory.conf
```

Then run the line for your system, and restart:

| System | Command |
|---|---|
| Arch | `sudo mkinitcpio -P` |
| CachyOS with Limine | `sudo limine-mkinitcpio` |
| Ubuntu, Debian (untested) | `sudo update-initramfs -u -k all` |
| Fedora (untested) | `sudo dracut --force --regenerate-all` |

If you want NemoChonk on 32 GB, use `options ttm pages_limit=6815744` in that file instead, which is 26 GiB. `aimd doctor` checks the limit and shows the exact commands for your computer.

**To undo it:** `sudo rm /etc/modprobe.d/aimd-gpu-memory.conf`, run the same line for your system again, and restart.

## Install

You need Linux, Python 3, Unsloth with its llama.cpp downloaded, and the programs that build the engines:

| System | Command |
|---|---|
| Arch | `sudo pacman -S --needed git cmake ninja base-devel shaderc vulkan-headers spirv-headers vulkan-radeon ruby rubygems` |
| Ubuntu, Debian (untested) | `sudo apt install git cmake ninja-build build-essential glslc libvulkan-dev spirv-headers mesa-vulkan-drivers` |
| Fedora (untested) | `sudo dnf install git cmake ninja-build gcc gcc-c++ make glslc vulkan-headers vulkan-loader-devel spirv-headers-devel mesa-vulkan-drivers` |
| Others (untested) | `git`, `cmake`, `ninja`, `make`, a C and C++ compiler, `glslc`, and the Vulkan and SPIR-V headers |

<details>
<summary><b>Ruby 3.4, if you don't use Arch</b></summary>

The engines for Qwen4 and NemoChonk need Ruby 3.4 or later. Ubuntu and Debian come with 3.3, which is too old. Fedora 44 comes with 4.0: the Qwen4 engine builds and passes its tests with that, but no model was run on it, and NemoChonk's engine was not tried. This builds 3.4 in your home folder in a few minutes, and AIMD finds it there. Your system's Ruby stays as it is.

First what Ruby needs, on Ubuntu or Debian (untested):

```sh
sudo apt install git build-essential autoconf patch rustc libssl-dev libyaml-dev zlib1g-dev libffi-dev libgmp-dev libreadline-dev
```

Or on Fedora (untested):

```sh
sudo dnf install git autoconf gcc rust patch make bzip2 openssl-devel libyaml-devel libffi-devel readline-devel zlib-devel perl-FindBin
```

Then, on any system (tested on Arch only):

```sh
git clone https://github.com/rbenv/ruby-build ~/.cache/ruby-build
~/.cache/ruby-build/bin/ruby-build 3.4.13 ~/.local/ruby-3.4
```

To remove it, delete `~/.local/ruby-3.4` and `~/.cache/ruby-build`.
</details>

Then, without `sudo`:

```sh
git clone https://github.com/Coolbuster10/aimd
cd aimd
./install
```

It asks where to install, where your models are, and which engines to build. **Pressing Enter takes the engines that fit your computer.** Each downloads about 50 MB and takes a few minutes. It does not download any models. On a graphics chip that was never tested it says so and suggests none, and you can still choose. If an engine can't be built, it tells you why and how to fix it.

**Connect it to Unsloth**
1. In Unsloth's settings, choose `~/.local/share/aimd/bin` as the custom llama.cpp folder.
2. Restart Unsloth and load a model.
3. If something is wrong, run `~/.local/share/aimd/bin/aimd doctor`. It says how to fix each problem.

**Models it was tested with:** [Qwen4](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF), [Muse](https://huggingface.co/ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF) and [NemoChonk](https://huggingface.co/ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF) in the GSQ-RCO versions by ISTA-DASLab.

**Qwen4's lookup table** is 11 to 41 GB and stays on disk. It can be inside the model's file, a second file (`-00002-of-00002`) or a file of its own. If Unsloth downloaded only ISTA-DASLab's first file (`-00001-of-00002`), Unsloth does not offer the model at all. Then:
1. Download a table from the uploader's `ngram` folder into any of your model folders.
2. Run `~/.local/share/aimd/bin/aimd link FILE` with the first file. It looks for a table that fits and links both files in AIMD's own folder. Nothing is copied or changed.
3. Add the folder it names in Unsloth, once.

**Faster code with Qwen4:** run `~/.local/share/aimd/bin/aimd drafter`. It downloads [DBlaze-FT](https://huggingface.co/nxtlvltech/DBlaze-FT-Qwen4-35B-A3B) by nxtlvltech (801 MB, Apache 2.0), converts it and keeps 551 MB. It shows this and asks first.

## Commands

They are in `~/.local/share/aimd/bin`.

| Command | |
|---|---|
| `aimd status` | the model that runs now, its engine, its context, the largest context that would fit, the memory mode, and the free memory |
| `aimd memory full` | larger chats, with less memory left for other apps. `safe` is the default. See [memory modes](#memory-modes) |
| `aimd doctor` | checks everything, shows the commands that fix a problem, and says which engine really runs each model |
| `aimd models` | the models on this computer |
| `aimd explain FILE` | which engine would run this model right now, and why. It takes the same steps as a real launch |
| `aimd link FILE` | puts a Qwen4 whose second file is missing together, so that Unsloth can load it |
| `aimd build qwen4` | downloads and builds an engine. Also `nemochonk` and `muse`. Needed again after an update of Ruby |
| `aimd models update` | looks for new versions of your models now, and asks before it downloads one. See [model updates](#model-updates) |
| `aimd updates on` | the same once a week, with a notification. Off unless you turn it on |
| `aimd drafter` | downloads and converts the drafter for Qwen4. Asks first |
| `aimd rollback` | goes back to the llama.cpp used before |
| `aimd notify off` | no notifications. `problems` is the default, `all` shows everything |
| `aimd engine off` | runs NemoChonk on llama.cpp: slower, but it needs less memory |
| `aimd photos on` | lets NemoChonk see photos, on llama.cpp only |
| `aimd ngram off` | NemoChonk no longer drafts text that was in the chat before |

Settings are in `~/.config/aimd/config.json`. `aimd` without a command lists them.

### Memory modes

`aimd memory full` or `aimd memory safe`, then load the model again.

| | `safe` (default) | `full` |
|---|---|---|
| NemoChonk starts if this much stays available | 1.1 GiB | 512 MiB |
| NemoChonk is stopped below | 1 GiB | 384 MiB, checked 50 times a second instead of 10 |
| Qwen4 leaves free | 4 GiB | 1.5 GiB, and it is stopped below 384 MiB too |
| Context with Unsloth's Auto | NemoChonk: up to 65,536. Qwen4: what Unsloth asks for, or llama.cpp if that does not fit | the largest that fits, up to 131,072 for NemoChonk and 262,144 for Qwen4 |

A context that you set in Unsloth is used exactly if it fits. If the graphics memory limit is what blocks a larger one, the log, `aimd explain FILE` and `aimd status` name the limit it would need. AIMD never changes it.

**The risk of `full`:** graphics memory cannot be moved to swap. If another app suddenly needs a lot, AIMD stops the model so that the computer does not freeze, and the answer in progress is lost. Close other apps first.

### Model updates

`aimd updates on` turns on a weekly look for new versions, with a systemd timer of your user. Nothing keeps running in between. `./install --updates` does the same.

- **What is compared:** models and lookup tables from [ISTA-DASLab](https://huggingface.co/ISTA-DASLab) that are in your model folders under the name they have there, by SHA-256. Each file is read once. Models that Unsloth downloaded into the Hugging Face cache are left to Unsloth. Offline, or without the drive, nothing happens.
- **You decide:** a notification names the model, the size and whether it keeps its fast engine, with the buttons *Update* and *Later*. AIMD reads only the header of the new file before that. An unanswered notification goes away after 8 hours and comes back with the next weekly look.
- **The update:** the download needs room for a second copy, goes on after an interruption, and is checked by SHA-256. It takes the old file's place under the same name when no model is loaded. Unsloth never lists two versions.
- **If it does not work:** the old version stays as a hidden file (`.aimd-old`) until the new one has loaded and answered once. AIMD asks it for a few words right after loading. If it cannot be loaded or says nothing, the old version comes back and that new version is not offered again.
- **A lookup table** (about 22 GB) is only replaced if the table itself changed, not just its header. Models that link to the same file get the new one too, and the notification names them.

## Uninstall

1. **First clear the custom llama.cpp folder in Unsloth.** Otherwise no model loads.
2. Run `~/.local/share/aimd/install --uninstall`. It removes AIMD, its settings, its weekly timer, the engines it built and the drafter it downloaded. Your models stay.
3. If you raised the graphics memory limit, [undo that](#before-you-install-the-graphics-memory-limit) too.

To update, run `git pull` and `./install` again. To switch AIMD off for a while, only do step 1.

## Known limits

- **One laptop, one tester.** On any other graphics chip, the engines for Qwen4 and NemoChonk are used only if you choose them, and may fail or write wrong text.
- **One model at a time.** A second one waits up to 30 seconds for the first to unload.
- **NemoChonk needs about 26.5 GiB of free memory** (25.8 in the memory mode `full`), so close your browser first. With less it does not load, and a message says how much is missing. That is for the IQ2_XXS version. Larger ones do not fit in 32 GB, and its engine reads no K-quants (such as Q4_K_M) and no model split into several files.
- **Qwen4 answers one request at a time** and does not support every option, such as `response_format`. It sees pictures only with the model's `mmproj` file in the same folder.
- **Another chat template or tokenizer:** the engines for Qwen4 and NemoChonk write chats themselves. If a file's own template would write something else, AIMD uses llama.cpp instead, and a notification says so. Only the default for how much it thinks may differ.
- **A lookup table found in another download** is checked for its shape and type. AIMD cannot see whether a fine-tune changed its contents.
- **A drafter does not always help.** It is best for code.
- **Patched llama.cpp:** [a bug on the similar Radeon 890M](https://github.com/ggml-org/llama.cpp/issues/27007) gave wrong text with Gemma 4. That model is untested here.
- **An Unsloth update can break AIMD.** Then clear the custom llama.cpp folder, and Unsloth works as before.

## Licence and credits

MIT, see [LICENSE](LICENSE). AIMD contains no code from Unsloth, parts of which are AGPL-3.0. It only starts the copy you installed.

The engines stand on the work of **Kazuho Oku** (Citron and Citri) and of **Georgi Gerganov and the llama.cpp contributors**. The patches include work by **Kamil Skowron** and **Mustafa Camurcu**. AIMD was written with help from Claude. The full list is in [CREDITS.md](CREDITS.md), the design in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).
