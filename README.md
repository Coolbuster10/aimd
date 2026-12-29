# AIMD

**Beta.** Pick a GGUF model in [Unsloth](https://github.com/unslothai/unsloth)'s desktop app, and AIMD runs it on the fastest engine that works for it on an AMD laptop.

> **Unofficial hobby project.** Not affiliated with, or endorsed by, AMD or Unsloth. The name is "AI" plus "MD". AMD and Radeon are trademarks of Advanced Micro Devices, Inc.

> **Tested on one laptop only:** Radeon 880M (Ryzen AI 9 365), 32 GB of shared memory, CachyOS Linux, GNOME, Unsloth 2026.12.15. Anything else is untested.

## What it does

Unsloth starts AIMD in place of its own `llama-server`. AIMD looks at the model, picks an engine and says which one and why.

| Model | Engine |
|---|---|
| Qwen4-35B-A3B | A Radeon 880M version of [Citron](https://github.com/kazuho/citron) by Kazuho Oku |
| NemoChonk Nano 95B, IQ2_XXS | An engine made for it, built on Kazuho Oku's [Citri](https://github.com/kazuho/citri) |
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

## Install

You need Linux, Python 3, and Unsloth with its llama.cpp downloaded. The engines also need `git`, `cmake`, `ninja`, `make`, a C and C++ compiler, `glslc`, the Vulkan and SPIR-V headers, and Ruby 3.4 (the only version tested) with its development headers and `gem`. On Arch:

```sh
sudo pacman -S --needed git cmake ninja base-devel shaderc vulkan-headers spirv-headers vulkan-radeon ruby rubygems
```

Then, without `sudo`:

```sh
git clone https://github.com/Coolbuster10/aimd
cd aimd
./install
```

It asks where to install, where your models are, and which engines to build: `qwen4`, `nemochonk`, `muse` or `all`. Each downloads about 50 MB and takes a few minutes. It does not download any models.

**Connect it to Unsloth**
1. In Unsloth's settings, choose `~/.local/share/aimd/bin` as the custom llama.cpp folder.
2. Restart Unsloth and load a model.
3. If something is wrong, run `~/.local/share/aimd/bin/aimd doctor`. It says how to fix each problem.

**Models it was tested with:** [Qwen4](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF), [Muse](https://huggingface.co/ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF) and [NemoChonk](https://huggingface.co/ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF) in the GSQ-RCO versions by ISTA-DASLab. Qwen4 needs both of its files in one folder. The drafter for Qwen4 has to be converted once: [how](https://github.com/Coolbuster10/citron/blob/aimd/README-880M.md#dflash2-drafter-for-coding-agents-dblaze-ft).

## Commands

They are in `~/.local/share/aimd/bin`.

| Command | |
|---|---|
| `aimd status` | the model that runs now, its engine, and the free memory |
| `aimd doctor` | checks everything, and says how to fix a problem |
| `aimd models` | the models on this computer |
| `aimd explain FILE` | which engine would run this model, and why |
| `aimd build qwen4` | downloads and builds an engine. Also `nemochonk` and `muse`. Needed again after an update of Ruby |
| `aimd rollback` | goes back to the llama.cpp used before |
| `aimd notify off` | no notifications. `problems` is the default, `all` shows everything |
| `aimd engine off` | runs NemoChonk on llama.cpp: slower, but it needs less memory |
| `aimd photos on` | lets NemoChonk see photos, on llama.cpp only |
| `aimd ngram off` | NemoChonk no longer drafts text that was in the chat before |

Settings are in `~/.config/aimd/config.json`. `aimd` without a command lists them. The one you may need: `"drafter": "/path/file.gguf"`, the drafter for Qwen4. Keep that file outside your models folder.

## Uninstall

1. **First clear the custom llama.cpp folder in Unsloth.** Otherwise no model loads.
2. Run `~/.local/share/aimd/install --uninstall`. It removes AIMD, its settings and the engines it built. Your models stay.

To update, run `git pull` and `./install` again. To switch AIMD off for a while, only do step 1.

## Known limits

- **One laptop, one tester.** On any other GPU, the engines for Qwen4 and NemoChonk may refuse to start.
- **One model at a time.** A second one waits up to 30 seconds for the first to unload.
- **NemoChonk needs about 26.5 GiB of free memory,** so close your browser first. With less it does not load, and a message says how much is missing. Only the IQ2_XXS file works.
- **Qwen4 answers one request at a time** and does not support every option, such as `response_format`. It sees pictures only with the model's `mmproj` file in the same folder.
- **A drafter does not always help.** It is best for code.
- **Patched llama.cpp:** [a bug on the similar Radeon 890M](https://github.com/ggml-org/llama.cpp/issues/27007) gave wrong text with Gemma 4. That model is untested here.
- **An Unsloth update can break AIMD.** Then clear the custom llama.cpp folder, and Unsloth works as before.

## Licence and credits

MIT, see [LICENSE](LICENSE). AIMD contains no code from Unsloth, parts of which are AGPL-3.0. It only starts the copy you installed.

The engines stand on the work of **Kazuho Oku** (Citron and Citri) and of **Georgi Gerganov and the llama.cpp contributors**. The patches include work by **Kamil Skowron** and **Mustafa Camurcu**. AIMD was written with help from Claude. The full list is in [CREDITS.md](CREDITS.md), the design in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).
