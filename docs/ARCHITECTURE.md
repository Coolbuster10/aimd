# AIMD architecture

Facts marked **checked** were
verified against Unsloth 2026.12.15 and its llama.cpp `b13559-mix-79559e3`.

## Parts

```
Unsloth  -- starts -->  AIMD folder/llama-server   (the router)
                          |
                          +-- probe, no model, or any doubt --> exec AIMD Core (same process, same arguments)
                          +-- a model a special engine can run --> start the engine, stay as its parent
```

| Part | What it is |
|---|---|
| Router | One Python file plus `lib/launcher/`. Reads the arguments and the model header, picks an engine, logs why. |
| AIMD Core | The patched llama.cpp named by the `core` setting, with Unsloth's own bundled `llama-server`, used in place, as the fallback. |
| Citron | The Qwen4 engine: a port of Kazuho Oku's Citron to the Radeon 880M. `aimd build qwen4` builds it. |
| NemoChonk engine | Made for one model, on top of Kazuho Oku's Citri. `aimd build nemochonk` builds it. |

## The router's language: Python

It uses only the standard library and starts in about 20 ms here, against model loads of 10 seconds or more, so a
compiled router (1 ms) would add a build step for no gain anyone could notice. It must run as `/usr/bin/python3 -I`,
because a leaked AppImage `PYTHONHOME` stops ordinary Python from starting, and `-I` ignores it (**checked**).

## The AIMD folder

The folder to select is `bin/` in this repository.

- `llama-server`: the router, a real executable file.
- `core`: a link to the folder of the llama.cpp in use, patched or Unsloth's own. The router creates it.

Unsloth decides which options to send by inspecting the real server and its libraries. It finds them through wrapper
scripts that contain `exec "$(dirname "$0")/..."` in their first 256 bytes, so the router carries that line as a comment,
leading through `core`. With it, everything Unsloth detects is the same as for its own folder (**checked**, 58
capabilities). Links to the single libraries were tried first: they missed one capability, and some broke at each
update. The `core` link names a folder that Unsloth replaces in place, so an update needs nothing from us (**checked**
with a real update from `b13171` to `b13559`).

**Huge lookup tables stay on disk.** Qwen4 has a 20 GB n-gram table, `per_layer_token_embd.weight`. llama.cpp can leave a
table over 4 GiB on disk and read only the rows it needs. On a GPU that shares the RAM it does not do so by itself:
`--load-mode none`, and the automatic mode there, put the whole table in memory. A test was stopped with 1.6 GiB free
(**checked**). So for a model with such a table the router adds `--lazy-mode on` as the last option, which wins over any
earlier one. Unsloth has a similar rule for loads it judges too large. Ours does not depend on that estimate.

What both builds do with the table, read from what the server reports before it loads any weights (**checked**, 25 December 2026):

| `--lazy-mode` | `mmap`, `mmap+mlock` | `none`, `auto` or absent, `mlock`, `dio` |
|---|---|---|
| absent (Unsloth's build only) | disk | **memory** |
| `off` (Unsloth's build only) | read ahead into the page cache | **memory** |
| `on`, what the router adds | disk | disk |

After a 5,300-token chat, 211 MiB of the 20.3 GiB table was in memory. `test/test_loading.py` checks that the router adds the option for every
loading mode, and with `QWEN4_MODEL=/path/to/first/file.gguf` it also asks both real builds.

**Loading without mmap** (`lib/launcher/loading.py`). `mmap` reads weights through the page cache, so on a GPU that shares the RAM a model is briefly there
twice, and once memory is full Linux fetches dropped pages again 4 KiB at a time. The router replaces `--load-mode mmap` with `none` if this fits in the
available memory with 3 GiB to spare: every file of the model except a table that stays on disk, the picture part, the drafter, both contexts, and 2 GiB of
working memory. The context is an upper limit from the header, with sliding windows counted as full. If it does not fit, if anything cannot be read, or if
`"load_without_mmap"` is false, Unsloth's choice stays. Other loading modes are never changed. Without the option llama.cpp already uses `none` on
such a GPU. The rule has a price: what stays on the CPU's side becomes a real copy that Linux cannot drop, 3 GiB for Muse and 0.8 GiB for Qwen4.

**The log line.** For each model the router prints one line to the server's log: process number, time, model, engine and
reason. After a fallback there is a second line. Core keeps the router's process number; Citron runs right below it.

**The notification.** Nothing an engine reports about itself reaches Unsloth's screen. A stand-in engine marked its model
name, alias, path, build and fingerprint, and none of the marks came back in the status, the model list or a chat reply
(**checked**). So the router shows desktop notifications (`notify.py`), by default only for problems: Core takes a model that a special
engine is made for and the owner did not choose that, the memory ran out, or something failed. One silent line that replaces the last one and does not
stay in the list. What was shown is noted in the session's runtime folder, and a problem comes again only after it was fixed: the engine got ready, or the
model was unloaded normally. The router also notes there what it started, for `status` (`status.py`). That is matched by process number and start time.

**Clear the setting in Unsloth before deleting or moving this folder.** Unsloth treats the folder as a deliberate choice
and never falls back to its own copy, so no model would load (**checked**).

While the setting is on, Unsloth does not update its llama.cpp. To update: clear the setting, update, select the folder
again.

## Starting a model

1. If `--help`, `--version` or `--list-devices` appears *anywhere* in the arguments, or there is no `-m`, use Core.
   Unsloth also probes with `--reasoning-budget N --help`.
2. Read the first header field, `general.architecture`. If no special engine lists it, use Core. Most models stop here.
3. Otherwise read the whole header (about 0.35 s) and apply the routing rules. Any "no" means Core.

`lib/launcher/citron.py` holds the rules, the option lists and the reason for each ignored option. `router.plan` decides, and both a launch
and `aimd explain` call it, so they cannot disagree.

**How a model is known.** By `general.architecture`, every number and short list in the header, and the name and shape of every tensor
(`structure.py`, `structures.json`). Never by its name, size or hash. Layers that only predict further tokens are ignored, and may be missing.

**The engine has the last word.** Before every launch it is asked with `--check` (1 to 4 seconds): it lays out all tensors, tests the special tokens, and
renders the file's own chat template for conversations of every kind, to compare that with what it writes itself. If it says no, llama.cpp runs
the model if the weights fit in memory, with one notification. Otherwise nothing starts.

**The lookup table** (`table.py`) may be in the model's file, in its second shard, or in a file that Unsloth names with `--ple`. If it is missing, the router looks
for a file with exactly this one tensor in the right shape, in the same download first and then in all model folders, and links it next to the
model in `linked/` in the AIMD folder. It never counts as memory. Unsloth 2026.12.17 offers and accepts a
lone first shard (**checked** with its own functions, not in the app), so no folder has to be added there. With `linked/` added, each model is listed
twice. `aimd link` makes the same links before a launch.

**Routing rules for Citron**
1. `general.architecture` is `qwen4exp` **and** the model's dimensions are the ones Citron is written for. The
   architecture alone is not enough: Qwen3.8-Flash-Next uses it too.
2. Every tensor type is one Citron supports.
3. The GPU is one Citron was tested on.
4. It fits at the requested context with 4 GiB left for the desktop. The estimate is the size of the files that go to the
   GPU, 1 GiB for kept chats and 17 KiB for each token of context. For Qwen4 with drafter and image file that is 17.3 GiB at 32K,
   17.9 at 64K, 18.9 at 128K and 19.1 at 142K. Measured: a full 142K chat needed 18.8 GiB (**checked**).
5. Every option, and every `LLAMA_ARG_*` variable, is in one of two lists: *honoured* or *safe to ignore*. Anything
   else means Core. Unsloth sends about 20 options on every launch, so "every option is supported" would never be true.

**Context size.** Unsloth's Auto picks a size from the free memory at that moment, so it changes from load to load. It sends
`--fit-ctx` only with a size the owner chose (**checked**), so the router can say which of the two it was. It never changes
the size: Unsloth would go on showing the old one and send prompts that no longer fit.

**Drafter.** Unsloth's automatic mode sends `--spec-type none`, while "off" sends no drafting option at all (**checked**).
So no option means no drafter. Otherwise the drafter in the settings file is used, then the one Unsloth names.

**Settings that belong to one request** are seen only after the model has loaded, so the router cannot send them elsewhere.
Both engines take every value that llama.cpp takes. One that is not possible becomes the nearest that is (`top_k` 0 or above
64 becomes 64 in Citron), and a field that is not supported is ignored, each with one line in the log. Only fields that
promise the form of the answer get an error: `response_format`, `json_schema`, `grammar` and a forced `tool_choice`. The list
of what Unsloth sends is `test/unsloth_requests.json` in both engines.

**One slot.** Citron answers one request at a time and reports one slot. Others wait in line, and a waiting request whose
client has gone is dropped without running. A chat title waits for the reply in progress and keeps the main chat cached.

## The model that is larger than the memory

NemoChonk Nano 95B in IQ2_XXS takes 26 GiB on the GPU's side and 1.5 GiB for its embedding table, on a laptop with 30.5 GiB for everything.
`lib/launcher/nemochonk.py` applies to that model in every compression. Measured in `bench/nemochonk-2026-12-25.md`.

1. **Expert layers on the CPU.** `--n-cpu-moe` with `mmap`: as few layers as leave 2 GiB available, usually 1 to 3. That option
   counts blocks, and not every block has experts, so the rule reads the header to translate one into the other.
2. **A watchdog.** Unsloth's server runs as a child here, not with `exec`. Below 1.5 GiB of available memory the log says so,
   and below 1 GiB for a second the server is asked to stop. It is killed if it is still there a second later, or at once below 0.75 GiB. There is no fallback to Unsloth's own options, which could take all the memory.
3. **Help with loading.** The server maps the file, has Linux read all of it and then copies the GPU's part, whose beginning is gone again by
   then. In about one of seven starts it came back only 4 KiB at a time. The router sees that in `/proc/PID/stat`, finds the server's place
   through `/proc/PID/pagemap` and reads the next GiB in large pieces. When the server is ready it reads the CPU's layers once more.
4. **Photos and drafter** are removed from the arguments unless they are switched on. The photo part runs on the CPU. `--spec-type ngram-mod`,
   which Unsloth sends by itself, does not need a second model and is on, with its own switch (`aimd ngram on|off`).
5. **Old prompts** may take 1 GiB instead of 8.
6. **Context:** 64K unless the owner chose a size. Unsloth's Auto asks for 443,648 tokens. Unsloth reads the real size from the server.
7. **The engine made for it** goes first (`engine_command`). Its size on the GPU is calculated from the header by the engine itself, which gives exactly what was measured: 25,354 MiB and 5,280 bytes for each token. It is a Ruby and Vulkan program from the same family as Citron, in a clone of its own, and
   takes 26 GiB that cannot be dropped. It starts only if at least 1.1 GiB stays available at the lowest point, photos and drafter are off, and it knows every option
   (the list for Citron). The context is 64K, 48K or 32K, the largest that fits both the available memory and the GPU's limit. `--draft` follows `aimd ngram`. Its memory grows by about 100 MiB in use, so the
   owner is told to close apps only close to 1 GiB, and idle apps are moved to swap every 15 seconds while memory is that low. The engine gives kept chats back, and tells the open chat why if it is stopped. Unsloth shows an engine that just ends as a normal end of the answer. If there is too little memory for it, nothing else starts: the router ends with the reason, which Unsloth shows after a failed load (**checked**). llama.cpp runs the model as described here if the engine cannot read the file and all of it fits in memory, or with `aimd engine off`, photos or the drafter on, or without the engine. Measured in `bench/nemochonk-engine-2026-12-28.md`.
8. **Idle apps go to swap first,** through `memory.reclaim` of the owner's own control groups (`reclaim.py`). Terminals, the desktop and anything that
   runs a model are left alone.

## Memory modes

The numbers above are those of the mode `safe`. `lib/launcher/memory.py` holds every number of both modes, `aimd memory full|safe` picks one.
In `full` the same rules use smaller margins, Qwen4 gets the watchdog too, and the available memory is read every 0.02 s instead of 0.1 (one read
takes 10 microseconds). An app that takes 2 GiB a second gets 40 MiB between two looks, so the model is killed with more than 200 MiB left (tested with
made-up numbers). Unsloth's Auto then means the largest context that fits. If the graphics memory limit allows less than the free memory does, the reason
names the limit that would be needed.

## Model updates

`update.py`. What is under way is in `~/.local/state/aimd/updates.json`, so every step can be interrupted: download, ready, swapping, trial, then nothing.

- **Is there a new version?** The uploader's repository is the one that has a file of the same name. Its list of files gives each SHA-256 without a download.
- **Did the lookup table change?** The uploader's file has another header than ours. AIMD reads that header (a part of the file) and hashes it together with our
  table. If that gives the uploader's SHA-256, the table is the same.
- **Which engine?** The header is written into a file with a hole for the weights, and the engine checks that as it checks a real one (`--check`).
- **Swap:** two renames for each file, while the router's lock (`turn.py`) keeps every model from starting. A download that finishes while a model is loaded is
  put in place by the next launch.
- **Trial:** for the first launches the router watches the engine also where it normally gives its place to Unsloth's build. If the engine fails before it is
  ready, the old files come back and the same launch goes on with them. Too little memory does not count as a failure. Three starts without an answer do.
- **The units** are `aimd-updates.timer` and `.service`. Exit status 75 means "later", and systemd starts the check again after 30 minutes.

## Environment

Unsloth puts the AIMD folder first in `LD_LIBRARY_PATH`, which beats the path stored inside a llama.cpp binary. The
router therefore *replaces* that variable with the chosen engine's own folder. Otherwise one build could load another
build's libraries.

## Long chats

Unsloth shortens a chat, not AIMD or the engine (**checked** on 2026-12-28 with a second copy of Unsloth and contexts of 4K). An engine must
offer what that needs, or the chat stops when the context is full:

- `/v1/chat/completions/input_tokens`, `/apply-template` and `/tokenize`, with which Unsloth measures the chat before each request.
- the real context size in `/props`, also when the router starts the model with less than Unsloth asked for.
- llama-server's error for a prompt that is too long (400, `exceed_context_size_error`, `n_prompt_tokens`, `n_ctx`).
- `continue_final_message`. When an answer ends with `length`, Unsloth's window sends it back, up to three times, to be continued.
- `thinking_budget_tokens`, with which Unsloth keeps room for the answer.
- an error in the open stream before the engine is stopped. An engine that just ends looks like the end of the answer.

llama.cpp and Citron do all but the last. The NemoChonk engine did none of it except the size before 2026-12-28.

## One model at a time

`turn.py` holds a file lock from before a chat model is loaded until its engine has ended. The engine inherits the lock, so killing the router
does not release it early. A second load waits for the lock, for models that something else started (found in `/proc`), and for the
graphics memory to be given back. After 30 seconds it gives up and names the model that is still loaded. Unsloth's embedding helpers do not count.

## Failure and shutdown

- **The patched build** runs as a child, like Citron. If it ends before it is ready, the router waits until its memory is free and
  then `exec`s Unsloth's own server with the same arguments. An option it does not know ends it at once, before it loads anything.
  Probes go to the patched build too, so Unsloth sees what that build can do. Of 60 capabilities it lacks 5: `--spec-draft-adaptive`,
  `--kv-resident`, `--cache-ram auto`, `--moe-cache-mib auto`, and counting a separate drafter when it fits a model (**checked**).
  Helpers for document search and mixture-of-experts models always run on Unsloth's own server, which is faster for the latter
  (`bench/llama-patches-2026-12-25.md`).
- **Unsloth's own server** is started with `exec`, so afterwards there is no router left to notice a failure. The router can only check
  beforehand that the file exists and can be run, and explain what to do if not. To switch AIMD off, clear the setting.
- **Citron** runs as a child. If it exits before it is ready, the router waits until it is gone and the kernel's count of GPU
  memory is back where it was, and then `exec`s Core with the original arguments plus the lookup table rule. If the memory
  is not free after 10 seconds, it starts nothing and says so.
- After Citron was ready, a crash ends the router too. Unsloth then shows an error in the chat and loads the model again by
  itself (**checked**).
- "Ready" means the weights are loaded: Citron opens its port only then.
- Unsloth sends `SIGTERM` to the router only, waits 5 seconds, then kills it. The router passes the signal on, and the
  child is set to die with its parent.
- Unsloth may start a second `llama-server` with `--embedding` for document search. It goes to Core.

## Safety

- Model files are untrusted: every length, count and offset is checked against the file size and a fixed limit.
- Arguments are passed as arrays. No shell.
- Unsloth passes the API key as a file (`--api-key-file`). Its contents are never read by the router or logged.
- Unsloth sends no `--host`, so engines must default to `127.0.0.1`.

## Installing

`install` copies the program to a folder and records its files in `installed.json`. Only recorded files are ever replaced or removed. The settings file is
removed at uninstall only if the installer made it. Uninstalling is refused while Unsloth still uses the folder. Unsloth's database is only read, for
the model folders and that setting. The project's name comes from `lib/launcher/name.py`.

## The engines

`aimd build` (`engines.py`) downloads each engine at the exact commit written there, without its history, plus the llama.cpp commit that the engine pins and
a few Ruby gems at fixed versions. All of it stays in `engines/` in the AIMD folder. A new version gets a new folder, and the setting changes only after
the build has succeeded. Uninstalling removes that folder and the settings that name it.

`needs.py` knows what each engine needs: graphics memory limit, RAM, programs and Ruby. The installer uses it for its suggestion and `aimd doctor` for its
checks, so both show the same commands. They are only shown, never run. Each Ruby engine keeps a link to the Ruby it was built with, because compiled extensions
only run with that one and Unsloth may start AIMD with another `PATH`.

## Source of AIMD Core

**The patched build** is `ggml-org/llama.cpp` at the commit in `patches/base` (b13710, MIT) plus the files in `patches/`. `build-llama` builds it.
Keep the build number: Unsloth reads it to decide what a server can do.

**Unsloth's build**, as studied for this project:

Upstream llama.cpp `b13559` plus Unsloth's merged changes, published as a release archive:
`llama.cpp-source-b13559-mix-79559e3.tar.gz`, SHA-256
`6800cdf702e20f750820c6efc9139dcbd7baa1f7207671100162f43aa5646005`.
The commit it reports, `c23748fe3`, is not in the public repository, so identify the source by archive and checksum.
That archive builds here (**checked**), but it contains AGPL files, so AIMD never copies, patches or publishes it.
