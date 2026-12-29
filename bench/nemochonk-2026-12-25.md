# NemoChonk Nano 95B on a laptop that is too small for it, 25 December 2026

**Result: it runs at 19 to 22 tokens per second with 1 to 4 of its 28 expert layers on the CPU's side. The drafter makes it slower and stays off.
Photos work, but cost 20 to 30% of the text speed, so they are off until switched on.**

`ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF`, IQ2_XXS (28.14 GB), checksums correct. Unsloth's llama.cpp b13656 through
the router. Radeon 880M, 30.5 GiB of RAM, balanced profile, charger in, GNOME with the owner's browser open. 8K context, one slot,
`mmap`, temperature 0. A fresh server for each run. Every run had a watchdog that stops the server below 1.5 GiB of available RAM. It
never had to.

Each run: summarise a text (2957 tokens in, 160 out), then write a class (35 in, 240 out).

## How many expert layers on the CPU

Three alternating runs, every value.

| Layers | Writing code, tok/s | Writing text, tok/s | First prompt, tok/s | Disk per token, MB (text / code) | Longest pause | Lowest available RAM, GiB |
|---|---|---|---|---|---|---|
| 12 | 18.64, 18.27, 18.24 | 17.40, 17.12, 17.14 | 90, 79, 56 | 0.33 / 0.78 | 120 ms | 10.17, 10.11, 10.21 |
| 8 | 20.36, 20.37, 20.44 | 18.43, 18.50, 18.47 | 129, 132, 131 | 0.10 / 0.25 | 68 ms | 6.83, 6.73, 6.80 |
| **4** | 21.97, 21.98, 21.83 | 19.15, 18.17, 19.04 | 154, 145, 153 | 0.08 / 0.08 | 64 ms | 3.57, 3.61, 3.55 |
| 2, idle apps in swap | 22.58, 22.69, 22.49 | 19.69, 20.01, 19.71 | 166, 166, 168 | 0.07 / 0.06 | 61 ms | 2.04, 2.09, 2.26 |

- The first prompt includes getting the CPU's layers back from the disk. A second long prompt was read at 128, 172 and 184 tok/s with 12, 8 and
  4 layers (one run each).
- "Available" counts the CPU's layers, because Linux may drop them. It is not memory to spare: without them the model gets slower.
- Two layers are 3% faster than four, but leave half a GiB above the watchdog. One browser tab could end the chat. So the rule uses four.

**The disk is not the limit** while writing, as long as the CPU's layers fit in the free memory. When they do not, it is: see the drafter.

## Later the same day: smaller limits and larger contexts

The owner found 3 GiB to spare too careful. The rule now keeps 2 GiB available, uses the fewest expert layers on the CPU that allow that, warns
below 1.5 GiB and stops the model below 1 GiB. No browser and no Unsloth were open. One run per size, with a prompt that nearly fills the context and
a fact hidden near its start. All three answers gave that fact.

| Context | Prompt, tokens | Layers on the CPU | Reading | Writing with a full context | Longest pause | Lowest available RAM |
|---|---|---|---|---|---|---|
| 16K | 15,721 | 2 | 85 s (186 tok/s) | 20.8 tok/s | 79 ms | 3.4 GiB |
| 32K | 32,097 | 1 | 175 s (184 tok/s) | 20.3 tok/s | 78 ms | 2.5 GiB |
| 64K | 64,372 | 2 | 414 s (155 tok/s) | 18.6 tok/s | 82 ms | 2.5 GiB |

The layers differ because the free memory at the start did: 26.7, 28.3 and 28.2 GiB. All three pass, so "Auto" now means 64K. Larger sizes were not tested.

**What "available" is made of,** right after loading at 64K: 3.6 GiB available, of which 0.3 GiB was free and nearly all the rest was the model
file in the page cache. After the long prompt: 3.0 GiB available, 1.5 GiB free.

**Too many browser tabs.** At 64K, while the model was writing, a test browser opened one heavy page after another. The warning came at tab 17. The model
was stopped at tab 23, about 8 seconds later, at 1.0 GiB. The slowest tab opened in 0.9 s and no waiting program was held up for more than 12 ms. One run.

## Loading

Usually 32 to 45 seconds, of which the server spends 18 having Linux read the whole file. In 6 of about 45 loads the copy to the GPU then
went at 170 MB/s, 4 KiB at a time, and loading took 126 to 186 seconds.

The likely cause: mapping the whole file first makes Linux stop reading ahead for it. These did not prevent it: reading the file alongside, and the
server's staged uploads (`LLAMA_LOAD_MMAP_STAGED=1`). `LLAMA_MMAP_POPULATE=0` changed nothing visible. The rule now watches for the 4 KiB reads, finds the
server's place in the file and reads the next GiB in large pieces. **That is not proven yet:** in the 20 loads since then no slow one came up. The helper found
the right place during the warm-up of each load, which reads the CPU's layers the same way.

## Drafting repeated text (`--spec-type ngram-mod`), no second model: on

Unsloth asks for this by itself with this model, and the rule used to remove it. The model has recurrent layers that cannot be rolled back, but llama.cpp
handles that with checkpoints. The owner's rule for turning it on: editing at least 10% faster, new text at most 2% slower, answers correct. 64K context,
temperature 0, 2 expert layers on the CPU, a fresh server each. Order: off, on, on, off for the first three rows, on, off, on, off for the last.

| | Off | On | Difference |
|---|---|---|---|
| Editing a 200-line file (rename in 20 places), tok/s | 22.31, 22.31 | 29.52, 30.59 | +35% |
| The same, seconds | 75.1, 75.1 | 56.8, 54.8 | |
| New text, first 900 tokens (all of it thinking), tok/s | 22.47, 22.55 | 22.09, 22.45 | -1.1% |
| New text, the whole story (1286 and 1289 tokens), tok/s | 22.36, 22.29 | 21.79, 21.88 | **-2.2%** |

All four edited files were exactly right. The stories are the same up to the last sentences and both are fine. One wrong guess of 64 tokens cost the
time. One more pair is not counted: 22.69 off and 20.22 on, but during the second one the owner's browser had taken memory. The whole story misses the limit by a
little. **The owner accepted that, so it is on.** `aimd ngram off` switches it off.

## The six test programs

An LRU cache and a calculator, at temperature 0 and twice at 1.0, 64K context, low thinking. The code ran in a sandbox against 8 and 28 checks. **All six pass
all checks.** No text was repeated in a loop, and there was not one broken character. It thinks for long: 4,950 to 11,581 tokens per program, 4 to 10 minutes. One run
first ended at a limit of 9,000 tokens in the middle of its thinking, and passed with 16,000. Three of the six had `ngram-mod` on. 19.0 to 22.3 tok/s.

With the owner's browser open (1.2 GiB) and 64K: 1.8 to 2.1 GiB available at the lowest, still above the warning at 1.5. In one run it was 1.47, which would have
shown the warning.

## Drafter (`mtp-…-MXFP4`, 3.5 GB): not recommended

One run each, on code, where it does best.

| | Writing code, tok/s | Accepted | Disk per token | Longest pause | Lowest available RAM |
|---|---|---|---|---|---|
| Off, 4 layers (three runs above) | 21.8 to 22.0 | - | 0.08 MB | 64 ms | 3.6 GiB |
| 1 token, 8 layers | 13.4 | 96 of 143 | 5.6 MB | 1037 ms | 3.9 GiB |
| 2 tokens, 8 layers | 11.3 | 119 of 240 | 16 MB | 383 ms | 4.6 GiB |
| 3 tokens, 8 layers | 9.8 | 135 of 306 | 20 MB | 847 ms | 4.6 GiB |

It guesses well, but its 3.3 GiB push four more expert layers to the CPU's side, and those no longer fit in memory. One run per setting is only
screening. The difference is far larger than any seen between equal runs. With text, 1 token gave 10.3 and 11.7 tok/s instead of 19.
The runs with 2 and 3 tokens had no text prompt before, so they started with less of the model in memory. Without a drafter that cost 5 tok/s
(17.0).

## Photos (photo file on the CPU, `--no-mmproj-offload`)

Two runs. That keeps 1.7 GiB off the GPU, but the file and 0.8 GiB of working memory still come out of the same RAM. Six expert layers go to the CPU's side.

| | Photos off | Photos on |
|---|---|---|
| Writing code, tok/s | 21.7 | 17.6, 17.5 |
| Writing text, tok/s | 18.9 | 14.3, 14.0 |
| Writing code right after a photo, tok/s | - | 13.6 |
| First prompt, tok/s | 152 | 52, 45 |
| Lowest available RAM, GiB | 3.6 | 2.9, 2.8 |
| Swap used at most, GiB | 3.4 | 5.7, 5.9 |

One 1024 x 768 photo took 60 and 58 seconds to the end of a two-sentence answer, which was right both times.

## Moving idle apps to swap first

`memory.reclaim` on the control groups of the owner's own apps needs no `sudo`. Swap is compressed RAM here, so only the difference counts.

| | Moved | Compressed copy | Available RAM gained |
|---|---|---|---|
| The owner's browser, most of it in swap already | 426 MB | 78 MB | 371 MB |
| Browser, plus a test browser and a second Unsloth backend | 855 MB | 129 MB | 674 MB |

With that test browser and backend open, three alternating runs:

| | Off | On |
|---|---|---|
| Expert layers on the CPU, chosen by the rule | 5, 4, 5 | 4, 4, 4 |
| Writing code, tok/s | 21.09, 21.81, 21.25 | 21.65, 21.89, 21.92 |
| Writing text, tok/s | 18.93, 19.18, 19.49 | 19.33, 19.19, 19.06 |
| Longest pause, ms | 66, 62, 62 | 138, 61, 65 |
| Unsloth's first answer afterwards, ms (27 without a model) | 52, 91, 117 | 91, 95, 119 |
| Browser: change and scroll a large page, ms (133 without a model) | 269, 245, 266 | 226, 241, 257 |
| Browser: open a page, ms (158 without a model) | 273, 254, 242 | 201, 196, 230 |

It helps a little: one expert layer fewer on the CPU and about 3% on code. Without it, Linux moves nearly as much to swap by itself while the
model loads, so the apps react equally fast. It is on for this model only. With only the owner's browser open it made no difference to the speed.

## Which drive

Both are partitions of the same SSD. Read past the page cache, three rounds, model file on NTFS against a 3 GB test file on btrfs:

| | NTFS, MB/s | Linux (btrfs), MB/s |
|---|---|---|
| 4 KiB, one at a time | 26, 26, 26 | 38, 39, 41 |
| 4 KiB, 8 at a time | 184, 185, 185 | 287, 302, 316 |
| 128 KiB, 4 at a time | 739, 735, 738 | 1116, 1192, 1238 |
| 1 MiB in a row | 2158, 2174, 2187 | 3299, 3348, 3380 |

The Linux side is 50 to 65% faster. That would shorten loading and the first prompt, but not writing, which hardly reads the disk.
A small file is a little easier to read at random places than a large one, so the true difference is somewhat smaller.

## Through Unsloth

With a second copy of Unsloth's backend: loading, chatting, a photo and unloading work. With its context size on "Auto" Unsloth asked for 443,648
tokens. That put 11 layers on the CPU's side, wrote slowly, and the watchdog stopped the model at the first photo. So "Auto" no longer passes that number on. A size chosen in
Unsloth is used as it is.

## An 8 GiB swap file on the Linux drive: an estimate, not recommended

Not made and not tested. The compressed swap holds 3.3 GiB of apps in 0.8 GiB of RAM. A swap file can free at most that 0.8 GiB, and only
if it is used before the compressed swap. Added the normal way, with a lower priority, it frees nothing: the compressed swap is 11%
full. 0.8 GiB is one expert layer, so about 0.4 tok/s, and apps that wake up would wait for the disk. Not worth it.

## 26 December: 18 tok/s reading in normal use

In the owner's own session a prompt of 18,089 tokens was read at 18.1 tok/s (16 min 39 s) and 9,954 tokens were written at 12.9 tok/s. 64K context, five expert
layers on the CPU (3.6 GiB), batches 2048/512, balanced, `ngram-mod` on (it drafted nothing). While reading, 1.4 to 2.2 GiB was available, the disk gave
111 MB/s in pieces of 4 KiB, and the GPU mostly waited (2 to 17% busy).

**Cause: too little free memory before loading.** The CPU's layers no longer fit in what is left, so each batch of 512 tokens reads them from the disk again.
Linux has stopped reading ahead by then. Reproduced with a prompt of 3,928 tokens and 240 written, a fresh server each, one run per row. "Held" means that a program
locked memory until 25.3 GiB was available, as with the owner's browser and Unsloth open.

| Available before loading | Changed | Layers on the CPU | Reading, tok/s | Disk while reading | Writing, tok/s | Lowest available |
|---|---|---|---|---|---|---|
| 25.2 GiB, real browser and Unsloth | nothing | 5 | 28.9 | 21.9 GB | 12.2 | 2.4 GiB |
| 25.3, held | nothing | 5 | 29.5 | 23.2 GB | 10.0 | 1.9 |
| 25.3, held | `ngram-mod` off | 5 | 28.9 | 23.4 GB | 10.5 | 2.1 |
| 25.3, held | 8K context | 4 | 40.1 | 15.1 GB | 13.6 | 1.9 |
| 25.3, held | 3 GiB to spare, the older rule | 7 | 27.3 | 26.9 GB | 12.0 | 3.6 |
| 27.7, Unsloth closed | nothing | 2 | **181.8** | 0.4 GB | **21.1** | 2.2 |
| 26.7, Unsloth closed | `ngram-mod` off | 3 | 171.2 | 2.2 GB | 20.5 | 2.7 |
| 27.6, Unsloth closed | 8K context | 2 | 178.7 | 0.1 GB | 20.6 | 2.8 |

So the numbers above this section hold only from about 26.7 GiB available. Between 25.3 and 26.7 nothing was measured.

Two ideas, tested in a copy and **not in the program**:

| 25.3 GiB, held | Reading | Writing | Lowest available |
|---|---|---|---|
| The router keeps reading the CPU's layers ahead of the server, in large pieces | 95.4, 94.5 | 12.8, 12.9 | 2.1, 2.1 |
| `--ubatch-size 2048` | 51.7 | 7.2 | 1.06, almost stopped |

**Follow-up messages read only what is new.** In five requests of one chat the cache gave 0, 3,258, 4,298, 5,008 and 5,312 tokens; 3,106, 1,044, 561, 8 and 15 were read.
Unsloth's hidden prompt and tools are about 3,100 tokens, once per chat. For 8 new tokens Unsloth shows 3.9 tok/s, which means nothing.

**Correction, the same evening.** The fast rows were first labelled "browser closed". The browser's program was in fact still running; what had closed was Unsloth.

A second slow session: eight layers on the CPU (6.0 GiB), about 23 GiB available before loading. Six requests of one chat:

| Read | From the cache | Reading, tok/s | Written | Writing, tok/s |
|---|---|---|---|---|
| 5,720 | 0 | 33.9 | 439 | 13.4 |
| 28 | 6,158 | 20.0 | 25 | 14.8 |
| 430 | 6,210 | 21.7 | 39 | 12.1 |
| 48 | 6,678 | 4.0 | 103 | 9.0 |
| 3,474 | 6,828 | 18.9 | 39 | 3.6 |
| 555 | 10,340 | 11.8 | 49 | 2.2 |

Afterwards, with the browser closed, Unsloth's window (WebKit) held 1.8 GiB of graphics memory, which cannot go to swap, besides 0.8 GiB in RAM and 1.35 GiB
in swap. Not tested: whether restarting Unsloth before loading gives that back.
