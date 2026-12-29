# A patched llama.cpp, 25 December 2026

**Result: faster for Muse. Mixture-of-experts (MoE) models stay on Unsloth's build, which is faster for them.**

Patched build: `ggml-org/llama.cpp` `5090ef2` (b13710, MIT) plus `patches/`. Compared with that version unpatched, and with Unsloth's
`b13656-mix-852f67f`. Radeon 880M, balanced profile, charger in, on the stand. A fresh server for each run. No GPU resets.

## Muse Glimmer 1.5 30B, drafter at depth 3

Three alternating runs of code, agent and English. The patches were also measured one by one before the plan was shortened.

| Build | GPU ms per round | Median | Speed at equal draft acceptance |
|---|---|---|---|
| Unpatched | 206.5, 205.7, 205.8 | 205.8 | - |
| + #33488 | 201.7, 200.4, 202.8 | 201.7 | +2.0% |
| + #34121 | 167.2, 165.4, 166.5 | 166.5 | +23.6% |
| + two rows per group (ours) | 161.7, 163.8, 163.6 | 163.6 | **+25.8%** |
| Unsloth's | 204.3, 204.6, 206.6 | 204.6 | +0.6%, so the patched build is **25% faster** than it |

By the clock, waiting included, a round takes 172.8 ms, against 209.4 unpatched and 207.7 for Unsloth's: about 20% faster.

| tok/s, medians | Unsloth's | Unpatched | Patched | Tokens per round, Unsloth's / patched |
|---|---|---|---|---|
| Code | 17.85 | 18.02 | 19.87 | 3.61 / 3.24 |
| Agent | 15.73 | 15.70 | 21.18 | 3.32 / 3.57 |
| English | 12.41 | 13.42 | 15.19 | 2.59 / 2.84 |

The builds write slightly different texts, so the drafter guesses differently often. That is luck, and why time per round is the fair number.

These runs used the first four patches. The fifth only touches MoE models. One run of the final build through the router gave 20.04 on code and 14.48 on English.

Without the drafter, 4.3K prompt, final build through the router, alternating:

| | Unsloth's | Patched |
|---|---|---|
| Reading, tok/s | 132.8, 130.0, 132.7 | 130.2, 132.5, 133.0 |
| Writing, tok/s | 8.80, 8.79, 8.81 | 8.93, 8.92, 8.91 |

## Qwen4-35B-A3B (MoE) through llama.cpp, no drafter, Unsloth's real launch options

| | Unsloth's | Unpatched, batch 2048 | First four patches, batch 2048 | Final build, batch 2048 |
|---|---|---|---|---|
| Writing code, tok/s | 30.53, 30.74, 30.31 | 29.68, 29.71 | 28.85, 23.93, 28.68, 28.30 | 29.19, 29.40 |
| Reading 4.3K, tok/s | 408, 409, 430 | 416, 429 | 412, 408, 426, 429 | 426, 415 |

- **Two causes.** #34121 switched on a merge of two MoE steps that is slower on this chip (iq3_s 1.63 to 2.18 ms per token). The fifth
  patch undoes that. The rest is a difference between Unsloth's build and the public one.
- With the same tokens for both, the final build is 1.1% slower than Unsloth's (medians of 8: 29.79 and 30.13).
- **Unsloth's build raises the reading batch to 2048 for MoE models.** The public one keeps 512 and reads 10% slower (368 tok/s, one run).
- So the router keeps MoE models on Unsloth's build. On this laptop that is only Qwen4, and only when Citron cannot take it.
- Loading took 17 to 101 s, on every build. See "Slow loading" below.
- The 23.93 is one slow run with the GPU 21% idle. The cause was not found.

## Correct answers

- `test-backend-ops` on the final build: MUL_MAT 3703 of 3703 and MUL_MAT_ID 1780 of 1780, in each of three modes (default, integer path forced, our
  switch off). This covers every format the patches touch.
- Next-word probabilities on a fixed text, compared with the unpatched build reading 4 tokens at a time (mean KL divergence): patched at 4 tokens 0.0009, at 8
  tokens 0.0013. The unpatched build differs from itself by 0.0018 at 512 tokens, so this is ordinary rounding.
- Two code tasks, three times each (temperature 0 and 1.0), repeated on the final build: all 6 programs pass every test.
- The probability check ran before the fifth patch, which cannot affect Muse.

## Good to know

- Switch: `"core": "unsloth"` in the AIMD settings. Also `GGML_VK_DISABLE_IQ_MMVQ=1` returns the five IQ2 and IQ3 formats to the old shaders.
- The first start of each batch size compiles shaders: up to 2 s once per start, about 0.5 s more than unpatched.
- Not tested: desktop smoothness on the patched build, pictures, several chats at once, and Qwen3.5-2B's speed.

## Known bugs on similar AMD chips

**1. Random broken answers, [#31509](https://github.com/ggml-org/llama.cpp/issues/31509), Radeon 680M.** Now and then an integer shader returns one wrong
number and the answer becomes garbage until a restart. The reporters trace it to the shader compiler in Mesa, and their experimental fix is only for
that older chip generation. I found no report of it on an 880M. The comments on Mesa's own bug report could not be read without an account. Tested here with Mesa 26.3.3:

| Test | Result |
|---|---|
| The integer shaders of the final build on Muse's own weights, 9 formats, 4 and 8 tokens, 178,870 runs | Every result identical, bit for bit |
| The settings from the report: 3000-token prompts, Qwen3.5-2B Q4_1, 145 requests | 0 broken. The report had 3 to 35% broken |
| The same with normal settings, 60 requests | 0 broken |

The first request after a start gives slightly different probabilities than its repeats, with the same text. That also happens with integer math off, so it is not this bug.

**2. Corrupted answers, [#27007](https://github.com/ggml-org/llama.cpp/issues/27007), Radeon 890M, the same chip family.** Gemma 4 26B with a drafter gave wrong text every time, in
version b10405. Turning the integer mat-vec shaders off mostly fixed it. The report was closed because nobody answered it, not because it was fixed. The matrix tests
pass here with these shaders forced on, and Muse and Qwen3.5 answer correctly. Gemma 4 is not on this laptop, so that exact case is untested.

If an answer ever turns into garbage: restart the model. If it comes back, `GGML_VK_DISABLE_INTEGER_DOT_PRODUCT=1` avoids both, at the cost of the speed gained here.

## Slow loading

**Cause: the `mmap` loading method runs out of free memory.** The file is read ahead into memory while a copy goes to the GPU, so a 14 GB model briefly needs twice
its size. Once memory is full, the kernel drops what it had read ahead and fetches it again 4 KB at a time, one read per page fault.

| Qwen4-35B, model not cached | Reads | Speed | Ready after |
|---|---|---|---|
| `mmap`, while memory is free | about 120 KB each | 1.2 to 1.9 GB/s | |
| `mmap`, once memory is full | 4 KB each, about 28,000 a second | 0.12 to 0.14 GB/s | 34.1 s. If it starts early, about 100 s |
| `none` | about 125 KB each | 1.5 to 1.8 GB/s | 13.1 and 13.0 s |

Ruled out: the patches (the unpatched and Unsloth's builds do it too), the disk itself (full speed with `none`), its temperature (30 °C, limit 87), disk errors in the kernel log.
In Unsloth's own logs 8 of 9 loads used `none`, so this mostly hit the tests, which repeated a launch with `mmap`.

**Changed the same day:** the router now replaces `mmap` with `none` when the model fits with 3 GiB to spare. The memory test for that, one run each, Unsloth's own launch
options with picture part, and for Muse the drafter. Then a 5,200-token question:

| | Ready after | Lowest available memory | Used after the chat | Highest swap (before) | The router's estimate |
|---|---|---|---|---|---|
| Muse, 32K, `mmap` | 19.6 s | 10.1 GiB | 16.5 GiB | 2.60 (1.85) GiB | |
| Muse, 32K, `none` | 20.2 s | 7.7 GiB | 19.4 GiB | 2.81 (2.51) GiB | 21.3 GiB |
| Muse, 32K, no option | 18.1 s | 7.5 GiB | 19.7 GiB | 2.63 (2.63) GiB | |
| Qwen4, 32K, `mmap` | 25.6 s | 10.9 GiB | 16.1 GiB | 2.74 (2.36) GiB | |
| Qwen4, 32K, `none` | 13.3 s | 10.1 GiB | 16.9 GiB | 2.39 (2.39) GiB | 18.3 GiB |
| Qwen4, 142K, `none` | 13.9 s | 7.6 GiB | 19.5 GiB | 2.71 (2.62) GiB | 21.8 GiB |

"Available" is what Linux can hand out, page cache included. Strictly free memory drops to 0.2 GiB in every mode, because Linux fills the rest with files.
`none` did not load Muse faster, and it takes 3 GiB more there. Unsloth sends no loading option for Muse, so it already runs that way.
