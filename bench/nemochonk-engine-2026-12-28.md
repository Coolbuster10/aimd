# An engine made for NemoChonk, 28 December 2026

NemoChonk Nano 95B GSQ-RCO IQ2_XXS, context 65,536, balanced profile, charger in. Both started through AIMD's router, a new server each, greedy.
**One run each**, because testing time was limited. Earlier llama.cpp runs of the same prompts gave 22.1 to 22.5 tok/s for code.

| | llama.cpp (2 expert layers on the CPU) | The engine | |
|---|---|---|---|
| Writing, code (240 tokens) | 23.06 tok/s | 28.82 tok/s | +25% |
| Writing, after a 2,957-token text | 20.17 tok/s | 28.61 tok/s | +42% |
| Reading 2,957 tokens | 177 tok/s | 277 tok/s | +56% |
| Reading 11,094 tokens | not measured | 260 tok/s | |
| Longest pause while writing | 57 ms | 39 ms | |
| Loading | 43 s | 28 s | |
| Lowest available memory | 2.8 GiB, and 2 layers can be dropped | 1.9 GiB | |

## Is it correct?

- Single layers, given llama.cpp's own input, change it by the same amount within 0.2 to 1.2% (8-bit rounding). One token at a time and in batches.
- Sparse attention at positions up to 2,399: error 0.2 to 0.6%, and 2,047 or 2,048 of the 2,048 positions it reads are the same.
- The first 48 greedy tokens of a test answer are the same as llama.cpp's.
- A fact hidden in an 11,000-token prompt was found. Tool calls, a side question between two turns and a cancelled answer worked.

## Tried for prompts

Batches of 512 tokens read at 333 tok/s and batches of 256 at 302, but 512 needs 112 MiB more. Memory decides whether the engine can start, so it uses 256.

## Not tested

A context filled to 64K, long use inside Unsloth, and n-gram drafting, which the engine does not have. With drafting, llama.cpp edited files at 29.5 to 30.6 tok/s
in earlier tests, so for that the engine is about as fast or slightly slower. Photos do not work with it.

## Less memory, so that Unsloth's window can stay open

Later the same day, in the **performance** profile, so these speeds are not comparable with the table above. Unsloth's window was open, with a new chat and no messages.

What had to be available before, in MiB, and now:

| | Before | Now |
|---|---|---|
| Weights | 25,195 | 25,195 |
| Context of 64K | 640 | 640 |
| State, tables and work buffers | 167 | 118 |
| Rounding | 38 | 47 |
| The program, and what the kernel needs while it loads | 512 | 620 |
| Safety margin | 1,792 | 1,152 |
| Together | 28,344 | 27,772 |

- The old allowance for the program was too small: loading took 660 MiB more than the GPU buffers, so 1.75 GiB did not really stay free.
- The embedding table (1.5 GiB) was already read from the file only, and the weights already went straight into the GPU's memory.
- Work buffers that are never used together share a place, the tokenizer no longer opens the GPU, and the loading buffer is 8 MiB instead of 32.
- Started through the router with Unsloth's window open: 64K, lowest available memory 1,861 MiB, 27.9 tok/s for a short answer.
- Old and new engine, one run each: reading 278.3 and 278.0 tok/s, writing 28.6 and 28.5 after the text, 29.1 and 28.5 for code. Longest pause 40 and 135 ms.
- Same checks against llama.cpp as above: the same errors within rounding, and 48 of 48 greedy tokens.
- Memory taken away while it wrote: it was stopped 2.2 s after falling below 1 GiB, the lowest was 920 MiB, and a program that ran meanwhile never waited longer than 2 ms.

**Not tested:** a long chat already shown in the window, which can take more than 1 GiB more, and a browser open beside it. The router then takes a smaller context or llama.cpp.

### In the real app

The owner's test at 18:00, with Unsloth's window and a browser open, did **not** run on the engine. 31 MiB of graphics memory were missing for 32K, and llama.cpp ran
with 2 expert layers on the CPU: reading 4,962 and 6,170 tokens at 151 and 146 tok/s, writing at 17.7 to 19.5 tok/s. All answers were complete. A minute after the last one
memory fell below 1 GiB and the model was stopped. Unsloth started it again by itself, when 0.93 GiB of memory was missing for the engine.
The size in the rule was rounded up by 47 MiB. It is exact now, which would have been enough for the first load, but not for the second. That is calculated, not tested.

## Smaller, and drafting repeated text

Performance profile, no Unsloth window, one model at a time. Engine `257a841` before, `80e7c1b` after, both with 64K of context.

| | before | after |
|---|---|---|
| On the GPU | 25,953 MiB | 25,643, with drafting 25,684 |
| Taken at most while loading | 27,447 MiB (1 load) | 25,808, 25,816, 25,865 |
| Memory the start rule asks for | 27.1 GiB | 26.5 GiB |
| Loading | about 21 to 24 s | 16 to 18 s |
| Reading 795 / 11,080 tokens | 248 / 269 tok/s | 247, 254 / 269 tok/s |
| Writing, chat, without drafting | 28.80 tok/s | 28.84, 29.16 tok/s |
| Rewriting an 84-line file | 29.15 tok/s | 53.99, 54.77 tok/s (off: 29.04, 29.20) |
| Chat with drafting | | 28.58, 29.43 tok/s |

Versions between the two took 25,921 to 27,150 MiB at most: the hump while loading was different each time.

- **Context in 8 bits** instead of 16 (640 to 330 MiB). 48 of 48 tokens are llama.cpp's, the hidden fact in 11,080 tokens is found, and attention chooses 2046 to
  2047 of the same 2048 positions. The answers are not the same bits as before.
- **Loading past the page cache.** Freed pages wait in a list of each CPU core and Linux does not count them as available: up to 1.0 GiB while loading.
- **Unmapping the weights** from the CPU after loading saves 52 MiB of page tables.
- **Drafting:** results and recurrent state after a check are the same bits as one token at a time (64 tokens in checks of 2 to 8, with wrong tokens, at 40 and 2,600 tokens of
  context). Checking 8 tokens takes 117 ms, one 34 ms. The longest pause while editing is 107 to 113 ms instead of 70.
- **Why not less:** weights 25,195 MiB, context 330 and the 1,152 MiB that must stay free are 26.05 GiB together, before the program itself.

**Rarely used experts** (counted over 4,000 tokens of code, 1,126 of an agent's work and 4,000 of English). The 14,336 experts take 23,076 MiB. Never chosen: 1,340 MiB.
Together 0.1% of the choices: 2,911 MiB, 1%: 5,740 MiB. For one text alone 3,415 to 4,930 MiB are never chosen, but other ones each time. If the 550 MiB used least in two of
the texts stayed on the SSD, the third would need one 0.3 to 1.5 times per token. Estimated speed, if a token is repeated once its expert was read: 16 to 23 tok/s instead of
29 with 550 MiB, 14 to 17 with 1,340 MiB. Not built.

**Unsloth's window** on its start screen: 244 MiB of graphics memory (two starts), 115 with `WEBKIT_SKIA_ENABLE_CPU_RENDERING=1`, 180 with `WEBKIT_DISABLE_COMPOSITING_MODE=1`.
WebKit paints pages into tiles in graphics memory. A long chat was seen to take 814 MiB and once 1.8 GiB. The setting was not measured with a long chat.

**Muse on Citri with 3 drafted tokens** (one run each, 256 tokens, same profile): code 13.76 tok/s, agent 12.72, English 12.19. llama.cpp with the same drafter: 20.21, 19.30, 16.08.
It stays on llama.cpp.
