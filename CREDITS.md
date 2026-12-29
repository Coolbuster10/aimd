# Credits

AIMD runs or builds these, which stay under their own licences:

| Project | Author | Licence | Role |
|---|---|---|---|
| [llama.cpp](https://github.com/ggml-org/llama.cpp) | Georgi Gerganov and contributors | MIT | Runs every GGUF model |
| [Unsloth's llama.cpp build](https://github.com/unslothai/llama.cpp) | Unsloth AI and contributors | MIT, with AGPL-3.0 parts | Started where Unsloth installed it. Nothing is copied from it |
| [Citri, formerly Citron](https://github.com/kazuho/citri) | Kazuho Oku | MIT | The Qwen4 engine |
| [Radeon 880M port of Citron](https://github.com/Coolbuster10/citron/tree/aimd) | Kazuho Oku, lhl, rekaXua and contributors; port by Coolbuster10 | MIT | The Qwen4 engine that AIMD builds |
| [Citri for Muse Glimmer 1.5](https://github.com/kazuho/citri-museglimmer15-rx7900xtx) | Kazuho Oku, qkkk8402, unimo-chan and contributors | MIT | [A fork](https://github.com/Coolbuster10/citri-museglimmer15-rx7900xtx/tree/nemochonk) adds the NemoChonk engine, [another](https://github.com/Coolbuster10/citri/tree/aimd) adapts its server |
| [llama.cpp for Citron](https://github.com/kazuho/llama.cpp) | Kazuho Oku, on llama.cpp | MIT | Part of both engines |
| [Rake](https://github.com/ruby/rake), [WEBrick](https://github.com/ruby/webrick), [Puma](https://github.com/puma/puma), [Rack](https://github.com/rack/rack), [nio4r](https://github.com/socketry/nio4r), [base64](https://github.com/ruby/base64) | Their authors | MIT, BSD | Ruby gems, downloaded when an engine is built |

`aimd drafter` downloads [DBlaze-FT](https://huggingface.co/nxtlvltech/DBlaze-FT-Qwen4-35B-A3B) by nxtlvltech, Apache-2.0, a retrained version of [RadixArk's drafter](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2), Apache-2.0. Its licence and notice are kept beside the converted file. The README and the doctor point to [ruby-build](https://github.com/rbenv/ruby-build) (MIT) for Ruby.

The models are not part of AIMD and have their own licences. The GSQ-RCO versions are by ISTA-DASLab.

The Qwen4 port and the NemoChonk engine only write tool calls that fit the tool's schema. The idea is llama.cpp's, the code is ours.

[Unsloth Studio](https://github.com/unslothai/unsloth) is AGPL-3.0. AIMD works beside it and copies none of its code.

Code in `patches/`, all changes to MIT-licensed llama.cpp files, on top of the `ggml-org/llama.cpp` commit named in `patches/base` (b13710):

| Patch | Author | Source |
|---|---|---|
| 0001 | Mustafa Camurcu | [#33488](https://github.com/ggml-org/llama.cpp/pull/33488), `ff405928ba0853718f1f129b58da70dfce5d40f4` |
| 0002, 0003 | Kamil Skowron | [#34121](https://github.com/ggml-org/llama.cpp/pull/34121), `35e425354dd5036be8c777d79f96299c62f6b8b3` and `af3189ffb25229ed01beac3e62743c5d00261239` |
| 0004, 0005 | Coolbuster10 | AIMD |

When code is reused, add the source commit here and in the commit message.
