# Strata-3090-Qwen4

**Faster Qwen4-35B-A3B replies on the RTX 3090.** An unofficial fork of [Strata](https://github.com/Niko1221/Strata) v0.2.31 by Niko1221 and its contributors.

This is not an official Strata release. Please report problems with it here, not to the Strata project. For any other card or model, use [the original Strata](https://github.com/Niko1221/Strata).

| | Faster kernels | Strata's regular kernels |
|---|---|---|
| **Cards** | RTX 3090. RTX 3090 Ti: switched on, but not tested | RTX 20, 30, 40 and 50 |
| **Models** | Qwen4-35B-A3B: Unsloth **UD-IQ4_XS**, ISTA-DASLab **GSQ-RCO IQ3_S**, and [17 more files](#more-models) from 1 to 4 bits | Other models Strata runs |

The engine checks the card and the contents of the model file. Both must be on the list, or Strata's regular kernels run.

## Speed

Measured on one RTX 3090 (24 GB, Windows 10, Threadripper 1900X, 96 GB RAM) against the official Strata v0.2.31, in two rounds on the same day. All numbers are tokens per second, except the last line.

| Type of request | UD-IQ4_XS, Strata | This fork | | GSQ-RCO IQ3_S, Strata | This fork | |
|---|---:|---:|---:|---:|---:|---:|
| **All 30 prompts** | 252 | 311 | **+23%** | 244 | 297 | **+22%** |
| Rewriting given text | 472 | 681 | +44% | 416 | 574 | +38% |
| Maths | 359 | 479 | +33% | 347 | 502 | +45% |
| Code | 306 | 404 | +32% | 301 | 416 | +38% |
| Language and translation | 216 | 272 | +26% | 224 | 281 | +25% |
| Structured output, such as JSON | 286 | 359 | +26% | 277 | 365 | +32% |
| Long documents | 218 | 267 | +22% | 200 | 217 | +9% |
| Agent-style tasks | 243 | 296 | +22% | 248 | 314 | +26% |
| Creative writing | 208 | 247 | +19% | 203 | 243 | +20% |
| Chat | 227 | 261 | +15% | 229 | 275 | +20% |
| Wait before a follow-up reply starts | 112 ms | 65 ms | -42% | 125 ms | 88 ms | -30% |

Prompts of 9,000 to 38,000 tokens are read 2 to 4% faster, at about 5,000 tokens per second.

Both sides used the same server, draft model, 1M context limit and settings, except for three wait settings only this fork has. So this is not a comparison with a default Strata install, which drafts differently.

## Quality

The faster kernels round slightly differently, so replies are **not word-for-word the same** as the original's. These tests compare how many answers are right:

| Right answers | UD-IQ4_XS, Strata | This fork | GSQ-RCO IQ3_S, Strata | This fork |
|---|---:|---:|---:|---:|
| Coding: 30 Python tasks, the code is run against tests | 29 | 28 | 29 | 29 |
| Step by step: 30 reasoning problems, thinking on | 30 | 30 | 30 | 30 |
| Structured data: 320 texts to JSON, thinking off | 319 | 320 | 248 | 247 |
| Short maths problems: 240 | 240 | 239 | 240 | 240 |

**For JSON, use UD-IQ4_XS.** With thinking off, GSQ-RCO IQ3_S often starts its reply with an empty `[]`, on the original too.

When 20 long chats were used in turns, all 100 checks of their details were right on both.

Some names come out wrong now and then, on the original too. 240 questions about the authors of well-known books, asked four times each, gave 956 correct answers of 960 on the original and 960 on this fork, with each of the two main models. With UD-Q4_K_XL it was 956 and 952.

With the RTX 4060 the faster kernels stayed off and six test replies matched the original exactly, with `--deterministic` and the same number of experts on the card.

## Set it up (Windows)

Everything runs from one folder. The original Strata is not needed, and if you have it, this does not touch it.

You need an RTX 3090 with nothing else using its memory, NVIDIA driver 580.65 or newer, and about 60 GB of free disk space for one model. About 20 GB of that can be freed after setup.

**1. Download this fork** from its [Releases page](https://github.com/ScottCerberus/Strata-3090-Qwen4/releases) and extract it where you want to keep it.

**2. Download the model files** from huggingface.co into the `models` folder inside it. They are not included here. Choose one model and take both its files (the two here are the most tested; there are [17 more](#more-models)):

| Model | File 1 | File 2 |
|---|---|---|
| **Unsloth UD-IQ4_XS** | [Part 1](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/85a51187d937d87d799be9a10fa30732ee31432c/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf) (20.5 GB) | [Part 2](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/85a51187d937d87d799be9a10fa30732ee31432c/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf) (11.5 GB) |
| **ISTA-DASLab GSQ-RCO IQ3_S** | [Part 1](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/resolve/57c1c9fe6aeb68330d48cbe970f17e514896ba88/Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf) (16.6 GB) | [Part 2](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/85a51187d937d87d799be9a10fa30732ee31432c/UD-Q6_K_XL/Qwen4-35B-A3B-UD-Q6_K_XL-00002-of-00002.gguf) (21.8 GB), from Unsloth |

Then add the **draft model (required, the same for every model)**: [model.safetensors](https://huggingface.co/incoai/Qwen4-35B-A3B-DFlash2/resolve/c5a9152602aa9af9165e518f1df3aa09688217fe/model.safetensors) (0.8 GB) and [config.json](https://huggingface.co/incoai/Qwen4-35B-A3B-DFlash2/resolve/c5a9152602aa9af9165e518f1df3aa09688217fe/config.json).

**To read pictures (vision, optional)**, also add [mmproj-BF16.gguf](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/85a51187d937d87d799be9a10fa30732ee31432c/mmproj-BF16.gguf) (0.9 GB).

**3. Run `setup.bat`.** It checks the files and prepares them for the engine, which takes a few minutes. It downloads nothing. At the end it lists the downloads you can delete.

**4. Run `start.bat`.** It should say `streaming kernels on` and then give the address, `http://127.0.0.1:8080`. Open that in a browser to chat, or use it in any program that takes an OpenAI-compatible address (`http://127.0.0.1:8080/v1`).

Stop it with `stop.bat`. To remove it all, stop it and delete the folder.

Already have the files in another folder? Use `setup.bat "D:\My models"`. They are left where they are, so keep them there.

### Options of `start.bat`

| Option | What it does |
|---|---|
| `-Model unsloth` | Chooses the model when several are set up: `unsloth`, `daslab` or a name from [More models](#more-models). Otherwise the last one is used |
| `-Context 1048576` | Allows chats up to this many tokens (default 131072, the most 1048576) |
| `-Pictures cpu` or `-Pictures gpu` | Reads pictures, if the picture file was there at setup. `gpu` reads them faster but leaves less room for the model |
| `-Port 8080` | Uses another port |
| `-Lan -ApiKey "your-key"` | Lets other PCs on your network use it, with this key |

Thinking is off unless you turn it on in the chat settings or the request.

## More models

These work the same way: put both files in the `models` folder and run `setup.bat`. With several downloads in the folder, `setup.bat -Model NAME` prepares one of them. All Unsloth files here share the same part 2, so one copy is enough.

| Model | File 1 | File 2 | Name | Strata, tok/s | This fork, tok/s | | Of 240 math problems |
|---|---|---|---|---:|---:|---:|---|
| Unsloth UD-IQ1_S | [Part 1](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/3260a77d6f04ad2a5b227b1915b6a1d148140fad/UD-IQ1_S/Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf) (9.8 GB) | [Part 2](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/3260a77d6f04ad2a5b227b1915b6a1d148140fad/UD-IQ1_S/Qwen4-35B-A3B-UD-IQ1_S-00002-of-00002.gguf) | `ud-iq1_s` | 270 | 322 | +19% | 237 |
| Unsloth UD-IQ1_M | [Part 1](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/3260a77d6f04ad2a5b227b1915b6a1d148140fad/UD-IQ1_M/Qwen4-35B-A3B-UD-IQ1_M-00001-of-00002.gguf) (10.8 GB) | [Part 2](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/3260a77d6f04ad2a5b227b1915b6a1d148140fad/UD-IQ1_M/Qwen4-35B-A3B-UD-IQ1_M-00002-of-00002.gguf) | `ud-iq1_m` | 263 | 318 | +21% | short check |
| Unsloth UD-IQ2_XXS | [Part 1](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/3260a77d6f04ad2a5b227b1915b6a1d148140fad/UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf) (11.9 GB) | [Part 2](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/3260a77d6f04ad2a5b227b1915b6a1d148140fad/UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00002-of-00002.gguf) | `ud-iq2_xxs` | 261 | 309 | +18% | short check |
| Unsloth UD-IQ2_XS | [Part 1](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/3260a77d6f04ad2a5b227b1915b6a1d148140fad/UD-IQ2_XS/Qwen4-35B-A3B-UD-IQ2_XS-00001-of-00002.gguf) (13.0 GB) | [Part 2](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/3260a77d6f04ad2a5b227b1915b6a1d148140fad/UD-IQ2_XS/Qwen4-35B-A3B-UD-IQ2_XS-00002-of-00002.gguf) | `ud-iq2_xs` | 254 | 309 | +22% | short check |
| Unsloth UD-IQ2_S | [Part 1](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/3260a77d6f04ad2a5b227b1915b6a1d148140fad/UD-IQ2_S/Qwen4-35B-A3B-UD-IQ2_S-00001-of-00002.gguf) (14.0 GB) | [Part 2](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/3260a77d6f04ad2a5b227b1915b6a1d148140fad/UD-IQ2_S/Qwen4-35B-A3B-UD-IQ2_S-00002-of-00002.gguf) | `ud-iq2_s` | 258 | 305 | +18% | short check |
| Unsloth UD-IQ2_M | [Part 1](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/3260a77d6f04ad2a5b227b1915b6a1d148140fad/UD-IQ2_M/Qwen4-35B-A3B-UD-IQ2_M-00001-of-00002.gguf) (15.1 GB) | [Part 2](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/3260a77d6f04ad2a5b227b1915b6a1d148140fad/UD-IQ2_M/Qwen4-35B-A3B-UD-IQ2_M-00002-of-00002.gguf) | `ud-iq2_m` | 256 | 300 | +17% | short check |
| Unsloth UD-Q2_K_XL | [Part 1](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/3260a77d6f04ad2a5b227b1915b6a1d148140fad/UD-Q2_K_XL/Qwen4-35B-A3B-UD-Q2_K_XL-00001-of-00002.gguf) (16.2 GB) | [Part 2](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/3260a77d6f04ad2a5b227b1915b6a1d148140fad/UD-Q2_K_XL/Qwen4-35B-A3B-UD-Q2_K_XL-00002-of-00002.gguf) | `ud-q2_k_xl` | 247 | 290 | +17% | 240 |
| Unsloth UD-IQ3_XXS | [Part 1](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/3260a77d6f04ad2a5b227b1915b6a1d148140fad/UD-IQ3_XXS/Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf) (17.2 GB) | [Part 2](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/3260a77d6f04ad2a5b227b1915b6a1d148140fad/UD-IQ3_XXS/Qwen4-35B-A3B-UD-IQ3_XXS-00002-of-00002.gguf) | `ud-iq3_xxs` | 240 | 290 | +21% | short check |
| Unsloth UD-IQ3_S | [Part 1](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/3260a77d6f04ad2a5b227b1915b6a1d148140fad/UD-IQ3_S/Qwen4-35B-A3B-UD-IQ3_S-00001-of-00002.gguf) (18.3 GB) | [Part 2](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/3260a77d6f04ad2a5b227b1915b6a1d148140fad/UD-IQ3_S/Qwen4-35B-A3B-UD-IQ3_S-00002-of-00002.gguf) | `ud-iq3_s` | 251 | 296 | +18% | short check |
| Unsloth UD-Q3_K_XL | [Part 1](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/3260a77d6f04ad2a5b227b1915b6a1d148140fad/UD-Q3_K_XL/Qwen4-35B-A3B-UD-Q3_K_XL-00001-of-00002.gguf) (19.4 GB) | [Part 2](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/3260a77d6f04ad2a5b227b1915b6a1d148140fad/UD-Q3_K_XL/Qwen4-35B-A3B-UD-Q3_K_XL-00002-of-00002.gguf) | `ud-q3_k_xl` | 242 | 300 | +24% | 239 |
| Unsloth UD-IQ4_NL | [Part 1](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/3260a77d6f04ad2a5b227b1915b6a1d148140fad/UD-IQ4_NL/Qwen4-35B-A3B-UD-IQ4_NL-00001-of-00002.gguf) (21.6 GB) | [Part 2](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/3260a77d6f04ad2a5b227b1915b6a1d148140fad/UD-IQ4_NL/Qwen4-35B-A3B-UD-IQ4_NL-00002-of-00002.gguf) | `ud-iq4_nl` | 235 | 278 | +18% | 237 |
| Unsloth UD-Q4_K_S | [Part 1](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/3260a77d6f04ad2a5b227b1915b6a1d148140fad/UD-Q4_K_S/Qwen4-35B-A3B-UD-Q4_K_S-00001-of-00002.gguf) (22.7 GB) | [Part 2](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/3260a77d6f04ad2a5b227b1915b6a1d148140fad/UD-Q4_K_S/Qwen4-35B-A3B-UD-Q4_K_S-00002-of-00002.gguf) | `ud-q4_k_s` | 233 | 281 | +21% | short check |
| Unsloth UD-Q4_K_M | [Part 1](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/3260a77d6f04ad2a5b227b1915b6a1d148140fad/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf) (23.7 GB) | [Part 2](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/3260a77d6f04ad2a5b227b1915b6a1d148140fad/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf) | `ud-q4_k_m` | 225 | 257 | +14% | short check |
| Unsloth UD-Q4_K_XL | [Part 1](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/3260a77d6f04ad2a5b227b1915b6a1d148140fad/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf) (24.7 GB) | [Part 2](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/3260a77d6f04ad2a5b227b1915b6a1d148140fad/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf) | `ud-q4_k_xl` | 217 | 257 | +18% | 239 |
| ISTA-DASLab GSQ-RCO IQ2_S | [Part 1](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/resolve/5ad37d0645bfce69cab202c1077fad1243e25bed/Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf) (13.4 GB) | Part 2 of GSQ-RCO IQ3_S above | `gsq-iq2_s` | 265 | 313 | +18% | 240 |
| ISTA-DASLab GSQ-RCO Q2_K_XL | [Part 1](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/resolve/5ad37d0645bfce69cab202c1077fad1243e25bed/Qwen4-35B-A3B-GSQ-RCO-Q2_K_XL-00001-of-00002.gguf) (14.5 GB) | Part 2 of GSQ-RCO IQ3_S above | `gsq-q2_k_xl` | 254 | 309 | +22% | 240 |
| ISTA-DASLab GSQ-RCO IQ3_XXS | [Part 1](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/resolve/5ad37d0645bfce69cab202c1077fad1243e25bed/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf) (15.5 GB) | Part 2 of GSQ-RCO IQ3_S above | `gsq-iq3_xxs` | 249 | 303 | +22% | short check |

The speeds are for the same 30 prompts, with the v0.2.30 engine, which v0.2.31 still uses on NVIDIA cards. The original's are the average of two runs, this fork's are one run, except GSQ-RCO Q2_K_XL with two. The last column is how many this fork answered correctly; the original had 239 with GSQ-RCO Q2_K_XL and 236 with UD-IQ1_S, and was not asked with the others. "Short check" means 12 easy questions and one fact found in a long text, all correct. UD-IQ4_NL, UD-Q4_K_S, UD-Q4_K_M and UD-Q4_K_XL do not fit on the card completely, so a few experts stay in regular RAM.

## Known limits

- **Very long chats are slower.** A chat's memory grows on the card and moves parts of the model to regular RAM. With UD-IQ4_XS about 94% of the experts were on the card at 107,000 tokens, 82% at 318,000 and 55% at 750,000. The original does this too. Near 750,000 tokens this fork may be slower than the original: in one pair of similar replies it was about 18% slower.
- **Slightly less room for the model on other cards.** The larger program took the space of about 2% of the cached experts on an RTX 4060, and 0.2% with UD-Q4_K_XL on the RTX 3090.
- **Not tested:** RTX 3090 Ti, RTX 20, RTX 50, Linux, and Strata's own `.strata` models.
- **No desktop app and no updates.** `strata update` is left out, because it would install the official version over this one.

## What was changed

- Tensor Core kernels for this model's attention and shared-expert projections, the experts' output step, the hyper-connection read, BF16 reads and the recurrent step, for windows of 2 to 8 tokens
- Shorter waits: saving a chat while idle, a merged first step, narrower prompt reads and a single restore
- A better order of work in one step of prompt reading, by nentor ([Strata PR 8778](https://github.com/Niko1221/Strata/pull/8778))
- A faster reset of the lookup table, for every card and model
- A fix for building with CUDA 13.4 on Windows

`STRATA_TUNED_MODEL=0` or `STRATA_TUNED_CARD=0` turns the faster kernels off. `=1` tries them on another model, or on another RTX 30 card.

## Build it yourself

Set the environment variable `SHAPE=q4_lite`, build the engine with Strata's own script, `python tools/packaging/build_cuda_windows.py cuda13`, then put the folder together with [`rtx3090/make_release.py`](rtx3090/make_release.py). The original project's README is [README-STRATA.md](README-STRATA.md).

## Licence and credits

MIT, like Strata: see [LICENSE](LICENSE). Strata is by Niko1221 and the Strata contributors. The prompt-reading change is by nentor. Qwen4-35B-A3B is by Qwen, the model files by Unsloth and ISTA-DASLab, and the draft model by Inco AI, based on RadixArk's. The models are not included here. NVIDIA's libraries in the download are covered by NVIDIA's own licence, in `notices`.
