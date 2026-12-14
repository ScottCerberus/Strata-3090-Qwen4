# Strata-3090-Qwen4

**Faster Qwen4-35B-A3B replies on the RTX 3090.** An unofficial fork of [Strata](https://github.com/Niko1221/Strata) v0.2.30 by Niko1221 and its contributors.

This is not an official Strata release. Please report problems with it here, not to the Strata project. For any other card or model, use [the original Strata](https://github.com/Niko1221/Strata).

| | Faster kernels | Strata's regular kernels |
|---|---|---|
| **Cards** | RTX 3090. RTX 3090 Ti: switched on, but not tested | RTX 20, 30, 40 and 50 |
| **Models** | Unsloth **UD-IQ4_XS**, ISTA-DASLab **GSQ-RCO IQ3_S** | Other models Strata runs |

The engine checks the card and the contents of the model file. Both must be on the list, or Strata's regular kernels run.

## Speed

Measured on one RTX 3090 (24 GB, Windows 10, Threadripper 1900X, 96 GB RAM) against the official v0.2.30 engine. Average of two rounds on the same day.

| Replies, tokens per second | Strata v0.2.30 | This fork | |
|---|---:|---:|---:|
| **UD-IQ4_XS**, 30 prompts of 8 kinds | 255 | 310 | **+21%** |
| **GSQ-RCO IQ3_S**, 30 prompts of 8 kinds | 240 | 305 | **+27%** |
| UD-IQ4_XS, rewriting given text | 472 | 687 | +45% |
| GSQ-RCO IQ3_S, rewriting given text | 410 | 593 | +45% |

| Wait before the reply starts | Strata v0.2.30 | This fork |
|---|---:|---:|
| UD-IQ4_XS, follow-up message | 111 ms | 66 ms |
| GSQ-RCO IQ3_S, follow-up message | 125 ms | 77 ms |

Both sides used the same server, draft model, 1M context limit and settings, except for three wait settings only this fork has. So this is not a comparison with a default Strata install, which drafts differently.

## Quality

The faster kernels round slightly differently, so replies are **not word-for-word the same** as the original's. On 240 short math problems, the original answered 240 correctly and this fork 239, with each model. When 20 long chats were used in turns, all 100 checks of their details were right on both.

With the RTX 4060, and with UD-Q4_K_XL on the RTX 3090, the faster kernels stayed off and six test replies matched the original exactly. Those runs used `--deterministic`, and on the 4060 also the same number of experts on the card.

## Set it up (Windows)

Everything runs from one folder. The original Strata is not needed, and if you have it, this does not touch it.

You need an RTX 3090 with nothing else using its memory, NVIDIA driver 580.65 or newer, and about 60 GB of free disk space for one model. About 20 GB of that can be freed after setup.

**1. Download this fork** from its [Releases page](https://github.com/ScottCerberus/Strata-3090-Qwen4/releases) and extract it where you want to keep it.

**2. Download the model files** from huggingface.co into the `models` folder inside it. They are not included here. Choose one model and take both its files:

| Model | File 1 | File 2 |
|---|---|---|
| **Unsloth UD-IQ4_XS** | [Part 1](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/85a51187d937d87d799be9a10fa30732ee31432c/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf) (20.5 GB) | [Part 2](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/85a51187d937d87d799be9a10fa30732ee31432c/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf) (11.5 GB) |
| **ISTA-DASLab GSQ-RCO IQ3_S** | [Part 1](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/resolve/57c1c9fe6aeb68330d48cbe970f17e514896ba88/Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf) (16.6 GB) | [Part 2](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/85a51187d937d87d799be9a10fa30732ee31432c/UD-Q6_K_XL/Qwen4-35B-A3B-UD-Q6_K_XL-00002-of-00002.gguf) (21.8 GB), from Unsloth |

Then add the **draft model (required, the same for both)**: [model.safetensors](https://huggingface.co/incoai/Qwen4-35B-A3B-DFlash2/resolve/c5a9152602aa9af9165e518f1df3aa09688217fe/model.safetensors) (0.8 GB) and [config.json](https://huggingface.co/incoai/Qwen4-35B-A3B-DFlash2/resolve/c5a9152602aa9af9165e518f1df3aa09688217fe/config.json).

**To read pictures (vision, optional)**, also add [mmproj-BF16.gguf](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/85a51187d937d87d799be9a10fa30732ee31432c/mmproj-BF16.gguf) (0.9 GB).

**3. Run `setup.bat`.** It checks the files and prepares them for the engine, which takes a few minutes. It downloads nothing. At the end it lists the downloads you can delete.

**4. Run `start.bat`.** It should say `streaming kernels on` and then give the address, `http://127.0.0.1:8080`. Open that in a browser to chat, or use it in any program that takes an OpenAI-compatible address (`http://127.0.0.1:8080/v1`).

Stop it with `stop.bat`. To remove it all, stop it and delete the folder.

Already have the files in another folder? Use `setup.bat "D:\My models"`. They are left where they are, so keep them there.

### Options of `start.bat`

| Option | What it does |
|---|---|
| `-Model unsloth` or `-Model daslab` | Chooses the model when both are set up. Otherwise the last one is used |
| `-Context 1048576` | Allows chats up to this many tokens (default 131072, the most 1048576) |
| `-Pictures cpu` or `-Pictures gpu` | Reads pictures, if the picture file was there at setup. `gpu` reads them faster but leaves less room for the model |
| `-Port 8080` | Uses another port |
| `-Lan -ApiKey "your-key"` | Lets other PCs on your network use it, with this key |

Thinking is off unless you turn it on in the chat settings or the request.

## Known limits

- **Very long chats are slower.** A chat's memory grows on the card and moves parts of the model to regular RAM. With UD-IQ4_XS about 94% of the experts were on the card at 107,000 tokens, 82% at 318,000 and 55% at 750,000. The original does this too. Near 750,000 tokens this fork may be slower than the original: in one pair of similar replies it was about 18% slower.
- **Slightly less room for the model on other cards.** The larger program took the space of about 2% of the cached experts on an RTX 4060, and 0.2% with UD-Q4_K_XL on the RTX 3090.
- **Not tested:** RTX 3090 Ti, RTX 20, RTX 50, Linux, and Strata's own `.strata` models.
- **No desktop app and no updates.** `strata update` is left out, because it would install the official version over this one.

## What was changed

- Tensor Core kernels for this model's attention and shared-expert projections, the experts' output step, the hyper-connection read, BF16 reads and the recurrent step, for windows of 2 to 8 tokens
- Shorter waits: saving a chat while idle, a merged first step, narrower prompt reads and a single restore
- A faster reset of the lookup table, for every card and model
- A fix for building with CUDA 13.4 on Windows

`STRATA_TUNED_MODEL=0` or `STRATA_TUNED_CARD=0` turns the faster kernels off. `=1` tries them on another model, or on another RTX 30 card.

## Build it yourself

Set the environment variable `SHAPE=q4_lite`, build the engine with Strata's own script, `python tools/packaging/build_cuda_windows.py cuda13`, then put the folder together with [`rtx3090/make_release.py`](rtx3090/make_release.py). The original project's README is [README-STRATA.md](README-STRATA.md).

## Licence and credits

MIT, like Strata: see [LICENSE](LICENSE). Strata is by Niko1221 and the Strata contributors. Qwen4-35B-A3B is by Qwen, the model files by Unsloth and ISTA-DASLab, and the draft model by Inco AI, based on RadixArk's. The models are not included here. NVIDIA's libraries in the download are covered by NVIDIA's own licence, in `notices`.
