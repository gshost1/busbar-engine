# Busbar

Busbar runs DeepSeek-V4.1-Flash-1214 (a 699 GB download) on one 96 GB GPU and a normal amount of server RAM. It serves one long chat over an OpenAI-compatible API.

At a 210,000-token context it writes about **113 tokens a second** on one RTX PRO 6000.

There are two engines here:

| Engine | Where | Use it when |
|---|---|---|
| **Hybrid** (GPU + CPU) | [`blood/colab/hybrid/`](blood/colab/hybrid/) | You have one 96 GB NVIDIA GPU. This is the fast one. |
| **CPU only** | [`blood/engine/`](blood/engine/) | You have a big AMD server and no GPU. Written from scratch in [Blood](https://github.com/anomalyco/blood). |

Both sit behind the same API server, [`blood/serve/`](blood/serve/).

## Set it up with a coding agent

Open Claude Code, Codex, Gemini CLI or Cursor on the GPU machine and paste:

```text
Set up Busbar on this machine. Clone https://github.com/gshost1/busbar-engine and read its README.md. First compare this machine with "What you need": GPU model and free memory (nvidia-smi), RAM (free -g), /dev/shm and free space on the fastest local NVMe drive (df -h), gcc and Python. If something is too small, stop and tell me what and by how much. Otherwise tell me which folder you will use for DATA and ask me before the 699 GB download. Then follow the Quickstart in order. Run steps 2, 3 and 4 in the background with log files, and wait for step 2 to finish and for the holder to print "ready" before you go on. Then wait until http://127.0.0.1:8000/health answers with status 200 and test the API with the curl command. At the end give me the base URL, the path of the key file and how to stop everything. Never print the key, and keep the server on 127.0.0.1.
```

## What you need (hybrid engine)

| | Needed | Notes |
|---|---|---|
| GPU | NVIDIA with 96 GB | Only the RTX PRO 6000 Blackwell has been tried. |
| RAM | 176 GiB | The smallest machine we ran on. 145 GiB were in use while serving, about 160 GiB at the peak of a 200K prompt. |
| Disk | 213 GB free, local NVMe | A slow disk works, but the first read of a long prompt takes minutes. |
| `/dev/shm` | 20 GB free | Long prompts borrow up to 17 GB of it. In Docker, set `--shm-size=20g`. |
| CPU | x86-64 with AVX2 | AVX-512 VNNI is faster. We used 23 and 24 cores. |
| Software | Linux, `gcc`, Python 3.12 or 3.13, PyTorch 2.14.1 with CUDA 13.0 | |

Machines we ran it on:

| Machine | RAM | Disk | Result |
|---|---|---|---|
| Hugging Face Jobs `rtx-pro-6000`, $2.75 an hour | 256 GB | Fast local NVMe | All speeds in the first table below |
| Google Colab G4 | 176 GiB | Slow network disk | Same decode kernels, but a new 200K prompt takes about 9 minutes |
| Your own Linux box | 176 GiB or more | NVMe | Should work. We have not tried one. |

## Quickstart

Run everything from the root of this repo. Put `DATA` on your fastest disk.

**1. Install**

```bash
python3.12 -m venv .venv && . .venv/bin/activate
pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu130
pip install numpy==2.4.6 regex==2025.11.3
pip install -r blood/serve/requirements.txt
export DATA=/path/to/nvme/busbar && mkdir -p "$DATA"
```

**2. Fetch the Engram table.** Downloads 393 GB and writes a 203 GB file. It took 35 to 37 minutes on Colab. If it stops, run it again and it continues.

```bash
python -m blood.colab.stage engram --engram-dir "$DATA/engram" --engram-workers 16
```

**3. Load the weights.** Streams 306 GB into RAM and GPU memory, nothing to disk. It took 11 to 13 minutes on Colab. Leave it running; it is ready when it prints `ready`.

```bash
python -m blood.colab.hybrid.hold --path "$DATA/holder" --engram-dir "$DATA/engram"
```

**4. Start the API** in a second terminal, with the same venv and `DATA`. It takes about a minute, and downloads the 8.3 GB draft model each time.

```bash
python -m blood.serve download
python -m blood.serve keygen "$DATA/api.key"
python -m blood.serve serve --key-file "$DATA/api.key" --port 8000 \
  --context-window 131072 \
  --hybrid-holder "$DATA/holder" \
  --hybrid-arg=--context --hybrid-arg=131072
```

**5. Try it**

```bash
printf 'Authorization: Bearer %s' "$(cat "$DATA/api.key")" |
curl http://127.0.0.1:8000/v1/chat/completions -H @- \
  -H "Content-Type: application/json" \
  -d '{"model": "deepseek-v4.1-flash-1214", "messages": [{"role": "user", "content": "Write a haiku about RAM."}]}'
```

```python
import os
from openai import OpenAI   # pip install openai

key = open(os.environ["DATA"] + "/api.key").read().strip()
client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key=key)
stream = client.chat.completions.create(
    model="deepseek-v4.1-flash-1214",
    messages=[{"role": "user", "content": "Write a haiku about RAM."}],
    stream=True,
)
for chunk in stream:
    if chunk.choices:
        print(chunk.choices[0].delta.content or "", end="", flush=True)
```

Good to know:

- You can stop and restart the server without loading the weights again. The holder keeps them.
- If the holder was killed hard, delete `$DATA/holder/holder.sock` before you start it again.
- In a chat with tools, send `reasoning_content` back with each assistant message. Without it the server has to compute that answer again.
- The server listens on `127.0.0.1` only. Put a TLS proxy in front before you open it to a network.

## Measured speed

### Hybrid engine, one RTX PRO 6000

Measured on the Hugging Face machine, greedy decoding, one chat.

| What | Result |
|---|---|
| Decode at 210K context | **113 tok/s** on average over 9 runs on 4 texts, 100 to 121 |
| Decode right after a cold 200K prompt, prompt time not counted | 94, 104 and 117 tok/s in 3 runs |
| First token of a cold 200K prompt | 31 to 36 s |
| Needle in the 200K prompt | Found in every cold run |
| Short prompt, prose | 92 tok/s |
| Short prompt, reasoning | 111 tok/s |
| Short prompt, code | 122 tok/s |
| Short prompt, copying text | 190 tok/s |
| Same top token as our CPU engine at 210K | 234 and 235 of 256, for steps of 1 and 4 tokens |

Speed depends on the text. The engine guesses several tokens ahead, and predictable text gives more correct guesses.

### Fixing a real bug through the API

We gave the model a failing test from our own repo, with 9 files (about 137K tokens) to look through and tools to read, search, edit and run tests. This ran on Colab with its slow disk.

| What | Result |
|---|---|
| Outcome | Bug fixed. A separate run of the failing test, outside the model's reach, passed. |
| Turns | 23 |
| Time until the fix was written | 2 min 46 s. The whole session took about 8 minutes. |
| Prompt tokens computed | 70,085 of 1,059,716. The rest was reused from memory. |
| Full recomputes after turn 1 | 0 |
| First token | 4.7 s median, 34 s at worst |
| Decode | 76 tok/s |

This was the second run on that machine, so part of the disk reads were already cached. The numbers of every turn are in [`run2.json`](bench/coding-session/run2.json), and those of the first run, before a fix to the chat reuse, in [`run1.json`](bench/coding-session/run1.json).

### CPU engine, no GPU

| What | Machine | Result |
|---|---|---|
| One chat at 210K context | Google Cloud c3d-standard-180, 64 of its 90 AMD Genoa cores used | 25 to 26 tok/s |
| One chat at 210K context | c3d-standard-90 | 16 tok/s, 21 with an older draft model |
| 64 chats at once through the API, total | c3d-standard-90 | 58 to 63 tok/s |

## How it works

```text
                      your client
                           |
                 blood/serve  (OpenAI API)
                           |
                     hybrid engine
            keeps the chat's state in memory
                           |
        +------------------+------------------+
        |                  |                  |
       GPU                CPU                NVMe
  attention, router,   the other 241     Engram table
  143 of 384 experts   experts of each   203 GB, read a
  of each layer        layer, from RAM   few rows a token
        |                  |                  |
        +------- added up, layer by layer ----+
                           |
                       next token
```

**GPU and CPU work on the same layer at the same time.** Each layer has 384 experts and only a few are used per token. The GPU holds the 143 that this chat uses most, and the set changes as the chat moves on. The CPU computes the rest straight from RAM, so their weights never cross the PCIe bus while decoding. A small draft model guesses the next tokens and the big model checks several in one pass.

**The Engram table stays on disk, without loss.** More than half of the download is one lookup table. Busbar packs it from 393 GB to 203 GB, and it unpacks to exactly the same bits. A token needs 48 rows, read straight from NVMe. This is why disk latency matters.

**A follow-up only pays for what is new.** The state of the chat stays in memory. The next request is compared with it token by token, and only the part after the first difference is computed.

### What is rounded

The weights are not all bit-exact. The experts of the published model have 4.25 bits per weight. Busbar repacks the routed ones to 3.25 bits per weight. The large dense matrices go to 4.25 bits. The Engram table is lossless. Nothing is stored at 2 bits.

## CPU-only engine

Needs Linux x86-64, `clang` 16 or newer, `git`, `curl`, `patch` and a static libc (`libc6-dev` on Ubuntu), and for the API the Python packages of `blood/serve/requirements.txt`. The fast build needs AVX-512 VNNI, VBMI and BF16 (AMD Zen 4 or newer). Other x86-64-v3 CPUs (with AVX2) get a slow portable build.

```bash
bash blood/toolchain/build.sh     # builds the patched Blood compiler, once
bash blood/engine/layer.sh        # builds blood/build/layer
python -m blood.serve download    # these two only if you skipped the Quickstart
python -m blood.serve keygen "$DATA/api.key"
```

It reads the BF16 GGUF files of [`unsloth/DeepSeek-V4.1-Flash-1214-GGUF`](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1214-GGUF) from disk, about 699 GB. Pass the first of the nine files:

```bash
export BLOOD_THREADS=64           # only if the machine has more than 64 CPUs: more lanes than that hang
PYTHON=python bash blood/serve/run.sh blood/build/layer /path/to/DeepSeek-V4.1-Flash-1214-BF16-00001-of-00009.gguf "$DATA/api.key" \
  --dense pair4 --experts fast,routed3 --mix bf16 --head short --max-pos 409600 --chats 1
```

Leave out `--head short` on a CPU without those AVX-512 parts.

## Limits

- One model: DeepSeek-V4.1-Flash-1214. Nothing else loads.
- The hybrid engine serves one chat at a time. A second request waits, and a different chat replaces the one in memory.
- The API has been tested up to a context of 131,072 tokens. The engine itself ran at 210,000.
- `tool_choice` can be `auto` or `none`. Forcing a tool is not supported.

## Tests

The tests need Linux, but no GPU and no weights. They take about 8 minutes on 8 cores, and skip what needs a GPU. Without the Quickstart's install, start with a venv and these lines:

```bash
pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cpu
pip install numpy==2.4.6 regex==2025.11.3
pip install -r blood/serve/requirements.txt
```

```bash
pip install pytest openai
python -m blood.serve download
python -m pytest -q blood/colab blood/serve blood/phase3 blood/fleet/test_engram8.py
```

## Layout

```text
blood/colab/stage.py     download, check, repack and place the weights
blood/colab/hybrid/      the GPU + CPU engine
blood/serve/             the API server
blood/engine/            the CPU engine, in Blood
blood/toolchain/         patches for the Blood compiler, and the script that builds it
blood/phase3/            converter and reference for the draft model
blood/fleet/             pinned model files and the Engram packer
bench/deepseek1214/      index of the model's tensors
bench/coding-session/    numbers of the coding test above
```

## License

[MIT](LICENSE). The patches in `blood/toolchain/` change the Blood compiler, which has [its own MIT license](blood/toolchain/LICENSE).
