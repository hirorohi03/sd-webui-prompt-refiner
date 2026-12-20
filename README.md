# Prompt Refiner for SD WebUI Forge Neo

Rewrite and expand image prompts using a supported text encoder you already have
in Forge Neo. The **Prompt Refiner** tab generates inside Forge by default and
can also use LM Studio's local server.

## Install

In Forge Neo, open **Extensions > Install from URL**, paste this repository's URL,
install, and restart Forge. You can also clone the repository into
`<forge>/extensions/sd-webui-prompt-refiner/`.

Use an up-to-date **Forge Neo** installation. The extension reuses Forge's Python
packages; it does not install or upgrade them.

## Quick start

1. Place a supported `.safetensors` or `.gguf` text encoder in
   `<forge>/models/text_encoder/`. Subfolders, `models/text_encoders/`, and Forge's
   extra text encoder directory are also searched. Refresh the list after adding files.
2. Open **Prompt Refiner** and select the encoder. Leave **Model family** on **Auto**
   and the tokenizer directory empty unless setup requires an override.
3. Enter your idea, choose a system prompt preset, and click **Refine prompt**.
4. Review the result, then click **Send to txt2img** or **Send to img2img**.
   Enable **Preserve LoRA** to keep `<lora:…>` tags from the destination prompt.
   Each LoRA name is sent once, with the result's weight when both prompts contain it.
   **Use result as input** lets you refine it again.

**Auto (match image model)** is optional and off by default. It checks the
selected Forge image checkpoint each time you refine, even when using LM Studio.
Open **Automatic preset assignments** to choose a saved preset for each family.
By default, Anima uses Danbooru tags, SD 1.5 and SDXL use comma-separated
keywords, and FLUX, Krea, Qwen-Image, Z-Image and other models use natural
language. Status shows the resolved family and preset. Turn Auto off to use
your manual selection and any unsaved edits again.

**Protect extra-network tags** is on by default. It removes directives such as
`<lora:portrait:0.8>` and `<hypernet:style:1>` before sending your idea to the
LLM. Leading tags return at the start of the result, and other tags go at the
end. Identical directives appear once. Labels such as `<Picture 1>` stay in
the text. **Preserve LoRA** separately controls tags in the destination prompt.

Expand **System prompt & presets** to edit instructions. **Save preset** updates
an existing name; change the name to save a copy. Presets can also be deleted,
and one backup of the previous version is kept.
The built-in **Translate to English** preset translates image and video prompts
without expanding the scene. Saved presets take precedence over the built-in list.

Your model, preset selection, and options are remembered after restarting Forge.
Your idea and generated result are not saved. **Disable thinking via chat template**
is checked by default; dedicated thinking-only models cannot reliably disable reasoning.

### Use LM Studio

1. In LM Studio 0.4.0 or later, add a chat model such as a GGUF to your library
   and start the local server from the **Developer** tab.
2. In Prompt Refiner, set **Generation backend** to **LM Studio**. If your server
   uses a custom port or requires an API token, enter it here. The default is
   `127.0.0.1:1234`.
3. Click **Refresh models**, choose a model, and click **Refine prompt** as usual.

Prompt Refiner streams the result and shows LM Studio's reported token rate at
the end. Each refinement is a separate request with chat storage disabled.
The backend, port, and model choice are remembered. Enter the API token again
after reloading the tab.

LM Studio manages model loading, GPU offload, and context length. Use **Disable
reasoning in LM Studio** with models that support turning it off. Reasoning text
is hidden in the result. The temperature is capped at 1, and the Forge seed and presence penalty
controls are hidden in this mode. **Unload Forge's image models from VRAM before
loading the LLM** also applies to LM Studio requests.

Prompt Refiner loads the selected model as needed and releases the used instance
after every refinement, including after **Stop** and on generation errors.
If you start image generation during refinement, Forge waits for that cleanup.
The next refinement loads the model again. **Unload model** also works from
Prompt Refiner if you need to retry a release. When using an API token, grant it
permission to load and unload models.

### Use the active Forge encoder

Generate one image in Forge Neo with a supported checkpoint, then enable
**Use active Forge encoder (experimental)** in Prompt Refiner.

| Image checkpoint | Shared text encoder |
| --- | --- |
| Z-Image, FLUX.2 Klein 4B | Qwen3 4B |
| Anima | Qwen3 0.6B |
| Krea2 | Qwen3-VL 4B |
| FLUX.2 Klein 9B | Qwen3 8B |
| Qwen-Image, Qwen-Image-Edit | Qwen2.5-VL 7B |
| Qwen-Image 2.1 | Qwen3-VL 8B |
| MOSS-Image (Forge built-in or MOSS-Image extension) | Qwen3.5 9B, including INT8 ConvRot |
| MOSS-Image (MOSS-Image extension with the 4B adapter) | Qwen3.5 4B |

This mode generates text using the active encoder and its tokenizer. Forge
manages device placement and weight settings. Generate an image again after
switching the image checkpoint or its components to activate the new encoder.
Untied encoders also use their original output projection. **Auto** reads an
embedded head or looks for a matching sidecar when it can identify a single
active encoder file. You can also select the exact original file under **LM head**.
Anima's standard Qwen3 0.6B Base file uses a text completion template in both
loading modes, with examples for the built-in natural-language and Danbooru presets.

In shared mode a **LoRA file** dropdown appears below the encoder checkbox. Pick
a safetensors LoRA from `models/lora` (subfolders included, shown as relative
paths); it is applied to the borrowed encoder
copy at strength 1.0 for that refinement only, so Forge's resident weights are
never modified. This is independent of `<lora:...>` prompt tags.

The shared mode keeps a KV cache for each refinement. Qwen3.5 also caches its
DeltaNet recurrent state and convolution history. **Auto** can use a temporary
CUDA graph while the active encoder is fully resident on the GPU. Dynamic
weight patches and hooks use the original Forge path. Shared decoding can still slow down when
Forge offloads part of the encoder to system RAM. For a speed comparison, start
with **Max new tokens** set to 128 and use the same prompt,
preset, and seed in both modes. **Status** reports tokens per second and
**Model details** shows peak PyTorch CUDA allocation for the process.

## Supported encoders

| Encoder family | Common Forge Neo use |
| --- | --- |
| Qwen3 | Z-Image, Flux.2 Klein, Anima |
| Qwen3-VL | Krea2, Qwen-Image 2.1 |
| Qwen2.5-VL 7B | Qwen-Image / Qwen-Image-Edit |
| Qwen3.5 4B / 9B (dense) | MOSS-Image |

Supported layouts include BF16/FP16/FP32, scaled FP8, INT8/ConvRot, W4A8/W6A8,
INT4 ConvRot, symmetric GPTQ INT4 (sequential groups of 128), NVFP4,
and selected GGUF quantizations. Compatibility depends on the
actual model and weight layout. See the [technical reference](docs/TECHNICAL.md)
for exact formats, setup requirements, and testing coverage. MoE, CLIP, T5/UMT5,
and other model families are not supported.

## RTX 4060 benchmarks

### GGUF and active Forge encoders

On an RTX 4060 8 GB, Qwen3.5 9B Q4_K_M GGUF generated **31.0 tokens/s**
with Auto and **20.2 tokens/s** with Transformers. Both runs used the new packed
kernels, a 31-token prompt and greedy decoding. Timing covers 128 streamed
tokens after eight warm-up tokens. A separate CUDA graph replay test peaked at
6.39 GB of PyTorch allocations. Leave **Keep input embeddings in system RAM**
off to use packed GPU embeddings and graph decoding.

The following microbenchmark used real checkpoint weights loaded into Forge Neo
encoder classes in a separate Python process. Each run processed 64 single-token
steps after warm-up with a fixed input token. It excludes sampling, streaming,
graph setup and the image pipeline. WebUI throughput can be lower.

| Resident Forge encoder | Original decoder | CUDA graph |
| --- | ---: | ---: |
| Qwen3 4B Heretic FP8 | 11.5 tok/s | 48.7 tok/s |
| Qwen3-VL 4B INT8 ConvRot | 11.2 tok/s | 50.4 tok/s |

### Loading and first prompt

The table compares the previous version (`d04b103`) with the optimized loader
on an RTX 4060 8 GB. Each cell shows **before → after**, in seconds.

| Encoder | First load | First prompt | Reload | Prompt after reload |
| --- | ---: | ---: | ---: | ---: |
| Qwen2.5-VL 7B GPTQ INT4 | 7.62 → 6.31 | 1.12 → 0.32 | 2.98 → 2.33 | 1.01 → 0.21 |
| Qwen3 4B Heretic FP8 | 5.82 → 5.32 | 0.27 → 0.25 | 2.29 → 1.70 | 0.16 → 0.17 |
| Qwen3-VL 4B INT8 ConvRot | 5.22 → 4.85 | 0.49 → 0.30 | 2.13 → 1.65 | 0.24 → 0.20 |
| Qwen3.5 9B GPTQ INT4 | 5.00 → 7.00 | 1.85 → 1.03 | 5.03 → 3.47 | 1.20 → 0.25 |

These are single observations from a standalone Python benchmark in Forge Neo's
environment. Each model processed the same short fox prompt in BF16 with a
2,048-token limit, CUDA graphs enabled and MTP off. Prompt time includes prefill and CUDA
graph preparation through the first logits. The benchmark unloaded the model
between runs. It did not flush the OS file cache or Triton cache. First loads
varied considerably, especially for 9B. All four models reloaded faster and
produced the same first 12 greedy tokens as before on this prompt.

### Generation speed in Forge

These are individual Forge Neo runs on an NVIDIA GeForce RTX 4060 with 8 GB
of VRAM, using the standalone CUDA graph decoder without MTP. The measurements
below predate the loading and prompt processing optimizations. Each run loaded
the model again. Prompts, seeds and output lengths varied across runs.

| Encoder | Model load | Prompt processing | Output tokens | Steady-state tok/s | Peak PyTorch allocation |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen2.5-VL 7B Instruct GPTQ INT4, first run | 4.3 s | 2.4 s | 127 | 40.0 | 4.88 GB |
| Qwen2.5-VL 7B Instruct GPTQ INT4, second run | 4.7 s | 1.2 s | 145 | 40.0 | 4.88 GB |
| Qwen3 4B Heretic FP8 E4M3FN | 6.0 s | 5.9 s | 134 | 38.1 | 5.09 GB |
| Qwen3-VL 4B INT8 ConvRot | 5.9 s | 0.6 s | 175 | 39.0 | 4.45 GB |
| Qwen3.5 9B GPTQ INT4 | 12.5 s | 1.4 s | 151 | 37.4 | 5.97 GB |

Prompt processing measures time to the first token after loading, including
any kernel compilation and graph setup. Steady-state speed excludes the first
eight output tokens. Peak allocation covers the PyTorch process. Disk speed,
file caching and other GPU workloads can significantly affect these numbers.

## Sampling recommendations

The default targets **Qwen3-VL 4B Instruct / Krea 2**: preserve the idea's explicit
subjects, actions, colors, and other constraints while adding compatible details.
Its temperature, top-p, top-k, repetition penalty, and **presence penalty 1.5**
follow the model card's [VL recommendations](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct#vl).
Min-p starts disabled. These are starting points, not a
quality guarantee; use the natural-language system preset and review the result.

| Model / use | Temperature | Top-p | Top-k | Min-p | Repetition penalty | Presence penalty |
| --- | --- | --- | --- | --- | --- | --- |
| **Qwen3-VL 4B Instruct: balanced expansion (default)** | **0.7** | **0.8** | **20** | **0** | **1.0** | **1.5** |
| Qwen3-VL Instruct: optional broader text profile | 1.0 | 1.0 | 40 | 0 | 1.0 | 2.0 |
| Qwen3: thinking disabled | 0.7 | 0.8 | 20 | 0 | 1.0 | 0 |
| Qwen3: thinking enabled | 0.6 | 0.95 | 20 | 0 | 1.0 | 0 |
| Qwen3.5 9B: thinking disabled | 0.7 | 0.8 | 20 | 0 | 1.0 | 1.5 |
| Qwen3.5 9B: thinking enabled | 1.0 | 0.95 | 20 | 0 | 1.0 | 1.5 |
| Qwen2.5-VL 7B Instruct: conservative rewrite | 0 (greedy) | ignored | ignored | ignored | 1.05 | 0 |

The optional Qwen3-VL text profile and Qwen3/Qwen3.5 modes follow their model-card
recommendations: [Qwen3-VL](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct#text),
[Qwen3](https://huggingface.co/Qwen/Qwen3-4B#best-practices), and
[Qwen3.5](https://huggingface.co/Qwen/Qwen3.5-9B#best-practices).
The Qwen2.5-VL row uses greedy decoding as a practical equivalent to its original
[near-zero temperature](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct/blob/main/generation_config.json).
The broader text profile is an alternative to try, not the default for preserving an idea.

For the default profile, try temperature **0.4-0.6** for a more restrained rewrite
or **0.8-0.9** for more variety. Leave the other values fixed while comparing.
Presence penalty discourages reusing tokens already generated; it excludes your
idea and system instructions and is applied once per token, not per occurrence.
The default **1.5** discourages repetition, including repeated endings in longer
descriptions such as MOSS prompts. If the output becomes too varied or avoids
necessary wording, lower it to **0.2-0.5**, or use **0** to disable it. It does not
guarantee that every repetition loop is prevented.
Repetition penalty above **1.0** also penalizes input tokens; try **1.03-1.05** only
if needed. Neither penalty guarantees that the model preserves the input's meaning.

**Temperature 0** selects greedy decoding and ignores top-p/top-k/min-p; both
penalties still apply. Keep **Seed -1** for variation, or use a fixed seed when
comparing settings. **Disable thinking** remains checked by default. Thinking
profiles need that checkbox cleared and may need a higher **Max new tokens** limit.

Existing saved values remain in effect. Open **Sampling options** and click
**Use Qwen3-VL defaults** to apply and save the six default sampling values; this
keeps your seed and other options. Profiles are set manually: selecting an encoder
does not replace your choices or automatically import a `generation_config.json`.

## What to expect

- **Results depend on the encoder and instructions.** Instruct models usually suit
  rewriting better than base models. Review the result before generating an image;
  the encoder can add details or change the meaning of your idea.
- **Some encoders need an output head.** If Forge's encoder omits the weights needed
  to generate text, the status message explains what is missing. Expand **LM head**,
  select a known original model source, and download its matching head. This optional
  download is stored locally; do not substitute a head from a different model.
- **Speed and memory depend on your hardware and model.** The GPU path targets
  NVIDIA CUDA across different VRAM capacities. Choose an encoder that fits with
  room for inference; a small file does not guarantee low memory use or faster output.
  Quantization can reduce memory, but fast kernels vary by GPU and installed backend.
  CPU inference is available. AMD/ROCm is untested.
- **Text generation engine** under **Advanced model settings** defaults to **Auto**.
  For standalone models fully on CUDA, it can reuse a CUDA graph across tokens
  and refinements. The first run includes graph setup. Choose **Transformers**
  for the original decoder or **MTP (experimental)** to try draft verification
  with a compatible Qwen3.5 checkpoint. Other models use Auto when MTP is
  selected. MTP uses extra VRAM and can be slower.
  GGUF graph decoding requires verified kernels for every packed projection.
  Unsupported layouts use **Transformers** automatically. Check **Model details**
  for the decoder actually used. Optimized arithmetic can change generated text.
- **Keep supported quantized weights compressed** also keeps compatible Qwen
  input embeddings in INT8. When the input and output share weights, one INT8
  table serves both. Use **Also compress** to convert dense BF16/FP16 tables.
  For GPTQ INT4, the extension automatically converts eligible BF16/FP16
  input and output tables to INT8 in memory. This can change generated text.
  The original checkpoint stays unchanged.
  Leave **Keep input embeddings in system RAM** off to use CUDA graphs and MTP.
  If memory is still tight, enabling the RAM option moves the input table to the
  CPU for models with a separate output head and uses the Transformers decoder.
- **Models unload after refinement by default.** Enable **Keep model loaded** for
  repeated use if you have enough memory. **Model details** shows diagnostics and
  provides a manual unload button. Failed runs always release the refiner's model
  and temporary tensors, even with **Keep model loaded** enabled.
  Increase **Max new tokens** if output is cut short.

For tokenizer overrides, missing heads, memory troubleshooting, or choosing a
quantization, read the [technical reference](docs/TECHNICAL.md).
An unknown model signature is reported in **Status** and a short console message
without a traceback; supply the matching original HF config as described there.

## Uninstall

1. Stop Forge Neo and delete `<forge>/extensions/sd-webui-prompt-refiner/`.
   This removes saved settings, presets, their backup, and tokenizers inside the
   extension. Back them up first if needed.
2. Delete downloaded LM heads in `<forge>/models/prompt_refiner/lm_heads/`.
   These are outside the extension folder and must be removed separately.
3. Remove any tokenizer or head files you placed elsewhere if no longer needed,
   then restart Forge.

Keep shared text encoders in Forge's model directories if you still use them for
image generation. No separate service or Python package uninstall is needed.

## Credits

Input embedding offloading and the LM head download fallback were adapted from
Eddie's fork (`eduardoabreu81`). [Embedding offload commit](https://github.com/eduardoabreu81/sd-webui-prompt-refiner/commit/b6fb4ddc5fb73bc90d10f110303bbbf934bda9ce) ·
[LM head download commit](https://github.com/eduardoabreu81/sd-webui-prompt-refiner/commit/652baabc8a949cacc405ac5e2e71895b29cad64c)
