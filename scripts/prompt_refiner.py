"""
Prompt Refiner - extension for Forge Classic / Neo

Adds a "Prompt Refiner" tab that rewrites / expands prompts with a local LLM.
The LLM is the very same text encoder file you already use for image generation
(e.g. qwen3vl_4b_fp8_scaled.safetensors from models/text_encoder).
LM Studio's local API is available as an optional generation backend.

Supported: text-only Qwen3, Qwen3-VL, Qwen2.5-VL, and dense Qwen3.5 4B / 9B.
Safetensors and GGUF are accepted; Qwen3.5 supports safetensors and standard llama.cpp GGUF.
Compressed layouts include scaled FP8, INT8, INT8 ConvRot, and Neo W4A8.
MoE, other model families, and image inputs are not supported.
"""

import gc
import html
import json
import os
import queue
import random
import re
import sys
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, closing
from functools import lru_cache
from pathlib import Path

import gradio as gr
import torch

from modules import script_callbacks, shared
from modules.paths import models_path, script_path

EXT_DIR = Path(__file__).resolve().parents[1]
if str(EXT_DIR) not in sys.path:
    sys.path.insert(0, str(EXT_DIR))

# Forge imports extension scripts without guaranteeing their root is on sys.path.
from prompt_refiner_lib import checkpoints, models  # noqa: E402
from prompt_refiner_lib.lm_studio import DEFAULT_PORT, LMStudioError, LMStudioRequest  # noqa: E402
from prompt_refiner_lib.lora import LORA_NONE, list_loras  # noqa: E402
from prompt_refiner_lib.preferences import SettingsStore, atomic_destination, atomic_write  # noqa: E402
from prompt_refiner_lib.prompt_rules import FAMILY_DEFAULTS, image_family, preset_for, restore_tags, split_tags  # noqa: E402
from prompt_refiner_lib.sampling import SAMPLING_DEFAULTS, sampling_kwargs  # noqa: E402
from prompt_refiner_lib.lm_heads import KNOWN_HEAD_SOURCES, MissingLMHeadError  # noqa: E402
from prompt_refiner_lib.quantization import GPTQLinear, PackedLinear, QuantLinear, _FP8_TRITON, _TRITON  # noqa: E402

PRESETS_FILE = EXT_DIR / "presets.json"
SETTINGS_FILE = EXT_DIR / "settings.json"
LOCAL_TOKENIZER_DIR = EXT_DIR / "tokenizer"

_RUN_LOCK = threading.Lock()
_STOP = threading.Event()

try:
    from transformers import StoppingCriteria, StoppingCriteriaList
    from transformers.generation.streamers import BaseStreamer
except Exception:  # keeps the tab loadable even if transformers changes its layout
    StoppingCriteria = StoppingCriteriaList = BaseStreamer = object

# --------------------------------------------------------------------------------------
# System prompt presets
# --------------------------------------------------------------------------------------

DEFAULT_PRESETS = {
    "Natural language (Krea / Flux / Qwen-Image / Z-Image)": (
        "You are an expert prompt writer for modern text-to-image models that understand natural language.\n"
        "Rewrite the user's input into one clear, visually specific description.\n"
        "Rules:\n"
        "- Start with the main subject and what it is doing, then describe environment, composition, lighting, "
        "materials/textures, colors, mood, and camera/lens details where it makes sense.\n"
        "- Preserve all explicit details and constraints. Add compatible details only when they clarify the scene.\n"
        "- Use flowing prose with no bullet points or headings. Describe exclusions positively when the meaning stays the same.\n"
        "- If the user wants text in the image, keep it in \"quotation marks\" and say where it is placed.\n"
        "- Use up to three paragraphs. Prioritize visual precision, coherent composition, and fidelity to the user's intent.\n"
        "Respond ONLY with the final prompt. No introduction, no explanation, no quotes around it."
    ),
    "Short idea -> detailed prompt": (
        "You turn a short idea into a detailed image generation prompt.\n"
        "Use a single paragraph of plain prose. Add concrete details about the subject, setting, composition, "
        "lighting, style, or mood where they make the image easier to picture. Keep the user's intent and constraints.\n"
        "Respond ONLY with the final prompt."
    ),
    "Danbooru tags (SDXL / Anima / anime)": (
        "You convert and improve prompts for anime-style image models that use Danbooru tags.\n"
        "Output a single comma-separated line of lowercase tags: subject count, character, "
        "appearance, clothing, pose, expression, setting, lighting, and composition as relevant.\n"
        "Keep all concepts from the user's input. Prefer specific tags that clarify the image. Do not write sentences.\n"
        "Respond ONLY with the tag line."
    ),
    "Comma-separated keywords (SD 1.5 / SDXL)": (
        "You improve prompts for Stable Diffusion 1.5 / SDXL.\n"
        "Output one line of comma-separated keywords and short phrases: subject, details, setting, "
        "lighting, camera, and style as relevant. Keep all details and constraints from the user's input. "
        "Add phrases only when they improve visual precision or clarify composition.\n"
        "Respond ONLY with the prompt line."
    ),
    "Light polish (keep wording)": (
        "You lightly polish an image generation prompt: fix grammar and spelling, remove redundancy, "
        "and add at most a few precise visual details. Keep the user's wording, order and language style "
        "as much as possible.\n"
        "Respond ONLY with the final prompt."
    ),
    "Translate to English": (
        "Translate the user's image or video generation prompt into natural English. "
        "Preserve the meaning, visual details, style, composition, and all constraints. "
        "Keep the original structure, including line breaks, lists, and tag separators. "
        "Leave existing English text, proper names, numbers, prompt syntax, and quoted text meant to appear "
        "in the image or video unchanged. Do not add, remove, or embellish details.\n"
        "Respond ONLY with the translated prompt."
    ),
}


_PRESET_LOCK = threading.RLock()


def selected_image_family():
    """Read the selected Forge checkpoint without triggering a model load."""
    name = str(getattr(getattr(shared, "opts", None), "sd_model_checkpoint", "") or "")
    try:
        from modules.sd_models import model_data
    except ImportError:
        return image_family(name)
    params = getattr(model_data, "forge_loading_parameters", {})
    info = params.get("checkpoint_info")
    if info is not None and (not name or name in getattr(info, "ids", ()) or name == info.name):
        loaded = model_data.forge_hash == str(params)
        return image_family(info.name, model_data.sd_model if loaded else None)
    return image_family(name)


def load_presets():
    """Read presets without overwriting malformed files; missing files use defaults."""
    if not PRESETS_FILE.exists():
        return dict(DEFAULT_PRESETS)
    data = json.loads(PRESETS_FILE.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or any(
        not isinstance(name, str) or not name.strip() or not isinstance(text, str)
        for name, text in data.items()
    ):
        raise ValueError("The presets file must contain an object mapping names to text.")
    return data


def save_presets(data):
    """Keep one previous version before atomically replacing the current presets."""
    content = json.dumps(data, indent=2, ensure_ascii=False).encode("utf-8")
    with _PRESET_LOCK:
        if PRESETS_FILE.exists():
            atomic_write(PRESETS_FILE.with_suffix(".json.bak"), PRESETS_FILE.read_bytes())
        atomic_write(PRESETS_FILE, content)


def select_preset_ui(name):
    """Populate both editable fields from a user-selected preset without exceptions."""
    try:
        data = load_presets()
        return data.get(name, ""), name or "", ""
    except (OSError, ValueError) as exc:
        message = f"Could not read presets: {exc}. Check presets.json before trying again."
        print(f"[Prompt Refiner] {message}", flush=True)
        return gr.update(), gr.update(), message


def change_preset_ui(name, text=None, delete=False):
    """Save or delete a preset, preserving the editor on validation or disk errors."""
    name = (name or "").strip()
    if not name:
        message = "Select a preset to delete." if delete else "Enter a preset name before saving."
        print(f"[Prompt Refiner] {message}", flush=True)
        return gr.update(), gr.update(), gr.update(), message
    try:
        with _PRESET_LOCK:
            data = load_presets()
            existed = name in data
            if delete:
                if not existed:
                    return gr.update(), gr.update(), gr.update(), "The selected preset no longer exists."
                del data[name]
            else:
                data[name] = text or ""
            save_presets(data)
        selected = next(iter(data), None) if delete else name
        message = f'Preset "{name}" deleted.' if delete else f'Preset "{name}" {"updated" if existed else "saved"}.'
        print(f"[Prompt Refiner] {message}", flush=True)
        return gr.update(choices=list(data), value=selected), data.get(selected, ""), selected or "", message
    except (OSError, ValueError) as exc:
        message = f"Could not {'delete' if delete else 'save'} the preset: {exc}. Your edits are still in the editor; check presets.json and folder write permissions."
        print(f"[Prompt Refiner] {message}", flush=True)
        return gr.update(), gr.update(), gr.update(), message


# --------------------------------------------------------------------------------------
# Finding text encoders and tokenizer
# --------------------------------------------------------------------------------------

_ENCODER_PATHS = {}
_SIGNATURE_CACHE = {}


def _encoder_dirs():
    """Return existing default and user-configured text encoder directories."""
    dirs = [Path(models_path) / "text_encoder", Path(models_path) / "text_encoders"]
    extra = getattr(shared.cmd_opts, "text_encoder_dir", None)
    if extra:
        dirs.append(Path(extra))
    return [d for d in dirs if d.is_dir()]


def list_encoders():
    """Discover supported safetensors/GGUF files and disambiguate duplicate names."""
    global _ENCODER_PATHS, _SIGNATURE_CACHE
    paths, signatures = {}, {}
    for directory in _encoder_dirs():
        for path in sorted(directory.rglob("*")):
            if path.suffix.lower() not in (".safetensors", ".gguf") or not path.is_file():
                continue
            try:
                resolved = path.resolve()
                stat = path.stat()
            except OSError:
                continue
            if resolved in signatures:
                continue
            stamp = (stat.st_mtime_ns, stat.st_size)
            cached = _SIGNATURE_CACHE.get(resolved)
            supported = cached[1] if cached and cached[0] == stamp else checkpoints.is_supported(path)
            signatures[resolved] = (stamp, supported)
            if not supported:
                continue
            name = str(path.relative_to(directory))
            if name in paths:
                name = str(path)
            paths[name] = path
    _ENCODER_PATHS, _SIGNATURE_CACHE = paths, signatures
    return list(paths)


# --------------------------------------------------------------------------------------
# Loading supported Qwen language weights into a text-only causal model
# --------------------------------------------------------------------------------------

def _pick_dtype(name: str, device: str):
    """Resolve the requested compute dtype or choose a device-aware default."""
    if name == "bfloat16":
        return torch.bfloat16
    if name == "float16":
        return torch.float16
    if name == "float32":
        return torch.float32
    # auto
    if device == "cuda" and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    if device == "cuda":
        return torch.float16
    return torch.bfloat16


# --------------------------------------------------------------------------------------
# Separate "LM head" files for encoders that were shipped without lm_head.weight
# --------------------------------------------------------------------------------------
# Diffusion encoders may omit the language output projection. Model profiles
# determine whether embeddings are genuinely tied; untied models need exact weights.
LM_HEAD_DIR = Path(models_path) / "prompt_refiner" / "lm_heads"
_ST_DTYPES = {"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32}


def list_lm_heads():
    """List saved safetensors output heads, creating their directory if needed."""
    try:
        LM_HEAD_DIR.mkdir(parents=True, exist_ok=True)
    except OSError:
        return []
    return sorted(p.name for p in LM_HEAD_DIR.glob("*.safetensors"))


def _sidecar_shape(path):
    """Read an output head matrix shape without loading its tensor."""
    from safetensors import safe_open

    with safe_open(str(path), "pt", device="cpu") as f:
        return list(f.get_slice("lm_head.weight").get_shape())


def _pick_lm_head(choice, enc_path, vocab, hidden, profile=None):
    """Select explicitly, by exact encoder stem, or by matching original source metadata.

    Equal dimensions do not establish compatibility: unrelated fine-tunes often
    share the same shape. An explicit selection is the user's checkpoint binding.
    """
    from safetensors import SafetensorError, safe_open

    def validate(path):
        """Require an existing output head with matching vocabulary and hidden sizes."""
        if not path.is_file():
            raise RuntimeError(f"LM head file not found: {path}")
        if _sidecar_shape(path) != [vocab, hidden]:
            raise RuntimeError(f"LM head {path.name} does not match vocabulary/hidden size {[vocab, hidden]}.")
        return path

    if choice and choice != "Auto":
        path = LM_HEAD_DIR / choice
        if path.resolve().parent != LM_HEAD_DIR.resolve():
            raise RuntimeError("LM head selection must be a file in the LM head directory.")
        return validate(path)
    exact = LM_HEAD_DIR / f"{enc_path.stem}.safetensors"
    if exact.is_file():
        return validate(exact)
    source = (profile or {}).get("source", "")
    matches = []
    if source:
        for path in sorted(LM_HEAD_DIR.glob("*.safetensors")):
            try:
                with safe_open(str(path), "pt", device="cpu") as f:
                    if (f.metadata() or {}).get("source") == source:
                        matches.append(validate(path))
            except (OSError, SafetensorError) as exc:
                print(f"[Prompt Refiner] Skipping unreadable LM head {path.name}: {exc}", flush=True)
    if len(matches) > 1:
        raise RuntimeError("Several LM heads match the original source; select one explicitly.")
    return matches[0] if matches else None


def _fetch_range(url, headers, a, b):
    """Generator: download bytes a..b (inclusive) with an HTTP Range request, yielding (done, total). Returns the bytes."""
    import requests

    total = b - a + 1
    r = requests.get(url, headers={**headers, "Range": f"bytes={a}-{b}"}, stream=True, timeout=60)
    try:
        if r.status_code != 206:
            raise RuntimeError(f"The server did not honour the range request (HTTP {r.status_code}), "
                               "so only the lm_head cannot be downloaded from this repo.")
        buf = bytearray()
        for chunk in r.iter_content(1 << 22):
            buf += chunk
            yield len(buf), total
        if len(buf) != total:
            raise RuntimeError(f"Incomplete download ({len(buf)} of {total} bytes).")
        return buf
    finally:
        r.close()


def _create_lm_head(repo_id, as_int8, token):
    """Generator of (html, dropdown_update). Downloads ONLY lm_head.weight from a Hugging Face repo."""
    import struct

    from huggingface_hub import hf_hub_download, hf_hub_url
    from huggingface_hub.errors import LocalEntryNotFoundError
    from safetensors.torch import save_file

    try:
        from huggingface_hub.errors import RemoteEntryNotFoundError
    except ImportError:
        from huggingface_hub.errors import EntryNotFoundError as RemoteEntryNotFoundError

    repo_id = (repo_id or "").strip()
    if not repo_id:
        raise RuntimeError("Enter a Hugging Face repo id, e.g. Qwen/Qwen3.5-9B")
    token = (token or "").strip() or None
    headers = {"Authorization": f"Bearer {token}"} if token else {}

    yield _bar(None, "Looking up lm_head.weight ...", busy=True), gr.update()
    key = None
    fname = "model.safetensors"
    try:
        idx = hf_hub_download(repo_id, "model.safetensors.index.json", token=token)
    except LocalEntryNotFoundError:  # Older Hub versions subclass EntryNotFoundError.
        raise
    except RemoteEntryNotFoundError:
        idx = None  # single-file repo
    if idx:
        wm = json.loads(Path(idx).read_text(encoding="utf-8"))["weight_map"]
        key = next((k for k in wm if k.endswith("lm_head.weight")), None)
        if key is None:
            raise RuntimeError("This repository has no lm_head.weight. Diffusion encoders may omit it: choose the original language model repository. Models with tied embeddings need no separate head.")
        fname = wm[key]
    url = hf_hub_url(repo_id, fname)

    # header: 8 bytes length + JSON
    head = yield from _drain(_fetch_range(url, headers, 0, 7), "Reading header")
    n = struct.unpack("<Q", bytes(head))[0]
    header = json.loads(bytes((yield from _drain(_fetch_range(url, headers, 8, 8 + n - 1), "Reading header"))))
    key = key or next((k for k in header if k.endswith("lm_head.weight")), None)
    if key is None or key not in header:
        raise RuntimeError(f"lm_head.weight not found in {fname} of {repo_id}.")
    info = header[key]
    if info["dtype"] not in _ST_DTYPES:
        raise RuntimeError(f"Unexpected lm_head dtype {info['dtype']}.")
    shape = info["shape"]
    b0, b1 = info["data_offsets"]
    base = 8 + n

    data = yield from _drain(_fetch_range(url, headers, base + b0, base + b1 - 1), "Downloading lm_head")
    w = torch.frombuffer(data, dtype=_ST_DTYPES[info["dtype"]]).reshape(shape)

    yield _bar(None, "Converting and saving ...", busy=True), gr.update()
    LM_HEAD_DIR.mkdir(parents=True, exist_ok=True)
    out_name = repo_id.replace("/", "__") + (".int8" if as_int8 else ".bf16") + ".safetensors"
    if as_int8:
        q = torch.empty(shape, dtype=torch.int8)
        sc = torch.empty(shape[0], dtype=torch.float32)
        for i in range(0, shape[0], 8192):  # chunked to keep RAM low
            blk = w[i:i + 8192].float()
            c = (blk.abs().amax(dim=1, keepdim=True) / 127.0).clamp_min(1e-12)
            q[i:i + 8192] = torch.round(blk / c).clamp(-128, 127).to(torch.int8)
            sc[i:i + 8192] = c.squeeze(1)
        tensors = {"lm_head.weight": q, "lm_head.weight_scale": sc.view(-1, 1).contiguous()}
    else:
        tensors = {"lm_head.weight": w.contiguous()}
    output_dir = LM_HEAD_DIR.resolve()
    # Check the absolute path before resolve() follows any filesystem links.
    candidate = os.path.abspath(output_dir / out_name)
    if not candidate.startswith(str(output_dir) + os.sep) or Path(candidate).parent != output_dir:
        raise RuntimeError("The download must be saved inside the LM head directory.")
    out = Path(candidate).resolve()
    if out.parent != output_dir:
        raise RuntimeError("The download must be saved inside the LM head directory.")
    with atomic_destination(out) as temporary:
        save_file(tensors, str(temporary), metadata={"source": repo_id, "format": "int8-rowwise" if as_int8 else "dense"})
    mb = out.stat().st_size / 1e6
    names = list_lm_heads()
    yield (_bar(1.0, f"Saved {out_name} ({mb:.0f} MB). It is selected below."),
           gr.update(choices=["Auto"] + names, value=out_name))


def _drain(gen, label):
    """Run a _fetch_range generator, yielding progress bars for the UI, and return its bytes."""
    while True:
        try:
            done, total = next(gen)
        except StopIteration as stop:
            return stop.value
        yield _bar(done / total, f"{label}: {done / 1e6:.0f} / {total / 1e6:.0f} MB"), gr.update()


def create_lm_head_ui(repo_id, as_int8, token):
    """Report setup, network, or file errors beside the download controls, without raising."""
    try:
        yield from _create_lm_head(repo_id, as_int8, token)
    except Exception as exc:
        message = f"LM head download not completed: {exc}"
        print(f"[Prompt Refiner] {message}", flush=True)
        yield _bar(0, message), gr.update()


def build_model(path, dtype, rope_choice, work_device="cpu", keep_quantized=True, compress=False,
                lm_head_choice="Auto", family="Auto", *, host_embeddings=False):
    """Build a text-only causal model using validated architecture and storage adapters."""
    return models.build_model(path, dtype, rope_choice, work_device, keep_quantized, compress,
                              lm_head_choice, family, _pick_lm_head, host_embeddings=host_embeddings)


# --------------------------------------------------------------------------------------
# Runtime state
# --------------------------------------------------------------------------------------

_STATE = {"key": None, "model": None, "tokenizer": None, "info": ""}


@lru_cache(maxsize=1)
def _cached_tokenizer(directory, family, vocab_size, files):
    """Reuse one CPU tokenizer until its files, family or vocabulary change."""
    return models.load_tokenizer(directory, {"family": family, "vocab_size": vocab_size})


def unload_model():
    """Clear cached model references and release unused CPU and CUDA memory."""
    _STATE.update(key=None, model=None, tokenizer=None, info="")
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return "Model unloaded."


def _free_forge_vram():
    """Release Forge models and report any failure to the console and caller."""
    warning = ""
    try:
        from backend import memory_management as mm

        mm.unload_all_models()
        mm.soft_empty_cache()
    except Exception as exc:
        warning = f"Warning: could not unload Forge models ({exc}). "
    try:
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception as exc:
        warning += f"Warning: could not clear GPU memory ({exc}). "
    if warning:
        warning = " ".join(warning.split()) + " "
        print(f"[Prompt Refiner] {warning}", flush=True)
    return warning


def _get_model(encoder_name, device, dtype_choice, rope_choice, free_vram, warnings, keep_q=True, compress=False,
               lm_choice="Auto", family="Auto", tokenizer_override="", host_embeddings=False):
    """Cache a model only while its weights, configuration, and tokenizer stay unchanged."""
    path = _ENCODER_PATHS.get(encoder_name)
    if path is None:
        list_encoders()
        path = _ENCODER_PATHS.get(encoder_name)
    if path is None:
        raise RuntimeError("Select a supported Qwen text encoder in models/text_encoder.")

    dtype = _pick_dtype(dtype_choice, device)
    resolved = models.inspect_profile(path, family)
    tokenizer_dir = models.find_tokenizer(path, resolved, script_path, LOCAL_TOKENIZER_DIR, tokenizer_override)
    host_embeddings = device == "cuda" and bool(host_embeddings)

    def stamp(p):
        """Return a file identity and change markers for cache invalidation."""
        return (str(p), p.stat().st_mtime_ns, p.stat().st_size) if p.is_file() else (str(p), None, None)
    watched = [path, path.with_suffix(".config.json"), path.parent / "config.json"]
    tokenizer_files = tuple(stamp(p) for p in sorted(tokenizer_dir.glob("*")))
    watched.extend(sorted(LM_HEAD_DIR.glob("*.safetensors")))
    key = (tuple(stamp(p) for p in watched), tokenizer_files, device, str(dtype), rope_choice, bool(keep_q),
           bool(compress), lm_choice, family, str(tokenizer_dir), host_embeddings)

    if _STATE["key"] == key and _STATE["model"] is not None:
        return _STATE["model"], _STATE["tokenizer"], device

    if _STATE["model"] is not None:
        unload_model()
    if device == "cuda" and free_vram:
        warnings.append(_free_forge_vram())

    # Tokenizer parsing is CPU-only and independent of checkpoint materialization.
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="refiner-tokenizer") as pool:
        pending = pool.submit(_cached_tokenizer, tokenizer_dir, resolved["family"],
                              resolved["vocab_size"], tokenizer_files)
        model, info = build_model(
            path, dtype, rope_choice, device, keep_q, compress, lm_choice, family,
            host_embeddings=host_embeddings,
        )
        model.to(device, non_blocking=device == "cuda")  # Keep rotary buffers in FP32.
        if device == "cuda":
            # Finish queued copies before the generation worker takes ownership.
            torch.cuda.current_stream().synchronize()
        tokenizer = pending.result()
    try:
        tokenizer_display = os.path.relpath(tokenizer_dir, script_path)
    except ValueError:  # Windows cannot make paths relative across drives.
        tokenizer_display = str(tokenizer_dir)
    info += f"; tokenizer: {tokenizer_display}"

    _STATE.update(key=key, model=model, tokenizer=tokenizer, info=info)
    return model, tokenizer, device


def _build_chat(system, user, empty_think, tokenizer, family):
    """Use the selected tokenizer's chat template and limit thinking controls to switchable Qwen models."""
    messages = []
    if system.strip():
        messages.append({"role": "system", "content": system.strip()})
    messages.append({"role": "user", "content": user.strip()})
    kwargs = {"enable_thinking": False} if empty_think and family in ("Qwen3", "Qwen3.5") else {}
    if not tokenizer.chat_template:
        kwargs["chat_template"] = models.CHATML_TEMPLATE
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, **kwargs)
    if empty_think and family in ("Qwen3", "Qwen3.5") and not text.rstrip().endswith("</think>"):
        text += "<think>\n\n</think>\n\n"
    return text


def _build_base_completion(system, user):
    """Provide plain-text continuation cues and examples for built-in Anima prompt presets."""
    examples = ()
    if system == DEFAULT_PRESETS["Danbooru tags (SDXL / Anima / anime)"]:
        examples = (
            ("a girl reading by a window", "1girl, solo, reading, book, window, indoors, sunlight"),
            ("a boy with a blue umbrella", "1boy, solo, blue umbrella, holding umbrella, rain, outdoors"),
        )
    elif system in (
        DEFAULT_PRESETS["Natural language (Krea / Flux / Qwen-Image / Z-Image)"],
        DEFAULT_PRESETS["Short idea -> detailed prompt"],
    ):
        examples = (
            ("a red bicycle in the rain", "A red bicycle leans against a brick wall on a rainy street, with droplets on its frame and reflections in the wet pavement."),
            ("a white cat on a windowsill", "A white cat rests on a wooden windowsill in soft afternoon light, its fur glowing against the shadowed room."),
        )
    task = [system.strip()] if system.strip() else []
    task.extend(f"Idea: {idea}\nImage prompt: {answer}" for idea, answer in examples)
    task.append(f"Idea: {user.strip()}\nImage prompt:")
    return "\n\n".join(task)


def _clean_output(text: str, thinking_open=False) -> str:
    """Hide reasoning, including blocks opened by the template, and strip fences and quotes."""
    if thinking_open or ("</think>" in text and "<think>" not in text):
        text = "<think>" + text
    stripped = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    stripped = re.sub(r"<think>.*$", "", stripped, flags=re.DOTALL)  # unfinished thinking
    stripped = stripped.strip()
    # Keep reasoning hidden even when the model has not produced a final prompt yet.
    stripped = re.sub(r"^```[a-zA-Z]*\n|\n```$", "", stripped).strip()
    if len(stripped) > 1 and stripped[0] == stripped[-1] and stripped[0] in "\"'":
        stripped = stripped[1:-1].strip()
    return stripped


class _TokenStreamer(BaseStreamer):
    """Collects generated token ids so the UI thread can show live progress."""

    def __init__(self, q):
        """Initialize the event queue, generated token buffer, and timing state."""
        self.q = q
        self.ids = []
        self._skip_prompt = True
        self.t_first = None
        self.t_warm = None   # time the 8th token arrived (Triton compile / autotune happens before this)
        self.n_warm = 0
        self.t_last = None

    def put(self, value):
        """Skip the input prompt, then collect generated tokens and notify the UI."""
        if self._skip_prompt:  # first call carries the prompt itself
            self._skip_prompt = False
            return
        if self.t_first is None:
            self.t_first = time.time()
        self.ids.extend(value.reshape(-1).tolist())
        self.t_last = time.time()
        if self.t_warm is None and len(self.ids) >= 8:
            self.t_warm, self.n_warm = self.t_last, len(self.ids)
        self.q.put("tok")

    def end(self):
        """Notify the UI that token streaming has ended."""
        self.q.put("end")


class _StopFlag(StoppingCriteria):
    def __call__(self, input_ids, scores, **kwargs):
        """Return a per-sequence stop mask from the shared cancellation flag."""
        return torch.full((input_ids.shape[0],), _STOP.is_set(), dtype=torch.bool, device=input_ids.device)


def _bar(frac, text, busy=False):
    """Render an escaped progress label and an optional animated progress bar."""
    pct = 100 if frac is None else max(0, min(100, int(frac * 100)))
    anim = "animation:prpulse 1.1s ease-in-out infinite;" if busy else ""
    return (
        "<style>@keyframes prpulse{0%,100%{opacity:.35}50%{opacity:1}}</style>"
        f'<div style="margin:4px 0"><div style="font-size:0.9em;margin-bottom:3px">{html.escape(str(text))}</div>'
        '<div style="height:12px;border-radius:6px;overflow:hidden;background:var(--background-fill-secondary);'
        'border:1px solid var(--border-color-primary)">'
        f'<div style="height:100%;width:{pct}%;background:var(--color-accent);transition:width .2s;{anim}"></div>'
        "</div></div>"
    )


def _model_storage_bytes(model):
    """Count unique retained tensor storages, including packed buffers and tied aliases.

    This is the actual loaded weight/buffer footprint, not the checkpoint file size
    or a logical GGUF shape. It excludes runtime KV/recurrent state and temporaries.
    CUDA storage remains CUDA-tagged when Windows pages it into shared host memory.
    """
    totals = {}
    seen = set()
    for tensor in list(model.parameters()) + list(model.buffers()):
        if tensor.is_meta:
            continue
        storage = tensor.untyped_storage()
        identity = (str(tensor.device), storage.data_ptr())
        if identity in seen:
            continue
        seen.add(identity)
        totals[tensor.device.type] = totals.get(tensor.device.type, 0) + storage.nbytes()
    return totals


def _describe(model, device, w8a8_prefill=False, forge_managed=False):
    """Summarize model placement, quantization paths, and tensor memory usage."""
    params = list(model.parameters())
    p = params[0]
    device = torch.device(device)
    attention = "Forge Neo" if forge_managed else getattr(model.config, "_attn_implementation", "?")
    placement = f"Forge execution device {device}" if forge_managed else f"device {p.device}"
    s = f"{placement}, first weight {str(p.dtype).replace('torch.', '')}, attention: {attention}"
    nq = getattr(model, "_pr_quant_layers", 0)
    if nq:
        gptq = [layer for layer in model.modules() if isinstance(layer, GPTQLinear)]
        if gptq:
            fast = sum(layer.use_triton and layer.packed.is_cuda for layer in gptq)
            s += f", GPTQ INT4 Triton GEMV: {fast}/{len(gptq)} layers"
        for kind in ("convrot_w4a4", "nvfp4"):
            paths = {getattr(module, "_last_path", "not used yet") for module in model.modules()
                     if isinstance(module, PackedLinear) and module.kind == kind}
            if paths:
                s += f", {kind}: {', '.join(sorted(paths))}"
        # Report only storage types actually present in this model, not a previous run.
        kinds = {
            module.weight.dtype for module in model.modules()
            if isinstance(module, QuantLinear) and module.scale_layout == "row"
        }
        for dtype in sorted(kinds, key=str):
            state = _TRITON if dtype == torch.int8 else _FP8_TRITON.get(dtype, {"state": None})
            kernel = {True: "Triton (verified)", False: "PyTorch fallback", None: "not verified / PyTorch fallback"}[state["state"]]
            s += f", {str(dtype).replace('torch.', '')} GEMV: {kernel}"
        if getattr(model, "_pr_gguf_layers", 0):
            from prompt_refiner_lib.quantization import GGUFLinear
            packed = [m for m in model.modules() if isinstance(m, GGUFLinear)]
            fast = sum(bool(m.fast) for m in packed)
            if fast:
                s += f", GGUF Triton: {fast}/{len(packed)} modules"
            else:
                s += ", GGUF: per-layer dequantization + PyTorch linear"
        fp8_used = sum(isinstance(module, QuantLinear) and module.fp8_prefill_used for module in model.modules())
        if fp8_used:
            s += f", FP8 prefill: {fp8_used} layers used"
    if w8a8_prefill:
        used = sum(isinstance(module, QuantLinear) and module.w8a8_used for module in model.modules())
        s += f", W8A8 prefill: {used} layers used" if used else ", W8A8 prefill: enabled, not used"
    if forge_managed:
        s += f", {getattr(model, '_pr_route', 'Forge managed execution')}"
        s += f", CPU parameters: {sum(p.device.type == 'cpu' for p in params)}/{len(params)}"
    else:
        storage = _model_storage_bytes(model)
        s += f", loaded weights/buffers {sum(storage.values()) / 1e9:.2f} GB"
        if device.type == "cuda":
            s += f" (CUDA {storage.get('cuda', 0) / 1e9:.2f} GB, CPU {storage.get('cpu', 0) / 1e9:.2f} GB)"
    if device.type == "cuda":
        free, total = torch.cuda.mem_get_info(device)
        allocated = torch.cuda.memory_allocated(device) / 1e9
        peak = torch.cuda.max_memory_allocated(device) / 1e9
        reserved = torch.cuda.memory_reserved(device) / 1e9
        s += (
            f", GPU {torch.cuda.get_device_name(device)}, physical VRAM in use {(total - free) / 1e9:.1f}/{total / 1e9:.1f} GB"
            f", PyTorch CUDA allocated {allocated:.2f} GB, peak this run {peak:.2f} GB, reserved {reserved:.2f} GB (process totals)"
        )
        n_cpu = sum(1 for q in params if q.device.type == "cpu")
        if n_cpu and not forge_managed:
            s += f" - WARNING: {n_cpu} weight tensors are still on the CPU"
    return s


def _configure_quantized_prefill(model, w8a8_enabled):
    """Apply the W8A8 preference and reset FP8 and W8A8 usage for this run."""
    for module in model.modules():
        if isinstance(module, QuantLinear):
            module.fp8_prefill_used = False
            module.w8a8_prefill = w8a8_enabled
            module.w8a8_used = False


def run_refine(
    encoder_name, prompt, system_prompt, temperature, top_p, top_k, min_p, rep_penalty,
    max_new_tokens, seed, device_choice, dtype_choice, rope_choice, keep_loaded, free_vram, empty_think,
    keep_q=True, compress=False, lm_choice="Auto", family="Auto", tokenizer_override="",
    presence_penalty=SAMPLING_DEFAULTS["presence_penalty"],
    w8a8_prefill=False, use_forge_encoder=False, host_embeddings=False, decode_mode="Auto",
    lora_name="",
):
    """Generator: streams the result text, a status line and a progress bar while generating."""
    if not prompt or not prompt.strip():
        message = "Enter a prompt first."
        print(f"[Prompt Refiner] Skipped: {message}", flush=True)
        yield gr.update(), message, ""
        return
    if not encoder_name and not use_forge_encoder:
        message = "Select a supported Qwen safetensors or GGUF encoder first."
        print(f"[Prompt Refiner] Skipped: {message}", flush=True)
        yield gr.update(), message, ""
        return

    max_new_tokens = int(max_new_tokens)
    source = "active Forge encoder" if use_forge_encoder else encoder_name
    with _RUN_LOCK, ExitStack() as run_context:
        _STOP.clear()
        print(f"[Prompt Refiner] Starting refinement: {source}", flush=True)
        t0 = time.time()
        model = tokenizer = enc = thread = None
        errors = []
        warnings = []
        started = released = completed = False
        base_completion = False

        def release_run(exc=None):
            """Drop tensor owners before collecting garbage and returning CUDA cache.

            Exceptions retain failed loader/worker frames, including activations
            and partially loaded models. Clearing only the model cache cannot
            release those allocations while Gradio still owns the exception.
            """
            nonlocal model, tokenizer, enc, released
            if thread is not None and thread.is_alive():
                _STOP.set()
                thread.join()
            pending = [exc] if exc is not None else []
            pending.extend(errors)
            seen = set()
            while pending:
                error = pending.pop()
                if id(error) in seen:
                    continue
                seen.add(id(error))
                traceback.clear_frames(error.__traceback__)
                # Loader wrappers can retain an earlier allocation failure as
                # their cause/context even after their own frames are cleared.
                pending.extend(
                    linked for linked in (error.__cause__, error.__context__)
                    if linked is not None
                )
            errors.clear()
            model = tokenizer = enc = None
            if not use_forge_encoder:
                unload_model()
            released = True

        try:
            auto_cuda = not use_forge_encoder and device_choice.startswith("auto") and torch.cuda.is_available()
            device = "cuda" if auto_cuda or device_choice == "cuda" else "cpu"
            if use_forge_encoder:
                msg = "Preparing the active Forge encoder..."
            elif _STATE["model"] is not None:
                msg = "Preparing selected model..."
            else:
                msg = "Loading model from file (reading and decoding weights)..."
            yield gr.update(), msg, _bar(None, msg, busy=True)
            if use_forge_encoder or device == "cuda":
                from modules.call_queue import queue_lock

                run_context.enter_context(queue_lock)
                if _STOP.is_set():
                    run_context.close()
                    yield gr.update(), "Stopped before loading the model.", ""
                    return
                t0 = time.time()

            started = True
            if use_forge_encoder:
                from prompt_refiner_lib.forge_encoder import ForgeEncoderUnavailable, load_active_encoder

                unload_model()
                try:
                    model, tokenizer, model_family, details, source, base_completion = load_active_encoder(lm_choice, _pick_lm_head)
                except ForgeEncoderUnavailable as exc:
                    run_context.close()
                    yield gr.update(), str(exc), ""
                    return
                device = model.device
                w8a8_prefill = False
                if lora_name and lora_name != LORA_NONE:
                    from prompt_refiner_lib.lora import LORA_DIR, apply_shared_lora

                    lora_path = LORA_DIR / lora_name
                    if not lora_path.is_file():
                        run_context.close()
                        yield gr.update(), f"LoRA file not found: {lora_path}", ""
                        return
                    applied, skipped = apply_shared_lora(model, lora_path)
                    details += f"; LoRA: {lora_name} (strength 1.0, {len(applied)} layers)"
                    if skipped:
                        details += f"; LoRA skipped: {'; '.join(skipped)}"
            else:
                if device == "cuda":
                    torch.cuda.reset_peak_memory_stats()
                model, tokenizer, device = _get_model(
                    encoder_name, device, dtype_choice, rope_choice, free_vram, warnings,
                    keep_q, compress, lm_choice, family, tokenizer_override, host_embeddings,
                )
                model_family = model._pr_profile["family"]
                base_completion = model._pr_profile["base_completion"]
                details = _STATE["info"]
                _configure_quantized_prefill(model, w8a8_prefill)
            t_load = time.time() - t0

            thinking_only = bool(re.search(r"thinking[-_ ]?2507", source, re.IGNORECASE))
            thinking_note = ""
            if thinking_only and empty_think:
                thinking_note = "This Thinking-2507 checkpoint does not support disabling thinking; the checkbox was ignored. "
                print(f"[Prompt Refiner] {thinking_note.strip()}", flush=True)
            if base_completion:
                text = _build_base_completion(system_prompt.strip(), prompt)
            else:
                text = _build_chat(system_prompt, prompt, empty_think and not thinking_only, tokenizer, model_family)
            thinking_open = not base_completion and text.rstrip().endswith("<think>")
            enc = tokenizer(text, return_tensors="pt", add_special_tokens=False).to(device)
            n_prompt = enc["input_ids"].shape[1]
            if n_prompt + max_new_tokens > model.config.max_position_embeddings:
                raise ValueError("Prompt plus requested output exceeds the model context window. Shorten the prompt or lower Max new tokens.")

            seed = int(seed)
            if seed < 0:
                seed = random.randint(0, 2**31 - 1)
            torch.manual_seed(seed)
            device_type = torch.device(device).type
            if device_type == "cuda":
                torch.cuda.manual_seed_all(seed)

            eos_ids = [i for i in (tokenizer.convert_tokens_to_ids("<|im_end|>"),
                                   tokenizer.convert_tokens_to_ids("<|endoftext|>")) if isinstance(i, int) and i >= 0]
            gen_kwargs = dict(
                max_new_tokens=max_new_tokens,
                eos_token_id=eos_ids or None,
                pad_token_id=eos_ids[-1] if eos_ids else 0,
            )
            gen_kwargs.update(sampling_kwargs(
                temperature, top_p, top_k, min_p, rep_penalty,
                presence_penalty, n_prompt,
            ))
            if base_completion:
                gen_kwargs.update(stop_strings=["\nIdea:"], tokenizer=tokenizer)

            q = queue.Queue()
            streamer = _TokenStreamer(q)
            gen_kwargs["streamer"] = streamer
            gen_kwargs["stopping_criteria"] = StoppingCriteriaList([_StopFlag()])
            decoder = "Transformers"

            def worker():
                """Generate tokens in inference mode and forward errors and completion to the UI."""
                nonlocal decoder
                try:
                    with torch.inference_mode():
                        from prompt_refiner_lib.decode import generate
                        decoder = generate(model, enc, gen_kwargs, _STOP.is_set, decode_mode)
                except BaseException as e:  # reported in the UI thread
                    errors.append(e)
                finally:
                    q.put("end")

            t1 = time.time()
            thread = threading.Thread(target=worker, daemon=True)
            thread.start()

            def snapshot():
                """Decode collected output and summarize token counts and generation speed."""
                ids = list(streamer.ids)
                n = len(ids)
                rate = (n - 1) / (time.time() - streamer.t_first) if streamer.t_first and n > 1 else 0.0
                decoded = tokenizer.decode(ids, skip_special_tokens=True) if ids else ""
                if base_completion:
                    decoded = decoded.partition("\nIdea:")[0]
                shown = _clean_output(decoded, thinking_open)
                if streamer.t_first is None:
                    label = f"Reading prompt ({n_prompt} tokens)..."
                else:
                    label = f"Generating... {n}/{max_new_tokens} tokens - {rate:.1f} tok/s"
                return shown, n, rate, label

            last = 0.0
            finished = False
            while not finished:
                try:
                    finished = q.get(timeout=0.2) == "end"
                except queue.Empty:
                    pass
                now = time.time()
                if not finished and now - last >= 0.25:
                    shown, n, rate, label = snapshot()
                    yield shown, label, _bar(n / max_new_tokens if n else None, label, busy=(n == 0))
                    last = now

            thread.join()
            if errors:
                raise errors[0]

            result, n, rate, _ = snapshot()
            t_gen = time.time() - t1
            t_first = (streamer.t_first - t1) if streamer.t_first else t_gen
            stopped = " (stopped by user)" if _STOP.is_set() else ""
            steady = ""
            if streamer.t_warm and n - streamer.n_warm >= 8 and streamer.t_last > streamer.t_warm:
                sr = (n - streamer.n_warm) / (streamer.t_last - streamer.t_warm)
                steady = (f" Steady-state: {sr:.1f} tok/s (after warm-up; the first 8 tokens took "
                          f"{streamer.t_warm - streamer.t_first:.1f}s).")
            limit_note = ""
            if (not use_forge_encoder
                    and model.model.embed_tokens.weight.device.type == "cpu" and device_type == "cuda"):
                limit_note = " RAM embeddings disable CUDA graphs and MTP."
            if n >= max_new_tokens and not _STOP.is_set():
                limit_note += " Token limit reached - raise 'Max new tokens' (thinking models often need 2000+)."
            status = (f"{thinking_note}Done{stopped}.{limit_note}{steady} {n} tokens in {t_gen:.1f}s ({rate:.1f} tok/s), prompt processing {t_first:.1f}s, "
                      f"model load {t_load:.1f}s, seed {seed}.\n{details}; decoder: {decoder}; "
                      f"{_describe(model, device, w8a8_prefill, forge_managed=use_forge_encoder)}")
            status = "".join(warnings) + status
            if use_forge_encoder or not keep_loaded:
                release_run()
            run_context.close()
            print("[Prompt Refiner] " + status.replace("\n", "\n[Prompt Refiner] "), flush=True)
            completed = True
            yield result, status, _bar(1.0, f"Done{stopped} - {n} tokens, {rate:.1f} tok/s")
        except (MissingLMHeadError, models.UnknownModelSignatureError, models.ConditioningEncoderError) as exc:
            # Known setup failures belong in Status, not Gradio's exception queue.
            message = "".join(warnings) + str(exc)
            print(f"[Prompt Refiner] Setup needed: {message}", flush=True)
            release_run(exc)
            run_context.close()
            yield gr.update(), message, ""
        except gr.Error as exc:
            release_run(exc)
            raise
        except Exception as e:
            message = "".join(warnings) + f"{type(e).__name__}: {e}"
            print(f"[Prompt Refiner] Failed: {message}", flush=True)
            traceback.print_exc()
            release_run(e)
            raise gr.Error(message) from None
        finally:
            if started and not released and (use_forge_encoder or not keep_loaded or not completed):
                release_run()


# --------------------------------------------------------------------------------------
# LM Studio generation
# --------------------------------------------------------------------------------------

def run_lm_studio(port, model, token, prompt, system_prompt, temperature, top_p,
                  top_k, min_p, rep_penalty, max_new_tokens, free_vram, *, disable_reasoning=False):
    """Run a refinement and release its LM Studio instance before Forge can generate."""
    prompt = (prompt or "").strip()
    model = (model or "").strip()
    if not prompt or not model:
        yield gr.update(), "Enter a prompt first." if not prompt else "Select an LM Studio model first.", ""
        return
    try:
        request = LMStudioRequest(port, token)
    except LMStudioError as exc:
        yield gr.update(), str(exc), ""
        return
    payload = {
        "model": model, "input": prompt, "stream": True, "store": False,
        "temperature": min(float(temperature), 1.0), "top_p": float(top_p),
        "top_k": int(top_k), "min_p": float(min_p), "repeat_penalty": float(rep_penalty),
        "max_output_tokens": int(max_new_tokens),
    }
    if system_prompt and system_prompt.strip():
        payload["system_prompt"] = system_prompt.strip()
    if disable_reasoning:
        payload["reasoning"] = "off"

    events = queue.Queue()
    stopped = threading.Event()

    def worker():
        """Track the instance across loading, streaming, and confirmed release."""
        lifecycle = LMStudioRequest(port, token)
        instance = result = error = release_error = None
        try:
            instance = lifecycle.find_loaded_instance(model)
            if instance is None:
                if stopped.is_set():
                    return
                events.put({"type": "model_load.start"})
                # Wait for the instance ID even if Stop is pressed during load.
                instance = lifecycle.load_model(model)
            if stopped.is_set():
                return
            payload["model"] = instance
            for event in request.stream_chat(payload):
                if event["type"] == "chat.end":
                    result = event.get("result")
                    if not isinstance(result, dict):
                        result = None
                        error = "LM Studio sent an invalid final response."
                else:
                    events.put(event)
        except Exception as exc:
            error = str(exc) if isinstance(exc, LMStudioError) else "LM Studio returned an unexpected response."
        finally:
            if instance is not None:
                events.put({"type": "model_unload.start"})
                try:
                    lifecycle.unload_model(instance)
                except LMStudioError as exc:
                    release_error = f"Could not release LM Studio model '{instance}': {exc}"
            events.put({
                "type": "finished", "result": result, "error": error,
                "instance": instance, "release_error": release_error,
            })

    from modules.call_queue import queue_lock

    with _RUN_LOCK, ExitStack() as run_context:
        _STOP.clear()
        label = "Waiting for LM Studio..."
        yield gr.update(), label, _bar(None, label, busy=True)
        # Forge's image buttons use the same lock, so image generation waits for cleanup.
        run_context.enter_context(queue_lock)
        if _STOP.is_set():
            run_context.close()
            yield gr.update(), "Stopped by user.", ""
            return
        warning = ""
        if free_vram:
            unload_model()
            warning = _free_forge_vram()
        thread = threading.Thread(target=worker, daemon=True)
        thread.start()
        fragments = []
        last_update = 0.0
        dirty = False
        phases = {
            "model_load.start": "LM Studio is loading the model...",
            "model_unload.start": "LM Studio is releasing the model...",
            "prompt_processing.start": "LM Studio is reading the prompt...",
            "reasoning.start": "LM Studio is reasoning...",
        }
        try:
            while True:
                if _STOP.is_set() and not stopped.is_set():
                    stopped.set()
                    request.cancel()
                    label = "Stopping LM Studio and releasing the model..."
                    dirty = True
                try:
                    event = events.get(timeout=0.1)
                except queue.Empty:
                    event = {}
                kind = event.get("type")
                if kind == "finished":
                    break
                if not stopped.is_set():
                    if kind == "message.delta" and isinstance(event.get("content"), str):
                        fragments.append(event["content"])
                        label = "Generating with LM Studio..."
                        dirty = True
                    elif kind in phases:
                        label = phases[kind]
                        dirty = True
                now = time.monotonic()
                if dirty and now - last_update >= 0.1:
                    yield _clean_output("".join(fragments)) or gr.update(), label, _bar(None, label, busy=True)
                    dirty = False
                    last_update = now
        finally:
            stopped_by_user = stopped.is_set() or _STOP.is_set()
            stopped.set()
            request.cancel()
            thread.join()
        run_context.close()

        result = event["result"] or {}
        output_items = result.get("output")
        if isinstance(output_items, list):
            fragments = [
                item["content"] for item in output_items
                if isinstance(item, dict) and item.get("type") == "message"
                and isinstance(item.get("content"), str)
            ]
        output = _clean_output("".join(fragments))
        if stopped_by_user:
            status = "Stopped by user."
            if not event["instance"] and event["error"]:
                status += f" {event['error']}"
        elif event["error"]:
            status = event["error"]
        else:
            status = _lm_studio_completion_status(result, max_new_tokens, output)
        if event["release_error"]:
            status += f" {event['release_error']}"
        elif event["instance"]:
            status += " Model released."
        status = warning + status
        details = f"LM Studio · {event['instance'] or model} · 127.0.0.1:{request.port}"
        progress = "" if stopped_by_user or event["error"] or event["release_error"] else _bar(1.0, status)
        if not output and (stopped_by_user or event["error"]):
            output = gr.update()
        yield output, f"{status}\n{details}", progress


def _lm_studio_completion_status(result, max_new_tokens, output):
    """Summarize LM Studio's token rate, latency, and final output status."""
    stats = result.get("stats")
    if not isinstance(stats, dict):
        stats = {}
    elapsed = stats.get("time_to_first_token_seconds")
    tokens = stats.get("total_output_tokens")
    rate = stats.get("tokens_per_second")
    status = "Done."
    if isinstance(tokens, int) and isinstance(rate, (int, float)):
        status += f" {tokens} tokens, {rate:.1f} tok/s."
    if tokens == int(max_new_tokens):
        status += " Token limit reached."
    if isinstance(elapsed, (int, float)):
        status += f" First token in {elapsed:.1f}s."
    if not output:
        status += " The model returned no final prompt. Increase Max new tokens or disable reasoning if supported."
    return status


# --------------------------------------------------------------------------------------
# UI
# --------------------------------------------------------------------------------------

SEND_JS = r"""
(text, preserveLora) => {
    const ta = gradioApp().querySelector('#TAB_prompt textarea');
    if (ta) {
        if (preserveLora) {
            // Include the preceding separator so duplicate tags can be removed cleanly.
            const loraTag = /[ \t]*(?:,[ \t]*)?(<lora:([^:<>\r\n]+)(?::[^<>\r\n]*)?>)/g;
            const names = new Set();
            text = (text ?? '').replace(loraTag, (match, tag, name) => {
                if (names.has(name)) { return ''; }
                names.add(name);
                return match;
            });

            const preservedTags = [];
            for (const [, tag, name] of ta.value.matchAll(loraTag)) {
                if (names.has(name)) { continue; }
                names.add(name);
                preservedTags.push(tag);
            }
            if (preservedTags.length) {
                text = [text.trimEnd(), ...preservedTags].filter(Boolean).join(' ');
            }
        }
        ta.value = text;
        ta.dispatchEvent(new Event('input', {bubbles: true}));
    }
    if (typeof switch_to_TAB === 'function') { switch_to_TAB(); }
    return [];
}
"""


def on_ui_tabs():
    """Build the Prompt Refiner tab, restore preferences, and wire UI callbacks."""
    preset_message = ""
    try:
        presets = load_presets()
    except (OSError, ValueError) as exc:
        presets = dict(DEFAULT_PRESETS)
        preset_message = f"Could not read presets.json: {exc}. The file was left unchanged; repair it or restore presets.json.bak before saving."
        print(f"[Prompt Refiner] {preset_message}", flush=True)
    preset_names = list(presets.keys())
    encoders = list_encoders()

    with gr.Blocks(analytics_enabled=False) as ui:
        gr.Markdown(
            "Rewrite or expand prompts with your Qwen3, Qwen3-VL, Qwen2.5-VL, or Qwen3.5 4B / 9B text encoder (safetensors / GGUF). "
            "Generate inside Forge or send the request to LM Studio on this computer."
        )
        # Keep prompt editing and generation controls visible; uncommon settings
        # belong in collapsed sections below the main two-column workspace.
        backend = gr.Radio(["Forge", "LM Studio"], value="Forge", label="Generation backend")
        with gr.Column() as forge_controls:
            with gr.Row():
                encoder = gr.Dropdown(
                    label="Text encoder (models/text_encoder)", choices=encoders,
                    value=encoders[0] if encoders else None, scale=10,
                )
                refresh_btn = gr.Button("🔄", elem_classes=["tool"], scale=1, min_width=40)
            use_forge_encoder = gr.Checkbox(
                label="Use active Forge encoder (experimental)",
                value=False,
                info="Uses the active supported Qwen encoder with Forge's model settings. Untied encoders need their original LM head.",
            )
            lora_row = gr.Row(visible=False)
            with lora_row:
                lora = gr.Dropdown(
                    label="LoRA file (models/lora)", choices=[LORA_NONE] + list_loras(), value=LORA_NONE, scale=10,
                    info="Applied to the active Forge encoder at strength 1.0 for this refinement only.",
                )
                lora_refresh = gr.Button("🔄", elem_classes=["tool"], scale=1, min_width=40)
        with gr.Column(visible=False) as lm_studio_controls:
            with gr.Row():
                lm_studio_model = gr.Dropdown(
                    label="LM Studio model", choices=[], value="", allow_custom_value=True, scale=4,
                    info="Refresh the list after starting the local server in LM Studio's Developer tab.",
                )
                lm_studio_refresh = gr.Button("Refresh models", scale=1)
            with gr.Row():
                lm_studio_port = gr.Number(
                    label="LM Studio port (127.0.0.1)", value=DEFAULT_PORT, precision=0, minimum=1, maximum=65535,
                )
                lm_studio_token = gr.Textbox(label="LM Studio API token (if required)", type="password")
            lm_studio_disable_reasoning = gr.Checkbox(
                value=False, label="Disable reasoning in LM Studio",
                info="Enable only for models that support turning reasoning off.",
            )
            lm_studio_status = gr.Textbox(label="LM Studio connection status", interactive=False, visible=False)
        with gr.Row():
            with gr.Column(scale=1):
                prompt = gr.Textbox(label="Your prompt / idea", lines=8, placeholder="a cat astronaut on mars, cinematic")
                with gr.Row():
                    run_btn = gr.Button("Refine prompt", variant="primary", scale=4)
                    stop_btn = gr.Button("Stop", scale=1)
                preset = gr.Dropdown(label="System prompt preset", choices=preset_names,
                                     value=preset_names[0] if preset_names else None)
                auto = gr.Checkbox(label="Auto (match image model)", value=False,
                                   info="Use the saved preset for the selected Forge checkpoint instead of the manual editor.")
                with gr.Accordion("Automatic preset assignments", open=False):
                    assignments = {}
                    groups = list(FAMILY_DEFAULTS)
                    for index in range(0, len(groups), 2):
                        with gr.Row():
                            for group in groups[index:index + 2]:
                                assignments[group] = gr.Dropdown(
                                    label=group, choices=preset_names, value=preset_for(group, presets))
                protect_tags = gr.Checkbox(label="Protect extra-network tags", value=True,
                                           info="Keep tags such as <lora:name:1> out of the LLM and restore them in the result.")
                max_new = gr.Slider(32, 4096, value=768, step=16, label="Max new tokens")
                empty_think = gr.Checkbox(value=True, label="Disable thinking via chat template (switchable Qwen3 / Qwen3.5 only)",
                                          info="Dedicated Thinking-2507 checkpoints cannot disable thinking.")
                with gr.Accordion("System prompt & presets", open=False):
                    system_prompt = gr.Textbox(label="System prompt (instructions for the LLM)", lines=9,
                                               value=presets[preset_names[0]] if preset_names else "")
                    with gr.Row():
                        preset_name = gr.Textbox(label="Preset name", scale=3, placeholder="Name for a new preset",
                                                 value=preset_names[0] if preset_names else "",
                                                 info="Keep this name to update the preset, or change it to save a copy.")
                        save_btn = gr.Button("Save preset", scale=1)
                        delete_btn = gr.Button("Delete selected preset", scale=1)
                    preset_status = gr.Textbox(label="Preset status", value=preset_message, interactive=False, lines=2)

            with gr.Column(scale=1):
                output = gr.Textbox(label="Result", lines=14, interactive=True, show_copy_button=True)
                with gr.Row():
                    send_txt = gr.Button("Send to txt2img")
                    send_img = gr.Button("Send to img2img")
                    reuse_btn = gr.Button("Use result as input")
                preserve_lora = gr.Checkbox(
                    value=False, label="Preserve LoRA",
                    info="Keep LoRA tags from the destination prompt when sending. Result tags take priority.",
                )
                progress_html = gr.HTML(value="")
                status = gr.Textbox(label="Status", interactive=False, lines=2)
                with gr.Accordion("Model details", open=False):
                    model_details = gr.Textbox(label="Loaded model details", interactive=False, lines=5)
                    unload_btn = gr.Button("Unload model")

        with gr.Accordion("Sampling options", open=False):
            gr.Markdown(
                "Defaults follow the **Qwen3-VL 4B Instruct VL profile**, including presence penalty **1.5** to discourage repetition. "
                "Use the natural-language system preset to preserve the idea's explicit details."
            )
            with gr.Row():
                temperature = gr.Slider(0.0, 2.0, value=SAMPLING_DEFAULTS["temperature"], step=0.05, label="Temperature (0 = greedy)")
                top_p = gr.Slider(0.0, 1.0, value=SAMPLING_DEFAULTS["top_p"], step=0.01, label="Top-p")
                top_k = gr.Slider(0, 200, value=SAMPLING_DEFAULTS["top_k"], step=1, label="Top-k (0 = off)")
                min_p = gr.Slider(0.0, 1.0, value=SAMPLING_DEFAULTS["min_p"], step=0.01, label="Min-p (0 = off)")
            with gr.Row():
                rep_penalty = gr.Slider(1.0, 2.0, value=SAMPLING_DEFAULTS["repetition_penalty"], step=0.01, label="Repetition penalty",
                                        info="Above 1 penalizes tokens in both the input and generated text.")
                presence = gr.Slider(0.0, 2.0, value=SAMPLING_DEFAULTS["presence_penalty"], step=0.05, label="Presence penalty (0 = off)",
                                     info="Discourages reusing generated tokens. The input idea and system instructions are excluded.")
                seed = gr.Number(value=-1, precision=0, label="Seed (-1 = random)")
            sampling_reset = gr.Button("Use Qwen3-VL defaults", size="sm")

        with gr.Accordion("Advanced model settings", open=False):
            with gr.Row():
                family = gr.Dropdown(models.FAMILIES, value="Auto", label="Model family",
                                     info="Override Auto for renamed encoders with ambiguous architecture.", scale=1)
                tokenizer_override = gr.Textbox(label="Tokenizer directory (optional)", scale=3,
                                               placeholder="Leave empty to use matching local Forge tokenizer files")
            with gr.Row():
                device = gr.Dropdown(["auto (GPU if available)", "cuda", "cpu"], value="auto (GPU if available)", label="Device")
                dtype = gr.Dropdown(["auto", "bfloat16", "float16", "float32"], value="auto", label="Compute dtype")
                rope = gr.Dropdown(["Auto (checkpoint configuration / model profile)", "1,000,000 (Qwen3)", "5,000,000 (Qwen3-VL)", "10,000,000 (Qwen3.5)"],
                                   value="Auto (checkpoint configuration / model profile)", label="RoPE theta")
            with gr.Row():
                keep_loaded = gr.Checkbox(value=False, label="Keep model loaded after generation (uses VRAM!)")
                free_vram = gr.Checkbox(value=True, label="Unload Forge's image models from VRAM before loading the LLM")
            host_embeddings = gr.Checkbox(
                value=False, label="Keep input embeddings in system RAM",
                info="Saves VRAM when loading an encoder with a separate output head on CUDA.",
            )
            ram_warning = gr.Markdown(
                "Keeping input embeddings in RAM disables CUDA graphs and MTP "
                "on models with a separate output head. Turn this option off to use CUDA graphs.",
                visible=False,
            )
            with gr.Row():
                keep_q = gr.Checkbox(value=True, label="Keep supported quantized weights compressed (recommended)",
                                     info="For GPTQ INT4, also converts BF16/FP16 embeddings and output head to INT8 on load. This can change generated text.")
                compress = gr.Checkbox(value=False, label="Also compress bf16 / fp16 weights to int8 on load (reduces weight memory; may affect quality)")
            w8a8 = gr.Checkbox(
                value=False, label="Use INT8 arithmetic for prompt processing (experimental)",
                info="Uses INT8 weights and activations on supported GPUs. May change the generated text.",
            )
            decode_mode = gr.Dropdown(
                label="Text generation engine", value="Auto", choices=["Auto", "MTP (experimental)", "Transformers"],
                info="Auto uses CUDA graphs for compatible GPU-resident Qwen models, including active Forge encoders. MTP needs standalone Qwen3.5 draft weights and extra VRAM. Other models use Auto when MTP is selected. Transformers uses the original decoder.",
            )

        with gr.Accordion("LM head (for untied encoders with missing output weights)", open=False) as lm_head_controls:
            gr.Markdown(
                "Known tied models need no extra weights. Qwen2.5-VL 7B, Qwen3.5 9B, and untied Qwen3/VL encoders need the exact "
                "`lm_head.weight` tensor from the original model on Hugging Face; it is stored once in "
                "`models/prompt_refiner/lm_heads/`. Select it explicitly unless its name matches the encoder stem or source metadata matches. "
                "Matching tensor dimensions alone do not establish compatibility."
            )
            with gr.Row():
                lm_choice = gr.Dropdown(label="LM head file", choices=["Auto"] + list_lm_heads(), value="Auto", scale=4)
                lm_refresh = gr.Button("🔄", elem_classes=["tool"], scale=1, min_width=40)
            gr.Markdown(
                "If refinement reports a missing output head: choose the standard original model below, "
                "click **Download lm_head**, then refine again with the downloaded file selected. "
                "For MOSS-Image / Qwen3.5 9B, the standard source is **Qwen/Qwen3.5-9B**. "
                "Enter a repository ID as `owner/model` (for example, `Qwen/Qwen3.5-9B`), "
                "not a web page URL or a diffusion model repository. For custom/fine-tuned encoders, "
                "enter the exact original checkpoint repository. Suggestions do not establish compatibility."
            )
            lm_source = gr.Dropdown(label="Known original model source", choices=list(KNOWN_HEAD_SOURCES),
                                    value=next(iter(KNOWN_HEAD_SOURCES)))
            with gr.Row():
                lm_repo = gr.Textbox(label="Hugging Face repo of the ORIGINAL model", placeholder="Qwen/Qwen3.5-9B", scale=4)
                lm_token = gr.Textbox(label="HF token (only for gated repos)", type="password", scale=2)
            with gr.Row():
                lm_int8 = gr.Checkbox(value=True, label="Store as int8 (half the size)")
                lm_btn = gr.Button("Download lm_head")
            lm_status = gr.HTML(value="")

        # Persist only explicitly listed controls. Prompt/result text, unsaved
        # instructions, preset-name drafts, download tokens, and status are excluded.
        controls = {
            "auto_preset": auto, "protect_tags": protect_tags,
            **{f"preset_{group}": control for group, control in assignments.items()},
            "backend": backend, "lm_studio_port": lm_studio_port, "lm_studio_model": lm_studio_model,
            "lm_studio_disable_reasoning": lm_studio_disable_reasoning,
            "encoder": encoder, "use_forge_encoder": use_forge_encoder, "preset": preset, "max_new_tokens": max_new,
            "lora": lora,
            "disable_thinking": empty_think, "preserve_lora": preserve_lora, "temperature": temperature,
            "top_p": top_p, "top_k": top_k, "min_p": min_p,
            "repetition_penalty": rep_penalty, "presence_penalty": presence, "seed": seed,
            "family": family, "tokenizer_directory": tokenizer_override,
            "device": device, "dtype": dtype, "rope": rope,
            "keep_loaded": keep_loaded, "free_vram": free_vram,
            "host_embeddings": host_embeddings, "qwen35_decoder": decode_mode,
            "keep_quantized": keep_q, "compress": compress, "w8a8_prefill": w8a8,
            "lm_head": lm_choice, "lm_head_int8": lm_int8, "lm_head_repo": lm_repo,
        }
        choices = {
            key: [choice[1] for choice in control.choices] + ([None] if control.value is None else [])
            for key, control in controls.items()
            if isinstance(control, gr.Radio) or (isinstance(control, gr.Dropdown) and not control.allow_custom_value)
        }
        ranges = {
            key: (control.minimum, control.maximum)
            for key, control in controls.items() if isinstance(control, gr.Slider)
        }
        ranges["lm_studio_port"] = (1, 65535)
        settings = SettingsStore(SETTINGS_FILE, {key: control.value for key, control in controls.items()}, choices, ranges)
        for key, control in controls.items():
            control.value = settings.values[key]
        ram_warning.visible = bool(host_embeddings.value)
        host_embeddings.change(lambda enabled: gr.update(visible=enabled), inputs=[host_embeddings],
                               outputs=[ram_warning], queue=False, show_progress="hidden")
        lora_row.visible = bool(use_forge_encoder.value)
        if lora.value not in lora.choices:
            lora.value = LORA_NONE
        use_forge_encoder.change(
            lambda enabled: gr.update(visible=bool(enabled)),
            inputs=[use_forge_encoder], outputs=[lora_row], queue=False, show_progress="hidden",
        )
        forge_visible = backend.value == "Forge"
        for control in (forge_controls, empty_think, presence, seed, lm_head_controls):
            control.visible = forge_visible
        lm_studio_controls.visible = not forge_visible
        system_prompt.value = presets.get(preset.value, "")
        preset_name.value = preset.value or ""
        lm_source.value = next((name for name, repo in KNOWN_HEAD_SOURCES.items() if repo == lm_repo.value), next(iter(KNOWN_HEAD_SOURCES)))
        settings_status = gr.Textbox(label="Settings status", value=settings.message,
                                     visible=bool(settings.message), interactive=False)

        def _remember(key):
            """Bind a single control to avoid overwriting other concurrent changes."""
            def changed(value):
                """Save the changed preference and display any persistence error."""
                message = settings.update(key, value)
                return gr.update(value=message, visible=bool(message))
            return changed

        for key, control in controls.items():
            control.change(_remember(key), inputs=[control], outputs=[settings_status], show_progress="hidden")

        # ---- events ----
        sampling_reset.click(
            lambda: tuple(SAMPLING_DEFAULTS.values()),
            inputs=[], outputs=[controls[key] for key in SAMPLING_DEFAULTS],
            show_progress="hidden",
        )
        def _refresh(current):
            """Refresh encoder choices and keep saved selections valid."""
            names = list_encoders()
            with settings.lock:
                settings.choices["encoder"] = names or [None]
            return gr.update(choices=names, value=current if current in names else next(iter(names), None))

        def _refresh_loras(current):
            """Refresh LoRA choices and keep a saved selection valid."""
            names = [LORA_NONE] + list_loras()
            with settings.lock:
                settings.choices["lora"] = names
            return gr.update(choices=names, value=current if current in names else LORA_NONE)

        lora_refresh.click(_refresh_loras, inputs=[lora], outputs=[lora])

        def _refresh_heads(current):
            """Refresh output heads and fall back to Auto when a file disappeared."""
            names = ["Auto"] + list_lm_heads()
            with settings.lock:
                settings.choices["lm_head"] = names
            return gr.update(choices=names, value=current if current in names else "Auto")

        def _download_head(repo, as_int8, token):
            """Allow the downloaded head to be remembered before selecting it."""
            for progress, update in create_lm_head_ui(repo, as_int8, token):
                if "choices" in update:
                    with settings.lock:
                        settings.choices["lm_head"] = update["choices"]
                yield progress, update

        refresh_btn.click(_refresh, inputs=[encoder], outputs=[encoder])

        def _switch_backend(selected):
            """Show controls for the selected generation backend."""
            forge_visible = selected == "Forge"
            return (gr.update(visible=forge_visible),) * 5 + (gr.update(visible=not forge_visible),)

        backend.change(
            _switch_backend, inputs=[backend],
            outputs=[forge_controls, empty_think, presence, seed, lm_head_controls, lm_studio_controls],
            show_progress="hidden",
        )

        def _refresh_lm_studio(port, token, current):
            """Fetch model keys while preserving a saved or manually entered choice."""
            try:
                names = LMStudioRequest(port, token).list_models()
            except LMStudioError as exc:
                return gr.update(), gr.update(value=str(exc), visible=True)
            value = current if current in names or not names else (names[0] if len(names) == 1 else "")
            message = "" if names else "No chat models found. Add a model in LM Studio and refresh."
            return gr.update(choices=names, value=value), gr.update(value=message, visible=bool(message))

        lm_studio_refresh.click(
            _refresh_lm_studio, inputs=[lm_studio_port, lm_studio_token, lm_studio_model],
            outputs=[lm_studio_model, lm_studio_status], show_progress="hidden",
        )

        lm_refresh.click(_refresh_heads,
                         inputs=[lm_choice], outputs=[lm_choice])
        lm_source.input(lambda name: KNOWN_HEAD_SOURCES.get(name, ""), inputs=[lm_source], outputs=[lm_repo])
        lm_repo.input(lambda repo: next((name for name, value in KNOWN_HEAD_SOURCES.items() if value == repo), next(iter(KNOWN_HEAD_SOURCES))),
                      inputs=[lm_repo], outputs=[lm_source])
        lm_btn.click(_download_head, inputs=[lm_repo, lm_int8, lm_token], outputs=[lm_status, lm_choice],
                     show_progress="hidden")

        # Only user selection reloads the editor; programmatic dropdown updates
        # must not clear the success/error message from a save or deletion.
        preset.input(select_preset_ui, inputs=[preset], outputs=[system_prompt, preset_name, preset_status])
        def _edit_presets(name, text, *current, delete=False):
            """Keep the editor, assignment menus and saved-choice validation in sync."""
            result = change_preset_ui(name, text, delete)
            names = result[0].get("choices")
            if names is None:
                return (*result, *(gr.update() for _ in assignments))
            menus = []
            with settings.lock:
                for key in ["preset", *(f"preset_{group}" for group in assignments)]:
                    settings.choices[key] = names or [None]
            for group, previous in zip(assignments, current):
                menus.append(gr.update(choices=names, value=preset_for(group, names, previous)))
            return (*result, *menus)

        edit_outputs = [preset, system_prompt, preset_name, preset_status, *assignments.values()]
        save_btn.click(_edit_presets, inputs=[preset_name, system_prompt, *assignments.values()],
                       outputs=edit_outputs)
        delete_btn.click(lambda name, *current: _edit_presets(name, None, *current, delete=True),
                         inputs=[preset, *assignments.values()], outputs=edit_outputs)

        def _run_with_details(use_auto, protect, selected, port, model, token, disable_reasoning, name, idea, system, temp, p, k,
                              minimum_p, penalty, limit, run_seed, dev, compute, theta, keep, free, *options):
            """Resolve image presets and protect input tags for either generation backend."""
            mapping = dict(zip(assignments, options))
            options = options[len(assignments):]
            note = ""
            if use_auto:
                group = selected_image_family()
                try:
                    available = load_presets()
                except (OSError, ValueError) as exc:
                    yield gr.update(), f"Could not read automatic presets: {exc}", "", ""
                    return
                chosen = preset_for(group, available, mapping[group])
                if chosen is None:
                    yield gr.update(), "Save a preset or turn off Auto before refining.", "", ""
                    return
                system = available[chosen]
                note = f"Auto ({group}): {chosen}. "
            leading, trailing = [], []
            if protect:
                source = idea or ""
                idea, leading, trailing = split_tags(source)
                if not idea and (leading or trailing):
                    yield source, note + "Only extra-network tags found. Nothing to refine.", "", ""
                    return
            if selected == "LM Studio":
                updates = run_lm_studio(port, model, token, idea, system, temp, p, k, minimum_p, penalty, limit, free,
                                        disable_reasoning=disable_reasoning)
            else:
                updates = run_refine(name, idea, system, temp, p, k, minimum_p, penalty, limit,
                                     run_seed, dev, compute, theta, keep, free, *options)
            with closing(updates):
                for result, message, progress in updates:
                    summary, _, details = message.partition("\n")
                    yield restore_tags(result, leading, trailing), note + summary, progress, details

        run_btn.click(
            _run_with_details,
            inputs=[auto, protect_tags, backend, lm_studio_port, lm_studio_model, lm_studio_token, lm_studio_disable_reasoning,
                    encoder, prompt, system_prompt, temperature, top_p, top_k, min_p, rep_penalty,
                    max_new, seed, device, dtype, rope, keep_loaded, free_vram, *assignments.values(), empty_think,
                    keep_q, compress, lm_choice, family, tokenizer_override, presence, w8a8,
                    use_forge_encoder, host_embeddings, decode_mode, lora],
            outputs=[output, status, progress_html, model_details],
            show_progress="hidden",
        )
        stop_btn.click(lambda: _STOP.set(), inputs=None, outputs=None, queue=False)
        reuse_btn.click(lambda t: t, inputs=[output], outputs=[prompt])

        def _unload_selected(selected, port, model, token):
            """Release the selected backend's model on demand."""
            with _RUN_LOCK:
                if selected != "LM Studio":
                    _cached_tokenizer.cache_clear()
                    return unload_model(), ""
                if not model or not model.strip():
                    return "Select an LM Studio model first.", ""
                try:
                    request = LMStudioRequest(port, token)
                    instance = request.find_loaded_instance(model.strip())
                    if instance is None:
                        return "The selected LM Studio model is already unloaded.", ""
                    request.unload_model(instance)
                except LMStudioError as exc:
                    return f"Could not release the LM Studio model: {exc}", ""
                return "LM Studio model released.", ""

        unload_btn.click(
            _unload_selected, inputs=[backend, lm_studio_port, lm_studio_model, lm_studio_token],
            outputs=[status, model_details],
        )

        send_txt.click(fn=None, inputs=[output, preserve_lora], outputs=None, js=SEND_JS.replace("TAB", "txt2img"))
        send_img.click(fn=None, inputs=[output, preserve_lora], outputs=None, js=SEND_JS.replace("TAB", "img2img"))

    # Forge applies ui-config.json after rendering extension tabs. Its older
    # defaults must not overwrite settings.json or restore text/secrets that this
    # extension deliberately excludes from persistence. Use Neo's opt-out on all
    # controls, including transient prompt, result, editor, and status fields.
    for component in ui.blocks.values():
        component.do_not_save_to_config = True

    return [(ui, "Prompt Refiner", "prompt_refiner")]


script_callbacks.on_ui_tabs(on_ui_tabs)
