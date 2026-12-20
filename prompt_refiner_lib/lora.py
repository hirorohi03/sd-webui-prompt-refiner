"""Apply one LoRA file to the borrowed shared-mode decoder view.

Shared mode borrows Forge's resident encoder weights, so the LoRA merge never
touches them: it copies the decoder containers, dequantizes packed projections
when a LoRA targets them, and replaces the affected modules with dense linears
carrying the merged weights. Strength is fixed at 1.0.
"""

import re
from pathlib import Path

import torch

from modules.paths import models_path

LORA_DIR = Path(models_path) / "lora"
# Dropdown sentinel meaning "do not apply a LoRA"; kept out of list_loras().
LORA_NONE = "None"

# PEFT-style keys: <base>.lora_A[.default].weight / <base>.lora_B[.default].weight,
# or down/up-style keys: <base>.lora_down.weight / <base>.lora_up.weight.
_LORA_KEY = re.compile(r"^(?P<base>.+)\.lora_(?P<ab>[AB]|down|up)(?:\.[^.]+)?\.weight$")
_AB_ALIAS = {"down": "A", "up": "B"}


def list_loras():
    """List safetensors LoRA files under models/lora, including subfolders.

    Entries are relative POSIX paths so a file in a subfolder keeps its
    folder prefix in the dropdown and in the apply path.
    """
    if not LORA_DIR.is_dir():
        return []
    return sorted(
        path.relative_to(LORA_DIR).as_posix()
        for path in LORA_DIR.rglob("*.safetensors")
    )


def _dense_weight(module, dtype):
    """Return the module's weight as a dense tensor in the view's compute dtype."""
    from .quantization import GGUFLinear, QuantLinear

    if isinstance(module, torch.nn.Linear):
        return module.weight.detach()
    if isinstance(module, QuantLinear):
        weight = module.weight
        scale = module.scale
        if scale.numel() != weight.shape[0]:
            raise ValueError("unsupported QuantLinear scale layout for LoRA merge")
        return (weight.float() * scale.float().view(-1, 1)).to(dtype)
    if isinstance(module, GGUFLinear):
        from backend.operations_gguf import dequantize_tensor

        return dequantize_tensor(module.weight).as_subclass(torch.Tensor).to(dtype)
    raise ValueError(f"unsupported projection type for LoRA merge: {type(module).__name__}")


def _resolve(model, base):
    """Map a LoRA key stem onto a decoder module by trimming wrapper prefixes.

    Tries the full stem first, then drops leading path segments one at a time,
    so wrapper prefixes such as ``text_encoders.transformer.`` or
    ``base_model.model.`` never block a match.
    """
    parts = base.split(".")
    for start in range(len(parts)):
        name = ".".join(parts[start:])
        try:
            module = model.get_submodule(name)
        except AttributeError:
            continue
        if isinstance(module, torch.nn.Module):
            return name, module
    return None, None


def apply_lora(model, lora_path, strength=1.0, dtype=torch.float32):
    """Merge one LoRA file into a borrowed decoder view and report what applied."""
    from safetensors import safe_open

    pairs = {}
    with safe_open(str(lora_path), "pt", device="cpu") as source:
        for key in source.keys():
            match = _LORA_KEY.match(key)
            if not match:
                continue
            base, ab = match["base"], _AB_ALIAS.get(match["ab"], match["ab"])
            entry = pairs.setdefault(base, {})
            entry[ab] = source.get_tensor(key)
        applied, skipped = [], []
        for base, entry in pairs.items():
            if "A" not in entry or "B" not in entry:
                skipped.append(f"{base} (incomplete A/B pair)")
                continue
            name, module = _resolve(model, base)
            if module is None:
                skipped.append(f"{base} (no matching module)")
                continue
            if type(module).__name__ in ("Embedding", "Int8Embedding", "GGUFEmbedding"):
                skipped.append(f"{base} (embedding LoRAs are not supported)")
                continue
            weight = _dense_weight(module, dtype)
            delta = (entry["B"].float() @ entry["A"].float()) * strength
            merged = (weight.float() + delta.to(weight.device)).to(dtype)
            parent_name, _, attr = name.rpartition(".")
            parent = model.get_submodule(parent_name) if parent_name else model
            bias = getattr(module, "bias", None)
            replacement = torch.nn.Linear(
                module.in_features, module.out_features, bias is not None,
                device=weight.device, dtype=dtype,
            )
            with torch.no_grad():
                replacement.weight.copy_(merged)
                if bias is not None:
                    replacement.bias.copy_(bias.to(dtype))
            setattr(parent, attr, replacement)
            applied.append(name)
    if not pairs:
        raise ValueError(f"No LoRA A/B weight pairs found in {Path(lora_path).name}.")
    return applied, skipped


def apply_shared_lora(adapter, lora_path, strength=1.0):
    """Copy the adapter's borrowed decoder, merge the LoRA, and rebind it.

    The cached decode graph from a previous refinement still references the
    old borrowed view, so drop it here: reusing it would run the unmerged
    decoder, and freeing the old view mid-capture invalidates the new one
    (cudaErrorStreamCaptureInvalidated).
    """
    from .forge_encoder import _borrow

    dtype = adapter._compute_dtype
    view = _borrow(adapter.decoder, dtype)
    applied, skipped = apply_lora(view, lora_path, strength, dtype)
    adapter.decoder = view
    adapter._pr_graph = None
    # The graph/eager verification diverges once projections are replaced by
    # merged dense linears, so keep this refinement on the eager path.
    adapter._pr_skip_graph = True
    return applied, skipped
