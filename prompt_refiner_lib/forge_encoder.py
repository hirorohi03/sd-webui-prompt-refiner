"""Generate text with Forge Neo's active Qwen-family encoder."""

from copy import copy
from pathlib import Path

import torch
from safetensors import SafetensorError
from transformers import GenerationMixin, PretrainedConfig, PreTrainedModel
from transformers.modeling_outputs import CausalLMOutputWithPast

from .checkpoints import open_checkpoint
from .lm_heads import MissingLMHeadError
from .models import logical_shape, profile, uses_base_completion
from .quantization import GGUFEmbedding, GGUFLinear, Int8Embedding, QuantLinear, _load_quantized
from .qwen35 import HybridCache, cached_delta_attention, cached_gated_attention


class ForgeEncoderUnavailable(RuntimeError):
    """Report a missing or incompatible active Forge encoder."""


def _projection(weight, dtype):
    """Borrow row-scaled Forge codes or a dense matrix without copying model weights."""
    if getattr(weight, "gguf_cls", None) is not None:
        op = GGUFLinear(weight)
        if not op.prepare(dtype):
            raise ValueError("unverified Forge GGUF layout")
        return op
    data = getattr(weight, "_qdata", weight)
    params = getattr(weight, "_params", None)
    if data.dtype in (torch.int8, torch.float8_e4m3fn, torch.float8_e5m2):
        scale = getattr(params, "scale", None)
        if (not data.is_contiguous() or data.shape != weight.shape or getattr(params, "transposed", False)
                or getattr(params, "block_scale", None) is not None):
            raise ValueError("unsupported Forge quantization layout")
        if scale is None:
            if data.dtype == torch.int8:
                raise ValueError("missing INT8 scale")
            scale = data.new_ones(1, dtype=torch.float32)
        if scale.numel() not in (1, data.shape[0]) or scale.device != data.device:
            raise ValueError("unsupported Forge scale")
        group = params.convrot_groupsize if getattr(params, "convrot", False) else 0
        scale = scale.float().reshape(-1).expand(data.shape[0]).contiguous()
        return QuantLinear(data, scale, group, autotune_int8=False)
    if params is not None or data.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise ValueError("unsupported Forge weight")
    op = torch.nn.Linear(data.shape[1], data.shape[0], bias=False, device="meta")
    op.weight = weight
    return op


def _borrow(module, dtype):
    """Copy only module containers and replace compatible Forge projections locally."""
    weight = getattr(module, "weight", None)
    if weight is not None and len(weight.shape) == 2 and type(module).__name__ == "Linear":
        op = _projection(weight, dtype)
        bias = getattr(module, "bias", None)
        if bias is not None:
            op.bias = torch.nn.Parameter(bias.to(dtype), requires_grad=False)
        return op
    if getattr(weight, "gguf_cls", None) is not None and type(module).__name__ != "Embedding":
        raise ValueError("unrecognized Forge GGUF module")
    view = copy(module)
    view._modules = {k: _borrow(v, dtype) if v is not None else None
                     for k, v in module._modules.items()}
    return view


class ForgeGraphView:
    """Request-local decoder sharing the resident encoder's storage under Forge's lock."""

    def __init__(self, adapter):
        """Validate residency and patches before preparing graph-only operations."""
        for module in adapter.modules():
            if (getattr(module, "weight_function", None) or getattr(module, "bias_function", None)
                    or module._forward_hooks or module._forward_pre_hooks):
                raise ValueError("dynamic Forge patches or hooks")
        dtype = adapter._compute_dtype
        self.model = _borrow(adapter.decoder, dtype)
        self.config = copy(self.model.config)
        self.dtype = dtype
        embedding = self.model.embed_tokens
        tied = _projection(embedding.weight, dtype)
        if isinstance(tied, GGUFLinear):
            embedding = GGUFEmbedding(tied.weight, dtype)
            embedding.projection = tied
            self.model.embed_tokens = embedding
        elif isinstance(tied, QuantLinear):
            self.model.embed_tokens = Int8Embedding(
                tied.weight, tied.scale, tied.group_size, dtype
            ).to(tied.weight.device)
        self.lm_head = adapter.head if adapter.head is not None else tied
        if isinstance(self.lm_head, torch.nn.Embedding):
            self.lm_head = _projection(self.lm_head.weight, dtype)
        if isinstance(self.lm_head, GGUFLinear) and not self.lm_head.prepare(dtype):
            raise ValueError("unsupported GGUF output head")
        if isinstance(adapter, ForgeQwen35ForText):
            self.config.linear_conv_kernel_dim = getattr(self.config, "conv_kernel_size", 4)
            for i, block in enumerate(self.model.layers):
                layer = getattr(block, "linear_attn", None)
                if layer is not None:
                    layer.index, layer.config = i, self.config
        count = sum(isinstance(m, (QuantLinear, GGUFLinear)) for m in self.model.modules())
        adapter._pr_route = f"Forge graph view, {count} packed projections"

    def text_rope(self, slots):
        """Use Forge's text-only frequencies in the fixed-size attention cache."""
        from backend.nn.llm.llama import precompute_freqs_cis
        c = self.config
        cos, sin, _ = precompute_freqs_cis(c.head_dim, slots[None], c.rope_theta,
                                          c.rope_scale, c.rope_dims, device=slots.device)
        return cos[:, 0].to(self.dtype), torch.cat((sin, sin), -1)[:, 0].to(self.dtype)

    def hybrid_step(self, tokens, cache):
        """Decode a Qwen3.5 token with static KV storage and optional fused recurrence."""
        x = self.model.embed_tokens(tokens).to(self.dtype)
        for i, block in enumerate(self.model.layers):
            h = block.input_layernorm(x)
            layer = getattr(block, "linear_attn", None)
            if layer is None:
                update = cached_gated_attention(block.self_attn, h, cache.position, self.config, i, cache)
            elif cache.fused:
                update = cache.delta(layer, h)
            else:
                out, gate = cached_delta_attention(layer, h, self.config, i, cache)
                update = layer.out_proj((layer.norm(out) * torch.nn.functional.silu(gate)).flatten(2))
            x = x + update
            x = x + block.mlp(block.post_attention_layernorm(x))
        return self.lm_head(self.model.norm(x))


class ForgeKVCache:
    """Keep the Forge attention layers' KV state for a single generation."""

    def __init__(self):
        """Start with no cached tokens or attention state."""
        self.length = 0
        self.layers = {}

    def get_seq_length(self):
        """Return the number of tokens already processed."""
        return self.length


class ForgeQwenForText(PreTrainedModel, GenerationMixin):
    """Expose last-token logits to Transformers without constructing another decoder."""

    cache_type = ForgeKVCache

    def graph_view(self):
        """Build a temporary view only after Forge has placed the encoder."""
        return ForgeGraphView(self)

    def __init__(self, encoder, device, head=None, decoder=None):
        """Borrow the Forge encoder and enable cached text generation."""
        config = encoder.model.config
        super().__init__(PretrainedConfig(
            vocab_size=config.vocab_size,
            # The MOSS-Image extension's 9B config leaves out the text context limit.
            max_position_embeddings=getattr(config, "max_position_embeddings", 262144),
            use_cache=True,
        ))
        self.encoder = encoder
        self.head = head
        # A LoRA merge rebinds this to a borrowed copy; it defaults to the
        # resident decoder so shared mode keeps borrowing Forge's weights.
        self.decoder = decoder if decoder is not None else encoder.model
        self._execution_device = device
        weight = encoder.get_input_embeddings().weight
        self._compute_dtype = weight.dtype
        if self._compute_dtype not in (torch.float32, torch.float16, torch.bfloat16):
            self._compute_dtype = torch.float32 if device.type == "cpu" else torch.float16

    @property
    def device(self):
        """Report Forge's execution device even when some weights are offloaded."""
        return self._execution_device

    @classmethod
    def _supports_default_dynamic_cache(cls):
        """Use Forge's layer cache format in place of Transformers' default."""
        return False

    def prepare_inputs_for_generation(self, input_ids, past_key_values=None, attention_mask=None, **kwargs):
        """Pass only input tokens that the cache does not already contain."""
        if past_key_values is not None:
            input_ids = input_ids[:, past_key_values.length:]
        return dict(input_ids=input_ids, attention_mask=attention_mask, past_key_values=past_key_values,
                    use_cache=kwargs.get("use_cache", True))

    def _cached_hidden(self, input_ids, attention_mask, cache):
        """Run the existing Forge layers with absolute positions and per-layer KV state."""
        from backend.nn.llm.llama import attention_function, precompute_freqs_cis

        decoder = self.decoder
        config = decoder.config
        hidden = decoder.embed_tokens(input_ids).to(dtype=self._compute_dtype)
        end = cache.length + input_ids.shape[1]
        positions = torch.arange(cache.length, end, device=hidden.device)
        freqs = precompute_freqs_cis(
            config.head_dim, positions.unsqueeze(0), config.rope_theta, config.rope_scale,
            config.rope_dims, device=hidden.device, interleaved_mrope=getattr(config, "interleaved_mrope", False),
        )
        masked = torch.arange(end, device=hidden.device) > positions[:, None]
        masked = masked[None, None, :, :]
        if attention_mask is not None:
            masked = masked | (attention_mask[:, None, None, :] == 0)
        mask = torch.zeros_like(masked, dtype=hidden.dtype).masked_fill_(masked, torch.finfo(hidden.dtype).min / 4)
        for index, layer in enumerate(decoder.layers):
            past = cache.layers.get(index, ())
            if past and past[0].shape[2] < end:
                # Grow in blocks so Forge can append in place between allocations.
                key, value, length = past
                pad = (0, 0, 0, max(128, end - key.shape[2]))
                past = (torch.nn.functional.pad(key, pad), torch.nn.functional.pad(value, pad), length)
            hidden, cache.layers[index] = layer(
                x=hidden, attention_mask=mask, freqs_cis=freqs,
                optimized_attention=attention_function, past_key_value=past,
            )
        cache.length = end
        return decoder.norm(hidden)

    def _uncached_hidden(self, input_ids, attention_mask):
        """Return hidden states from the original Forge encoder without a cache."""
        return self.encoder(input_ids, attention_mask=attention_mask, dtype=self._compute_dtype)[0]

    def forward(self, input_ids, attention_mask=None, past_key_values=None, use_cache=None, **kwargs):
        """Project the final hidden state onto the original head or tied embeddings."""
        from backend.operations import main_stream_worker, weights_manual_cast
        from backend.operations_gguf import dequantize_tensor

        use_cache = self.config.use_cache if use_cache is None else use_cache
        cache = None
        if use_cache:
            cache = past_key_values if past_key_values is not None else self.cache_type()
        if cache is None:
            hidden = self._uncached_hidden(input_ids, attention_mask)
        else:
            hidden = self._cached_hidden(input_ids, attention_mask, cache)
        last_hidden = hidden[:, -1:, :]
        if self.head is not None:
            dtype = torch.bfloat16 if last_hidden.is_cuda and torch.cuda.is_bf16_supported() else last_hidden.dtype
            if isinstance(self.head, torch.nn.Embedding):
                weight = self.head.weight
                logits = torch.mv(weight, last_hidden.reshape(-1).to(weight.dtype)).view(1, 1, -1)
            else:
                logits = self.head(last_hidden.to(dtype))
            return CausalLMOutputWithPast(logits=logits, past_key_values=cache)

        embedding = self.encoder.get_input_embeddings()
        unpack = dequantize_tensor if getattr(embedding.weight, "gguf_cls", None) is not None else None
        weight, bias, signal = weights_manual_cast(embedding, last_hidden, weight_fn=unpack)
        with main_stream_worker(weight, bias, signal):
            # CUDA FP32 matmul can request a version counter from inference tensors.
            logits = torch.mv(weight, last_hidden.squeeze(1).squeeze(0)).view(1, 1, -1)
        return CausalLMOutputWithPast(logits=logits, past_key_values=cache)


class ForgeQwen35ForText(ForgeQwenForText):
    """Run cached hybrid generation with Qwen3.5 weights managed by Forge."""

    cache_type = HybridCache

    def _uncached_hidden(self, input_ids, attention_mask):
        """Bypass MOSS-Image's diffusion projection when decoding the 4B variant."""
        if getattr(self.encoder, "projection", None) is not None:
            decoder = self.decoder
            return decoder(decoder.embed_tokens(input_ids).to(dtype=self._compute_dtype))
        return super()._uncached_hidden(input_ids, attention_mask)

    def _cached_hidden(self, input_ids, attention_mask, cache):
        """Run gated attention and DeltaNet recurrence with the borrowed decoder."""
        if cache.length == 0 and attention_mask is not None and not bool(attention_mask.all()):
            raise ValueError("Shared Qwen3.5 refinement requires an unpadded text prompt.")
        decoder = self.decoder
        config = decoder.config
        hidden = decoder.embed_tokens(input_ids).to(dtype=self._compute_dtype)
        end = cache.length + input_ids.shape[1]
        positions = torch.arange(cache.length, end, device=hidden.device).unsqueeze(0)
        for index, layer in enumerate(decoder.layers):
            x = layer.input_layernorm(hidden)
            attention = getattr(layer, "linear_attn", None)
            if attention is not None:
                out, gate = cached_delta_attention(attention, x, config, index, cache)
                update = attention.norm(out) * torch.nn.functional.silu(gate)
                update = attention.out_proj(update.reshape(*x.shape[:2], attention.value_dim))
            else:
                update = cached_gated_attention(layer.self_attn, x, positions, config, index, cache)
            hidden = hidden + update
            hidden = hidden + layer.mlp(layer.post_attention_layernorm(hidden))
        cache.length = end
        return decoder.norm(hidden)


def _find_encoder_file(paths, family, config):
    """Identify a unique Forge-selected encoder using its checkpoint profile."""
    matches = []
    for path in dict.fromkeys(paths):
        if path.suffix.lower() not in (".safetensors", ".gguf"):
            continue
        try:
            with open_checkpoint(path) as source:
                resolved = profile(source, path)
                heads = [key for key in source.keys() if key.endswith("lm_head.weight")]
        except (OSError, ValueError, KeyError, SafetensorError):
            continue
        if resolved["family"] == family and all(
            resolved[key] == getattr(config, key) for key in ("hidden_size", "vocab_size", "num_hidden_layers")
        ):
            matches.append((path, resolved, heads))
    return matches[0] if len(matches) == 1 else (None, None, [])


def _load_head(path, key, config, device):
    """Read the selected language projection into CPU memory in its inference layout."""
    with open_checkpoint(path) as source:
        keys = set(source.keys())
        shape = (config.vocab_size, config.hidden_size)
        if logical_shape(source, keys, key) != shape:
            raise ForgeEncoderUnavailable(f"LM head {path.name} does not match vocabulary/hidden size {shape}.")
        dtype = torch.float32 if device.type == "cpu" else torch.bfloat16
        if source.is_gguf:
            packed = source.packed(key, dtype)
            if packed is not None:
                permutation = getattr(source, "input_permutations", {}).get(key)
                return GGUFLinear(packed, permutation)
        else:
            quant = _load_quantized(source, keys, key)
            if isinstance(quant, tuple):
                quant = QuantLinear(*quant, autotune_int8=False)
            if quant is not None:
                return quant
        return torch.nn.Embedding.from_pretrained(source.get_tensor(key).to(dtype=dtype))


def _is_moss_extension_qwen35(encoder, config):
    """Recognize the MOSS-Image extension's 4B and 9B language decoders."""
    cls = type(encoder)
    return (
        cls.__module__ == "forge_moss.native.qwen35"
        and cls.__name__ == "Qwen35TextModel"
        and (config.vocab_size, config.num_hidden_layers) == (248320, 32)
        and (config.hidden_size, config.intermediate_size) in ((2560, 9216), (4096, 12288))
    )


@torch.inference_mode()
def load_active_encoder(lm_choice, pick_head):
    """Borrow and place a supported encoder in the same inference mode as Forge."""
    from backend import memory_management
    from backend.nn.llm import llama
    from modules.sd_models import model_data

    image_model = model_data.get_sd_model()
    clip = getattr(getattr(image_model, "forge_objects", None), "clip", None)
    if clip is None or model_data.forge_hash != str(model_data.forge_loading_parameters):
        raise ForgeEncoderUnavailable("Generate an image in Forge Neo with a supported checkpoint to activate its encoder, then retry.")

    # Tying follows the exact decoder config, including for slots with multiple sizes.
    for slot, config_name, family, name, tied in (
        ("qwen3", "Qwen3_4BConfig", "Qwen3", "Qwen3 4B", True),
        ("qwen3_06b", "Qwen3_06BConfig", "Qwen3", "Qwen3 0.6B", True),
        ("qwen3vl_4b", "Qwen3VL_4BConfig", "Qwen3-VL", "Qwen3-VL 4B", True),
        ("qwen3", "Qwen3_8BConfig", "Qwen3", "Qwen3 8B", False),
        ("qwen3vl_8b", "Qwen3VL_8BConfig", "Qwen3-VL", "Qwen3-VL 8B", False),
        ("qwen25_7b", "Qwen25_7BVLI_Config", "Qwen2.5-VL", "Qwen2.5-VL 7B", False),
        ("qwen35_9b", "Qwen35_9BConfig", "Qwen3.5", "Qwen3.5 9B", False),
    ):
        encoder = getattr(clip.cond_stage_model, slot, None)
        decoder = getattr(encoder, "model", None)
        config = getattr(decoder, "config", None)
        if type(config) is getattr(llama, config_name, None):
            break
        if slot == "qwen35_9b" and _is_moss_extension_qwen35(encoder, config):
            if config.hidden_size == 2560:
                name, tied = "Qwen3.5 4B", True
            break
    else:
        raise ForgeEncoderUnavailable("The active Forge encoder is unsupported in shared mode. See the supported profiles in the README.")
    tokenizer = getattr(clip.tokenizer, slot, None)
    if tokenizer is None:
        raise ForgeEncoderUnavailable(f"Forge did not expose a tokenizer for the active {name} encoder.")

    paths = [Path(path) for path in model_data.forge_loading_parameters.get("additional_modules", ())]
    config = decoder.config
    head_path, head_key = None, "lm_head.weight"
    if not tied:
        if lm_choice and lm_choice != "Auto":
            head_path = pick_head(lm_choice, None, config.vocab_size, config.hidden_size)
        else:
            path, resolved, keys = _find_encoder_file(paths, family, config)
            if len(keys) == 1:
                head_path, head_key = path, keys[0]
            elif path is not None:
                head_path = pick_head("Auto", path, config.vocab_size, config.hidden_size, resolved)
        if head_path is None:
            raise MissingLMHeadError(family)

    device = torch.device(clip.patcher.load_device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    head = _load_head(head_path, head_key, config, device) if head_path is not None else None
    if head is None or device.type == "cpu":
        memory_management.load_model_gpu(clip.patcher)
    else:
        head_bytes = sum(tensor.numel() * tensor.element_size() for tensor in (*head.parameters(), *head.buffers()))
        # Reserve the projection on top of Forge's usual execution budget.
        execution_bytes = memory_management.minimum_inference_memory() - memory_management.extra_reserved_memory()
        memory_management.load_models_gpu([clip.patcher], memory_required=head_bytes + execution_bytes)
        head.to(device)
    adapter = ForgeQwen35ForText if family == "Qwen3.5" else ForgeQwenForText
    model = adapter(encoder, device, head)
    base_completion = uses_base_completion(family, config.hidden_size, *paths)
    sources = " ".join(map(str, paths))
    checkpoint = image_model.sd_checkpoint_info.name
    details = f"Forge Neo shared {name}; image checkpoint: {checkpoint}; KV cache enabled"
    if head_path is not None:
        details += f"; output head: {head_path.name}"
    if base_completion:
        details += "; base-model completion template"
    return model, tokenizer, family, details, sources, base_completion
