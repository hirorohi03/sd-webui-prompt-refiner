"""CUDA graphs for standalone and Forge-managed Qwen text generation."""

from contextlib import contextmanager

import torch

from .qwen35 import HybridCache, Qwen35ForCausalLM
from .quantization import QuantLinear, graph_gemv_buffers
from .sampling import DecodePenalties


def _prompt_cache(past):
    """Expose Transformers or Forge prefill tensors without copying prompt storage."""
    if isinstance(past, HybridCache):
        return past
    source = HybridCache()
    if hasattr(past, "layers") and isinstance(past.layers, dict):
        source.kv = {i: pair[:2] for i, pair in past.layers.items()}
        source.length = past.length
        return source
    for index, layer in enumerate(past):
        source.kv[index] = layer[:2]
    source.length = source.kv[0][0].shape[2]
    return source


def _full_attention_step(model, token, cache):
    """Decode Qwen2.5-VL or Qwen3/VL using their own projections, norms and text RoPE."""
    backbone = model.model
    x = backbone.embed_tokens(token)
    cos, sin = (t.index_select(1, cache.position.flatten()) for t in cache.rope)
    dim = model.config.head_dim

    def rotate(t):
        """Rotate one token per head using the shared position frequencies."""
        left, right = t.chunk(2, dim=-1)
        return t * cos + torch.cat((-right, left), dim=-1) * sin

    for i, layer in enumerate(backbone.layers):
        attn = layer.self_attn
        h = layer.input_layernorm(x)
        q = attn.q_proj(h).view(1, -1, 1, dim)
        k = attn.k_proj(h).view(1, -1, 1, dim)
        v = attn.v_proj(h).view(1, -1, 1, dim)
        if getattr(attn, "q_norm", None) is not None:
            q, k = attn.q_norm(q), attn.k_norm(k)
        keys, values = cache.kv[i]
        keys.index_copy_(2, cache.position.flatten(), rotate(k))
        values.index_copy_(2, cache.position.flatten(), v)
        # All queries have the same position. Group them by KV head without
        # expanding either cache to the full number of query heads.
        grouped = rotate(q).reshape(1, keys.shape[1], -1, dim)
        out = torch.nn.functional.scaled_dot_product_attention(
            grouped, keys, values, attn_mask=cache.mask
        )
        x = x + attn.o_proj(out.reshape(1, 1, -1))
        x = x + layer.mlp(layer.post_attention_layernorm(x))
    return model.lm_head(backbone.norm(x))


class StaticCache(HybridCache):
    """Keep graph addresses stable while replacing all request-specific state."""

    static = True

    def __init__(self, source, capacity, device, model):
        """Allocate fixed attention storage and select compatible DeltaNet kernels."""
        super().__init__()
        self.capacity = capacity
        self.slots = torch.arange(capacity, device=device)
        self.position = self.slots[:1].clone().view(1, 1)
        if not source.conv and hasattr(model, "text_rope"):
            self.rope = model.text_rope(self.slots)
        elif not isinstance(model, Qwen35ForCausalLM) and not source.conv:
            # Keep Transformers' rotary frequency matmul outside graph capture.
            self.rope = model.model.rotary_emb(source.kv[0][0], self.slots[None, :])
        for i, pair in source.kv.items():
            self.kv[i] = tuple(t.new_zeros((*t.shape[:2], capacity, t.shape[3])) for t in pair)
        self.conv = {i: torch.empty_like(t, memory_format=torch.contiguous_format)
                     for i, t in source.conv.items()}
        self.recurrent = {i: torch.empty_like(t, memory_format=torch.contiguous_format)
                          for i, t in source.recurrent.items()}
        self.fused = None
        self.pending = {}
        self.constants = {}
        c = model.config
        try:
            from comfy_kitchen import gated_delta
            if (self.conv and c.linear_conv_kernel_dim == 4
                    and c.linear_key_head_dim == c.linear_value_head_dim == 128
                    and gated_delta.is_available(device)
                    and all(isinstance(p, torch.nn.Linear)
                            for i in self.conv for p in (model.model.layers[i].linear_attn.in_proj_a,
                                                        model.model.layers[i].linear_attn.in_proj_b))):
                self.fused = gated_delta
        except (ImportError, AttributeError, OSError, RuntimeError):
            pass
        if self.fused:
            for i, history in self.conv.items():
                layer = model.model.layers[i].linear_attn
                self.constants[i] = (layer.dt_bias.float(), -layer.A_log.float().exp(),
                                     layer.norm.weight.to(history.dtype))
        self.reset(source)

    def reset(self, source):
        """Copy the new prompt into the graph, clearing unused attention slots."""
        for i, pair in source.kv.items():
            for dst, src in zip(self.kv[i], pair):
                dst[:, :, :source.length].copy_(src)
                dst[:, :, source.length:].zero_()
        for i in self.conv:
            self.conv[i].copy_(source.conv[i])
            self.recurrent[i].copy_(source.recurrent[i])
        self.position.fill_(source.length)
        if self.pending:
            for tensor in self.kv[-1]:
                tensor.zero_()
            self.draft_mask.zero_()
            self.accept.zero_()
            for conv, state in self.pending.values():
                conv.zero_()
                state.zero_()

    def enable_pairs(self, hidden):
        """Allocate draft KV and speculative states without modifying committed history."""
        self.kv[-1] = tuple(torch.zeros_like(t) for t in next(iter(self.kv.values())))
        self.draft_mask = torch.zeros_like(self.slots, dtype=torch.bool)
        self.accept = torch.zeros((), device=hidden.device, dtype=torch.bool)
        self.hidden = hidden.clone()
        self.pending = {i: (torch.zeros_like(self.conv[i]), torch.zeros_like(self.recurrent[i]))
                        for i in self.conv}

    def delta(self, layer, x):
        """Run native depthwise convolution and the fused FP32 state update."""
        i = layer.index
        proj, z = layer.in_proj_qkv(x), layer.in_proj_z(x)
        conv, state = self.conv[i], self.recurrent[i]
        bias, decay, norm = self.constants[i]

        def update(row, history, recurrent):
            """Advance one row, leaving the verified prefix available on rejection."""
            mixed = self.fused.deltanet_conv_step(
                proj[:, row:row + 1], history, layer.conv1d.weight
            )
            return self.fused.gated_delta_decode_fused(
                mixed, x[:, row:row + 1], layer.in_proj_a.weight, layer.in_proj_b.weight,
                bias, decay, recurrent,
                layer.key_dim, layer.config.linear_num_key_heads,
                layer.config.linear_key_head_dim ** -0.5, z[:, row:row + 1],
                norm, layer.norm.eps,
            )

        if self.pending:
            next_conv, next_state = self.pending[i]
            torch.where(self.accept, next_conv, conv, out=conv)
            torch.where(self.accept, next_state, state, out=state)
        out = update(0, conv, state)
        if self.pending:
            second = update(1, next_conv.copy_(conv), next_state.copy_(state))
            out = torch.cat((out, second), dim=1)
        return layer.out_proj(out.flatten(2))


def _draft_projection(head):
    """Share the first 64K output rows for proposals only, leaving target sampling intact."""
    limit = 65536
    if (isinstance(head, QuantLinear) and head.weight.dtype == torch.int8
            and head.scale_layout == "row" and head.out_features > limit and head.bias is None):
        return QuantLinear(head.weight[:limit], head.scale[:limit], head.group_size,
                           autotune_int8=False)
    return head


class DecodeGraph:
    """Capture a single decoder step and reuse it across prompts on the same model."""

    @staticmethod
    @contextmanager
    def _skip_offload_sync():
        """Forge manual-cast ops wait on the offload stream; capture forbids that.

        weights_manual_cast unconditionally calls memory_management.sync_stream,
        and a capturing stream may only wait on captured events
        (cudaErrorStreamCaptureIsolation). The borrowed shared-mode weights are
        already resident, so the barrier is a no-op here and can be skipped.
        """
        from backend import memory_management

        original = memory_management.sync_stream

        def patched(device, stream=None):
            if stream is not None:
                return None
            return original(device, stream)

        memory_management.sync_stream = patched
        try:
            yield
        finally:
            memory_management.sync_stream = original

    def __init__(self, model, source, capacity, device, hidden=None):
        """Warm up kernels on a side stream before recording a fixed-shape forward."""
        cache = self.cache = StaticCache(source, capacity, device, model)
        self.token = torch.zeros((1, 1), dtype=torch.long, device=device)
        self.draft = None
        if hidden is not None:
            from .mtp import DraftHead
            if not cache.fused:
                raise ValueError("MTP requires fused DeltaNet")
            self.draft = DraftHead.load(model, device)
            self.projection = _draft_projection(model.lm_head)
            cache.enable_pairs(hidden)
            self.guess = torch.empty_like(self.token)
            self.states = hidden.new_empty((1, 2, hidden.shape[-1]))
        rows = 2 if self.draft is not None else 1
        self.logits = torch.empty((rows, model.config.vocab_size), device=device, dtype=torch.float32)
        mask = torch.empty((rows, capacity), device=device, dtype=torch.bool)

        def step():
            """Update attention state and advance the device-side token position."""
            tokens, positions = self.token, cache.position
            if self.draft is not None:
                cache.draft_mask.index_fill_(0, positions.flatten(), True)
                cache.mask = cache.draft_mask.view(1, -1)
                draft = self.draft(model.model.embed_tokens(tokens), cache.hidden, positions, cache)
                torch.argmax(self.projection(draft), dim=-1, out=self.guess)
                tokens = torch.cat((tokens, self.guess), dim=1)
                positions = positions + cache.slots[:2]
            cache.mask = torch.le(cache.slots, positions.view(-1, 1), out=mask)
            if hasattr(model, "hybrid_step") and cache.conv:
                logits = model.hybrid_step(tokens, cache)
            elif isinstance(model, Qwen35ForCausalLM):
                result = model(tokens, position_ids=positions, past_key_values=cache,
                               output_hidden_states=self.draft is not None)
                logits = result.logits
            else:
                logits = _full_attention_step(model, tokens, cache)
            if self.draft is not None:
                self.states.copy_(result.hidden_states[0])
            else:
                cache.position.add_(1)
            self.logits.copy_(logits[0])

        self.buffers = {} if torch.cuda.get_allocator_backend() == "cudaMallocAsync" else None
        handle = graph_gemv_buffers.set(self.buffers)
        try:
            self._capture(step, device, source.length)
        finally:
            graph_gemv_buffers.reset(handle)

    def _capture(self, step, device, length):
        """Warm up and capture on a side stream using the same stable buffers."""
        # Surface any latched asynchronous error here, before capture starts, so
        # the failure names the offending kernel instead of surfacing later as
        # cudaErrorStreamCaptureInvalidated.
        torch.cuda.synchronize(device)
        stream = torch.cuda.Stream(device=device)
        stream.wait_stream(torch.cuda.current_stream(device))
        with torch.cuda.stream(stream):
            for _ in range(2):
                self.cache.position.fill_(length)
                step()
            self.cache.position.fill_(length)
        torch.cuda.current_stream(device).wait_stream(stream)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=stream, capture_error_mode="thread_local"):
            with self._skip_offload_sync():
                step()

    def run(self, token, position=None, accepted=False):
        """Replay the recorded decoder with one input token."""
        self.token.copy_(token)
        if self.draft is not None:
            self.cache.position.fill_(position)
            self.cache.accept.fill_(accepted)
        self.graph.replay()
        return self.logits[:1]


def _processors(options):
    """Build the standard sampling filters applied after incremental penalties."""
    from transformers import (TemperatureLogitsWarper,
                              TopKLogitsWarper, TopPLogitsWarper, MinPLogitsWarper)
    processors = []
    if options["do_sample"]:
        if options["temperature"] != 1:
            processors.append(TemperatureLogitsWarper(options["temperature"]))
        if options["top_k"]:
            processors.append(TopKLogitsWarper(options["top_k"]))
        if options["top_p"] < 1:
            processors.append(TopPLogitsWarper(options["top_p"]))
        if options["min_p"]:
            processors.append(MinPLogitsWarper(options["min_p"]))
    return processors


def _prepare(model, ids, limit, mtp=False):
    """Prefill eagerly and reuse a bounded graph for this model and context size."""
    needed = ids.shape[1] + limit
    graph = getattr(model, "_pr_graph", None)
    if graph is not None and (graph.cache.capacity < needed or (graph.draft is not None) != mtp):
        model._pr_graph = graph = None
    output = model(ids, use_cache=True, logits_to_keep=1, output_hidden_states=mtp)
    source = _prompt_cache(output.past_key_values)
    hidden = output.hidden_states[0] if mtp else None
    if graph is None:
        paired = [m for m in model.modules() if mtp and isinstance(m, QuantLinear)]
        try:
            for layer in paired:
                layer.verify_pair = True
            view = model.graph_view() if hasattr(model, "graph_view") else model
            graph = DecodeGraph(view, source, (needed + 255) // 256 * 256, ids.device, hidden)
            if view is not model:
                graph.view = view
                graph.cache.reset(source)
                probe = output.logits[:, -1].argmax(-1, keepdim=True)
                check = graph.run(probe)
                # The eager step replaces recurrent entries. Preserve prefill references.
                if isinstance(output.past_key_values, HybridCache):
                    from copy import copy
                    source = copy(source)
                    source.kv, source.conv, source.recurrent = (
                        source.kv.copy(), source.conv.copy(), source.recurrent.copy())
                reference = model(probe, past_key_values=output.past_key_values).logits[:, -1].float()
                error = (check - reference).norm() / reference.norm().clamp_min(1e-6)
                if not error.item() < 0.03:
                    raise ValueError(f"Forge graph logits differ from eager execution ({error.item():.3g})")
        finally:
            for layer in paired:
                layer.verify_pair = False
        model._pr_graph = graph
    graph.cache.reset(source)
    if graph.draft is not None:
        graph.cache.hidden.copy_(hidden)
    return graph, output.logits[:, -1].float()


def _gguf_ready(model):
    """Keep Neo's CPU-backed unpackers outside capture unless all kernels passed."""
    if not getattr(model, "_pr_gguf_layers", 0):
        return True
    from .quantization import GGUFLinear
    layers = [m for m in model.modules() if isinstance(m, GGUFLinear)]
    return bool(layers) and all(m.prepare(model._pr_gguf_dtype) for m in layers)


def generate(model, enc, options, stopping, mode="Auto"):
    """Stream eligible CUDA Qwen models or fall back before emitting any output."""
    ids = enc["input_ids"]
    limit = options["max_new_tokens"]
    supported = hasattr(model, "graph_view") or isinstance(model, Qwen35ForCausalLM) or getattr(model, "_pr_profile", {}).get(
        "family") in ("Qwen3", "Qwen3-VL", "Qwen2.5-VL")
    # Neo's GGUF unpackers can create CPU constants during capture. A failed
    # capture can abort cudaMallocAsync even after Python catches the error.
    eligible = (mode != "Transformers" and supported
                and not getattr(model, "_pr_skip_graph", False)
                and ids.is_cuda and ids.shape[0] == 1
                and 1 < limit and ids.shape[1] + limit <= 8192
                and getattr(model, "_pr_graph_failed", None) != mode
                and all(t.device == ids.device for t in model.parameters())
                and all(t.device == ids.device for t in model.buffers())
                and ("attention_mask" not in enc or bool(enc["attention_mask"].all()))
                and _gguf_ready(model))
    if eligible:
        try:
            with torch.cuda.device(ids.device):
                processors = _processors(options)
                penalties = DecodePenalties(ids, model.config.vocab_size, options)
                stop_strings = None
                if options.get("stop_strings"):
                    from transformers import StopStringCriteria
                    stop_strings = StopStringCriteria(options["tokenizer"], options["stop_strings"])
                    history = ids.new_empty((1, ids.shape[1] + limit))
                    history[:, :ids.shape[1]].copy_(ids)
                mtp = mode == "MTP (experimental)" and hasattr(model, "_pr_mtp_path")
                graph, scores = _prepare(model, ids, limit, mtp)
        except (RuntimeError, ValueError, ImportError, TypeError, AttributeError, OSError, KeyError, AssertionError) as exc:
            print(f"[Prompt Refiner] CUDA decode unavailable, using Transformers: {exc}", flush=True)
            import traceback

            traceback.print_exc()
            if hasattr(model, "graph_view"):
                model._pr_route = "Forge managed fallback"
            model._pr_graph = None
            model._pr_graph_failed = mode
            eligible = False
    if not eligible:
        model._pr_graph = None
        model.generate(**enc, **options)
        return "Transformers"

    streamer = options["streamer"]
    streamer.put(ids)
    eos = options["eos_token_id"] or ()
    verifying = accepted = False
    hits = attempts = 0
    for offset in range(limit):
        if stopping():
            break
        end = ids.shape[1] + offset
        scores = penalties.apply(scores)
        for process in processors:
            scores = process(ids, scores)
        token = (torch.multinomial(scores.softmax(-1), 1) if options["do_sample"]
                 else scores.argmax(-1, keepdim=True))
        penalties.record(token)
        if verifying:
            pair = torch.cat((token, graph.guess), dim=1).cpu()
            value = pair[:, :1]
            accepted = value.item() == pair[0, 1].item()
            attempts += 1
            hits += int(accepted)
            row = int(accepted)
            graph.cache.hidden.copy_(graph.states[:, row:row + 1])
        else:
            value = token.cpu()
        streamer.put(value)
        if stop_strings is not None:
            history[:, end:end + 1].copy_(token)
            if bool(stop_strings(history[:, :end + 1], None).item()):
                break
        if value.item() in eos or offset + 1 == limit or stopping():
            break
        if verifying and accepted:
            scores = graph.logits[1:]
            verifying = False
        else:
            scores = graph.run(token, end, accepted)
            verifying = graph.draft is not None
    streamer.end()
    mode = "CUDA graph" + (" + Comfy-Kitchen DeltaNet" if graph.cache.fused else "")
    return mode + (f" + MTP ({hits}/{attempts} accepted)" if graph.draft is not None else "")
