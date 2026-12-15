"""The voice model's per-step work, recorded once on the GPU and replayed.

Every 80 ms of speech needs ten flow steps through eight small layers: about
two thousand tiny GPU operations that Python used to issue one at a time,
which took far longer than the arithmetic. A CUDA graph records exactly those
operations and replays them in one call. The kernels, their order and their
random numbers are the same, so the sound is the same; only the waiting goes.
"""

import torch


class Recorded:
    """``function(*tensors)`` for one fixed set of shapes, replayed as a CUDA graph."""

    def __init__(self, function, examples, pool=None):
        self.inputs = [example.clone() for example in examples]
        self.graph = torch.cuda.CUDAGraph()
        # A cast kept from outside the recording would point at freed memory.
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
            for _ in range(2):                  # lazy initialisation must not be recorded
                function(*self.inputs)
            torch.cuda.synchronize()
            with torch.cuda.graph(self.graph, pool=pool):
                self.output = function(*self.inputs)

    def fits(self, *tensors):
        return all(tensor.shape == known.shape and tensor.dtype == known.dtype
                   for tensor, known in zip(tensors, self.inputs))

    def __call__(self, *tensors):
        for known, tensor in zip(self.inputs, tensors):
            known.copy_(tensor)
        self.graph.replay()
        return self.output.clone()              # the next replay overwrites the recorded output


def record_flow(model, steps, cfg=2.0, sigma=0.25):
    """Replace ``model``'s flow sampler and one-patch aggregator with recordings.

    Anything with other shapes or settings still runs the original code.
    """
    flow, aggregator = model.flowloss, model.linear_proj_audio
    original_sample, original_aggregate = flow.sample, aggregator.forward
    width, latent, patch = model.model.config.hidden_size, model.latent_dim, model.patch_size
    kind = {"device": model.device, "dtype": torch.bfloat16}
    z = torch.zeros((1, 1, width), **kind)
    history = torch.zeros((1, model.history_patch_size, latent), **kind)
    noise = torch.zeros((1, patch, latent), **kind)
    sde_noise = torch.zeros((steps, 1, patch, latent), **kind)

    def integrate(z, history, noise, sde_noise):
        return flow.cfm.sample(noise=noise, c=z, latent_history=history, sde_noise=sde_noise,
                               cfg_scale=cfg, patch_size=patch, sigma=sigma, temperature=0)

    sampler = Recorded(integrate, (z, history, noise, sde_noise))
    aggregate = Recorded(original_aggregate, (noise,), pool=sampler.graph.pool())

    def sample(z, latent_history, scale=1.0, patch_size=1, sigma_=sigma, temperature=0, **options):
        sigma_ = options.pop("sigma", sigma_)
        if (scale, patch_size, sigma_, temperature) != (cfg, patch, sigma, 0) or not (
                z.shape == sampler.inputs[0].shape and z.dtype == torch.bfloat16
                and latent_history.shape == sampler.inputs[1].shape):
            return original_sample(z, latent_history, scale, patch_size, sigma=sigma_, temperature=temperature, **options)
        # Drawn in the sampler's own order, so a seed gives the same speech as before.
        noise = torch.randn((1, patch, latent), **kind)
        sde_noise = torch.randn((steps, 1, patch, latent), **kind)
        return sampler(z, latent_history, noise, sde_noise)

    def forward(x, mask=None):
        return aggregate(x) if mask is None and aggregate.fits(x) else original_aggregate(x, mask)

    flow.sample, aggregator.forward = sample, forward


class _Cache:
    """Marks that the keys and values live in the recorder's own buffers."""

    def __init__(self, length):
        self.length = length


class _Output:
    def __init__(self, hidden, cache):
        self.hidden_states, self.past_key_values = (hidden,), cache


def record_language(model, longest=512):
    """Replace the language model's one-token step with recordings.

    Attention looks back over a growing number of tokens, so it cannot be
    recorded at a fixed shape: each layer is split there, and only attention
    itself is still issued one at a time. The unused word prediction over the
    whole vocabulary is left out. The first pass over the prompt is unchanged,
    and speech that outgrows ``longest`` tokens goes on in the original code.
    """
    from types import SimpleNamespace
    from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb, repeat_kv
    language, core = model.model, model.model.model
    original, layers, config = language.forward, core.layers, language.config
    heads, shared = config.num_attention_heads, config.num_key_value_heads
    size = config.hidden_size // heads
    kind = {"device": model.device, "dtype": torch.bfloat16}
    keys = [torch.zeros((1, heads, longest, size), **kind) for _ in layers]
    values = [torch.zeros((1, heads, longest, size), **kind) for _ in layers]
    token = torch.zeros((1, 1, config.hidden_size), **kind)
    position = torch.zeros(1, dtype=torch.long, device=model.device)
    attended = torch.zeros((1, heads, 1, size), **kind)
    kept = SimpleNamespace()

    def ask(index, hidden):
        """Up to the query of layer ``index``; its key and value go into the buffers."""
        attention = layers[index].self_attn
        kept.residual = hidden
        hidden = layers[index].input_layernorm(hidden)
        query = attention.q_proj(hidden).view(1, 1, heads, size).transpose(1, 2)
        key = attention.k_proj(hidden).view(1, 1, shared, size).transpose(1, 2)
        value = attention.v_proj(hidden).view(1, 1, shared, size).transpose(1, 2)
        query, key = apply_rotary_pos_emb(query, key, *kept.rotary)
        keys[index].index_copy_(2, position, repeat_kv(key, heads // shared))
        values[index].index_copy_(2, position, repeat_kv(value, heads // shared))
        return query

    def begin():
        kept.rotary = core.rotary_emb(token, position[None])
        return ask(0, token)

    def after(index):
        """From the attention result of layer ``index`` to the next layer's query."""
        layer = layers[index]
        hidden = layer.self_attn.o_proj(attended.transpose(1, 2).contiguous().view(1, 1, config.hidden_size))
        hidden = kept.residual + hidden
        hidden = hidden + layer.mlp(layer.post_attention_layernorm(hidden))
        return ask(index + 1, hidden) if index + 1 < len(layers) else core.norm(hidden)

    parts = [begin] + [lambda index=index: after(index) for index in range(len(layers))]
    graphs, outputs, pool = [], [], None
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
        for part in parts:
            part()                              # lazy initialisation must not be recorded
        torch.cuda.synchronize()
        for part in parts:
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, pool=pool):
                outputs.append(part())
            pool = pool or graph.pool()
            graphs.append(graph)

    def forward(inputs_embeds=None, position_ids=None, past_key_values=None, **options):
        if not isinstance(past_key_values, _Cache):
            result = original(inputs_embeds=inputs_embeds, position_ids=position_ids, past_key_values=past_key_values,
                              num_logits_to_keep=1, **options)
            length = inputs_embeds.shape[1]
            if past_key_values is not None or inputs_embeds.shape[0] != 1 or length >= longest:
                return result
            for index, (key, value) in enumerate(result.past_key_values):
                keys[index][:, :, :length] = repeat_kv(key, heads // shared)
                values[index][:, :, :length] = repeat_kv(value, heads // shared)
            return _Output(result.hidden_states[-1], _Cache(length))
        length = past_key_values.length + 1
        if length > longest:
            every = heads // shared
            past = tuple((key[:, ::every].clone(), value[:, ::every].clone()) for key, value in zip(keys, values))
            return original(inputs_embeds=inputs_embeds, position_ids=position_ids, past_key_values=past,
                            num_logits_to_keep=1, **options)
        token.copy_(inputs_embeds)
        position.copy_(position_ids[0])
        graphs[0].replay()
        for index in range(len(layers)):
            attended.copy_(torch.nn.functional.scaled_dot_product_attention(
                outputs[index], keys[index][:, :, :length], values[index][:, :, :length]))
            graphs[index + 1].replay()
        return _Output(outputs[-1].clone(), _Cache(length))

    language.forward = forward


def speed_up(model, steps):
    """Record every per-step part; True if all of it could be recorded.

    The original code stays in place for a part that could not.
    """
    done = True
    for record in (lambda: record_flow(model, steps), lambda: record_language(model)):
        try:
            record()
        except Exception as error:
            done = False
            print("not recorded:", type(error).__name__, error, flush=True)
    return done
