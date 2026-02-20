from ..configuration_utils import PreTrainedConfig


def estimate_model_size(config: PreTrainedConfig) -> dict:
    """Estimate total parameters and memory from a config (without loading weights).

    Returns ``{"total_params": int, "memory_mb_fp32": float, "memory_mb_fp16": float}``.
    """
    hidden = getattr(config, "hidden_size", 768)
    layers = getattr(config, "num_hidden_layers", 12)
    intermediate = getattr(config, "intermediate_size", hidden * 4)
    vocab = getattr(config, "vocab_size", 30522)
    heads = getattr(config, "num_attention_heads", 12)

    # Embedding layer
    embed_params = vocab * hidden  # token embeddings
    max_pos = getattr(config, "max_position_embeddings", 512)
    embed_params += max_pos * hidden  # position embeddings
    type_vocab = getattr(config, "type_vocab_size", 0)
    embed_params += type_vocab * hidden  # token type embeddings

    # Each transformer layer: self-attention + FFN + layer norms
    attn_params = 4 * hidden * hidden  # Q, K, V, output projections
    ffn_params = hidden * intermediate + intermediate * hidden  # up + down
    ln_params = 4 * hidden  # two layer norms (weight + bias each)
    layer_params = attn_params + ffn_params + ln_params

    total_params = embed_params + layers * layer_params

    bytes_fp32 = total_params * 4
    bytes_fp16 = total_params * 2

    return {
        "total_params": total_params,
        "memory_mb_fp32": bytes_fp32 / (1024 * 1024),
        "memory_mb_fp16": bytes_fp16 / (1024 * 1024),
    }
