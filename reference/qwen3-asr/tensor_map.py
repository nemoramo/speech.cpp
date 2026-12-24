"""Map the Qwen3-ASR audio tower, projector and decoder into speech.cpp."""

import numpy as np


def write_weights(audio, text, weight, add):
    a = "thinker.audio_tower."
    for i in (1, 2, 3):
        add(f"enc.conv.{i}.weight", weight(f"{a}conv2d{i}.weight"))
        add(f"enc.conv.{i}.bias", weight(f"{a}conv2d{i}.bias"))
    add("enc.conv_out.weight", weight(a + "conv_out.weight"))
    for i in range(audio["encoder_layers"]):
        s, d = f"{a}layers.{i}.", f"enc.blk.{i}."
        for source, target in (("self_attn_layer_norm", "attn_norm"), ("self_attn.q_proj", "attn_q"), ("self_attn.k_proj", "attn_k"),
                               ("self_attn.v_proj", "attn_v"), ("self_attn.out_proj", "attn_out"), ("final_layer_norm", "ffn_norm"),
                               ("fc1", "ffn_up"), ("fc2", "ffn_down")):
            add(d + target + ".weight", weight(s + source + ".weight"))
            add(d + target + ".bias", weight(s + source + ".bias"))
    add("enc.norm.weight", weight(a + "ln_post.weight"))
    add("enc.norm.bias", weight(a + "ln_post.bias"))
    for i in (1, 2):
        add(f"proj.{i}.weight", weight(f"{a}proj{i}.weight"))
        add(f"proj.{i}.bias", weight(f"{a}proj{i}.bias"))

    t = "thinker.model."
    embeddings = weight(t + "embed_tokens.weight")
    add("dec.token_embd", embeddings)
    head = weight("thinker.lm_head.weight")
    if text["tie_word_embeddings"]:
        if not np.array_equal(embeddings, head):
            raise ValueError("The checkpoint requests tied weights but has two different matrices.")
    else:
        add("dec.output", head)
    del head, embeddings
    for i in range(text["num_hidden_layers"]):
        s, d = f"{t}layers.{i}.", f"dec.blk.{i}."
        for source, target in (("input_layernorm", "attn_norm"), ("post_attention_layernorm", "ffn_norm"), ("self_attn.q_proj", "attn_q"),
                               ("self_attn.k_proj", "attn_k"), ("self_attn.v_proj", "attn_v"), ("self_attn.o_proj", "attn_o"),
                               ("self_attn.q_norm", "attn_q_norm"), ("self_attn.k_norm", "attn_k_norm"), ("mlp.gate_proj", "ffn_gate"),
                               ("mlp.up_proj", "ffn_up"), ("mlp.down_proj", "ffn_down")):
            add(d + target, weight(s + source + ".weight"))
    add("dec.norm", weight(t + "norm.weight"))
