"""Read a local Qwen3-ASR checkpoint with transformers for reference comparisons."""

import json
import os

import torch
from safetensors.torch import load_file
from transformers import Qwen3ASRConfig, Qwen3ASRForConditionalGeneration

# The checkpoint names its weights as qwen-asr's model does, under `thinker.`; transformers' -hf repositories hold the
# same tensors under the names of transformers' implementation.
RENAMES = (
    ("thinker.audio_tower.proj1.", "model.multi_modal_projector.linear_1."),
    ("thinker.audio_tower.proj2.", "model.multi_modal_projector.linear_2."),
    ("thinker.audio_tower.", "model.audio_tower."),
    ("thinker.model.", "model.language_model."),
    ("thinker.lm_head.", "lm_head."),
)
AUDIO_KEYS = ("num_mel_bins", "encoder_layers", "encoder_attention_heads", "encoder_ffn_dim", "d_model",
              "activation_function", "scale_embedding", "n_window", "n_window_infer", "output_dim", "downsample_hidden_size")
TEXT_KEYS = ("vocab_size", "hidden_size", "intermediate_size", "num_hidden_layers", "num_attention_heads",
             "num_key_value_heads", "head_dim", "hidden_act", "max_position_embeddings", "rms_norm_eps", "attention_bias",
             "tie_word_embeddings")


def rename(key):
    for old, new in RENAMES:
        if key.startswith(old):
            return new + key[len(old):]
    raise SystemExit(f"the checkpoint holds {key}, which no name of transformers' implementation matches")


def load_model(pin, folder):
    """transformers' model with the checkpoint's configuration and weights."""
    thinker = json.load(open(os.path.join(folder, "config.json"), encoding="utf-8"))["thinker_config"]
    audio, text = thinker["audio_config"], thinker["text_config"]
    # transformers' text model runs plain RoPE where qwen-asr's runs interleaved M-RoPE; with the same position in all
    # three sections, as get_rope_index() gives every token of an audio-and-text prompt, the two are the same.
    assert sum((text.get("rope_parameters") or text["rope_scaling"])["mrope_section"]) * 2 == text["head_dim"]
    config = Qwen3ASRConfig(
        audio_config={"model_type": "qwen3_asr_encoder", **{key: audio[key] for key in AUDIO_KEYS},
                      "max_position_embeddings": audio["max_source_positions"]},
        text_config={"model_type": "qwen3", **{key: text[key] for key in TEXT_KEYS},
                     "rope_parameters": {"rope_type": "default", "rope_theta": text["rope_theta"]}},
        audio_token_id=thinker["audio_token_id"],
        tie_word_embeddings=text["tie_word_embeddings"],
    )
    model = Qwen3ASRForConditionalGeneration(config).float().eval()
    state = {}
    for name in pin["weights"]:
        state.update((rename(key), value) for key, value in load_file(os.path.join(folder, name)).items())
    if text["tie_word_embeddings"]:
        assert torch.equal(state["lm_head.weight"], state["model.language_model.embed_tokens.weight"])
    model.load_state_dict(state, strict=True)
    assert (model.lm_head.weight is model.model.language_model.embed_tokens.weight) == text["tie_word_embeddings"]
    return model, audio
