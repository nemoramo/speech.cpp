"""Convert the pinned dots.scribe-mini checkpoint to an F32 GGUF (layout 2). Quantize with `speech quantize`.

Usage: convert_tm2s.py CHECKPOINT PROMPTS OUTPUT
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from gguf import GGUFValueType, GGUFWriter, LlamaFileType
from safetensors import safe_open
from transformers.audio_utils import mel_filter_bank

from pins import check as check_pin
from tensor_map import write_weights


MINI_REPO = "https://huggingface.co/dots-studio/dots.scribe-mini"
MINI_REVISION = "4bff64777bedc9154346bfe188262676272f6906"
MINI_FILES = {
    "model.safetensors": (4698521600, "519dff27b7201d603511f6ff4b0147b9ada6efac99f99fed66ba0f10db73cb82"),
    "config.json": (4398, "e181d09fa76bfca869ac24873a8f6b36ec2a7b99c0bee0a1f05090a43c2254d5"),
    "preprocessor_config.json": (330, "45e120a4eda2c20c5d7f2ea9354e63536bf35e27aa573fb7cdf78017b378770d"),
    "generation_config.json": (165, "318a0f5e191386e628da5d0c33a4087dab64e7f34131f91dffdaea1e9964a1e6"),
    "tokenizer_config.json": (12487, "4942d005604266809309cabc9f4e9cb89ce855d59b14681fdc0e1cc62ea26c4c"),
    "vocab.json": (2776833, "ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910"),
    "merges.txt": (1671853, "8831e4f1a044471340f7c0a83d7bd71306a5b867e95fd870f74d0c5308a904d5"),
}
MINI_PROMPTS = {
    "system_prompt.txt": (115, "310e0a9d8bc31989a8ea68c67e4b01ca89fda5b4c82897c88e7d4c1f916ac4c3"),
    "user_prompt.txt": (2131, "7cb53eb27f8816b92e4ed472de649b0436b604ef94b04432e3e18dc46de7dfda"),
}


def verify_pins(folder: Path, prompts: Path):
    for name, (size, sha256) in MINI_FILES.items():
        check_pin(folder / name, size, sha256)
    for name, (size, sha256) in MINI_PROMPTS.items():
        check_pin(prompts / name, size, sha256)


def convert(folder: Path, prompts: Path, output: Path):
    verify_pins(folder, prompts)

    def read(name):
        return json.loads((folder / name).read_text(encoding="utf-8"))

    config = read("config.json")["thinker_config"]
    audio, text = config["audio_config"], config["text_config"]
    pre = read("preprocessor_config.json")
    if text["tie_word_embeddings"] or text["attention_bias"] or text["hidden_act"] != "silu":
        raise ValueError("Expected an untied Qwen3-ASR decoder with bias-free attention and SiLU.")
    if text["max_position_embeddings"] != 81920:
        raise ValueError("dots.scribe-mini requires an 81,920-position context in config.json.")
    if (pre["n_fft"], pre["hop_length"], pre["feature_size"], audio["n_window"], audio["n_window_infer"]) != (400, 160, 128, 50, 800):
        raise ValueError("Unexpected acoustic frontend or encoder window.")

    added = {int(i): v for i, v in read("tokenizer_config.json")["added_tokens_decoder"].items()}
    vocab = {i: s for s, i in read("vocab.json").items()}
    vocab.update({i: v["content"] for i, v in added.items()})
    tokens = [vocab[i] for i in range(len(vocab))]
    if tokens[config["audio_token_id"]] != "<|audio_pad|>":
        raise ValueError("The tokenizer and the model disagree about the audio token.")
    special_ids = sorted(i for i, t in added.items() if t["special"])
    eos_ids = read("generation_config.json")["eos_token_id"]
    if not eos_ids or not set(eos_ids).issubset(special_ids):
        raise ValueError("generation_config.json eos_token_id must be a non-empty subset of special tokens.")

    merges = (folder / "merges.txt").read_text(encoding="utf-8").splitlines()
    system, user = [(prompts / f"{k}_prompt.txt").read_text(encoding="utf-8").rstrip("\n") for k in ("system", "user")]

    w = GGUFWriter(output, "qwen3-asr", use_temp_file=True)
    w.add_name("dots.scribe-mini")
    w.add_organization("dots-studio")
    w.add_basename("dots.scribe-mini")
    w.add_size_label("1.7B")
    w.add_license("apache-2.0")
    w.add_source_repo_url(MINI_REPO)
    w.add_source_url(f"{MINI_REPO}/tree/{MINI_REVISION}")
    w.add_file_type(LlamaFileType.ALL_F32)
    w.add_languages(["en", "zh"])
    w.add_uint32("speech.layout", 2)
    w.add_string("speech.requires", "0.21.0")
    w.add_string("speech.task", "recognition")
    w.add_uint32("speech.sample_rate", 16000)
    w.add_string("speech.language_use", "checked")

    p = "qwen3-asr."
    w.add_string(p + "variant", "tm2s")

    def array(key, values, kind):
        w.add_key_value(p + key, list(values), GGUFValueType.ARRAY, sub_type=kind)

    array("language_names", ["English", "Chinese"], GGUFValueType.STRING)
    array("tokenizer.tokens", tokens, GGUFValueType.STRING)
    array("tokenizer.merges", [m for m in merges if m and not m.startswith("#version")], GGUFValueType.STRING)
    array("tokenizer.added_ids", sorted(added), GGUFValueType.INT32)
    array("tokenizer.special_ids", special_ids, GGUFValueType.INT32)
    array("generation.eos_ids", eos_ids, GGUFValueType.INT32)
    # Shared qwen3-asr layout-2 schema keys (split_* and repetition_* are required by layout.cpp across both variants).
    for key, value in {
        "before_context": "<|im_start|>system\n" + system,
        "before_audio": "<|im_end|>\n<|im_start|>user\n<|audio_start|>",
        "after_audio": "<|audio_end|>" + user + "<|im_end|>\n<|im_start|>assistant\n",
        "audio_token": "<|audio_pad|>", "language_prefix": "language ", "asr_text": "<asr_text>",
    }.items():
        w.add_string(p + "prompt." + key, value)
    for key, value in {
        "frontend.n_fft": 400, "frontend.hop_length": 160, "frontend.n_mels": 128,
        "audio.min_samples": 8000, "audio.max_samples": 1200 * 16000,
        "audio.split_search_samples": 80000, "audio.split_window_samples": 1600,
        "encoder.d_model": audio["d_model"], "encoder.num_layers": audio["encoder_layers"],
        "encoder.num_heads": audio["encoder_attention_heads"], "encoder.ffn_dim": audio["encoder_ffn_dim"],
        "encoder.chunk_frames": 100, "encoder.window_frames": 800,
        "generation.max_new_tokens": 22000, "output.repetition_threshold": 20, "output.repetition_max_period": 20,
    }.items():
        w.add_uint32(p + key, value)
    for key in ("hidden_size", "intermediate_size", "num_hidden_layers", "num_attention_heads",
                "num_key_value_heads", "head_dim", "vocab_size", "max_position_embeddings"):
        w.add_uint32(p + "decoder." + key, text[key])
    for key, value in {"frontend.log_floor": 1e-10, "frontend.dynamic_range": 8., "frontend.log_offset": 4.,
                       "frontend.log_divisor": 4., "encoder.norm_eps": 1e-5, "encoder.max_timescale": 10000.,
                       "decoder.rms_norm_eps": text["rms_norm_eps"], "decoder.rope_theta": text["rope_theta"]}.items():
        w.add_float32(p + key, value)
    w.add_tensor("frontend.window", torch.hann_window(400).numpy())
    mel = mel_filter_bank(201, 128, 0., 8000., 16000, norm="slaney", mel_scale="slaney")
    w.add_tensor("frontend.filterbank", np.ascontiguousarray(mel.T, dtype=np.float32))
    with safe_open(folder / "model.safetensors", framework="pt") as f:
        remaining = set(f.keys())

        def weight(key):
            remaining.remove(key)
            return f.get_tensor(key).float().numpy()

        write_weights(audio, text, weight, w.add_tensor)
        if remaining:
            raise ValueError(f"Unmapped tensors: {sorted(remaining)[:5]}")
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("prompts", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    convert(args.checkpoint, args.prompts, args.output)
