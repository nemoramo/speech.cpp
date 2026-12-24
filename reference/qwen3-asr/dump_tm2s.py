"""Dump FP32 reference tensors, prompts, provenance metadata and optional greedy responses from a local TM2S checkpoint.

Usage:
    uv run --project reference/qwen3-asr --frozen python reference/qwen3-asr/dump_tm2s.py \
        CHECKPOINT PROMPTS [--response-tokens N] reference/qwen3-asr/out/tm2s/CASE_DIR...

Each CASE_DIR must contain `audio.npy` (16 kHz mono float32). The script writes:
    meta.json       model repository/revision provenance and frame/token counts
    prompt.npy      int32 TM2S prompt IDs with two-second audio markers
    mel.npy         float32 hop-padded log-mel features [frames, 128]
    projected.npy   float32 audio encoder output [audio_tokens, hidden_size]
    embeddings.npy  float32 decoder input embeddings [prompt_tokens, hidden_size]
    logits.npy      float32 teacher-forced next-token logits for the first 8 steps [8, vocab]
    response.npy    optional int32 greedy token IDs (when --response-tokens N > 0)
"""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch
from transformers import AutoTokenizer, WhisperFeatureExtractor

from convert_tm2s import MINI_REPO, MINI_REVISION, verify_pins
from hf_weights import load_model


def build_prompt_ids(tokenizer, prompts: Path, audio_tokens: int, frames: int, audio_token_id: int) -> np.ndarray:
    system = (prompts / "system_prompt.txt").read_text(encoding="utf-8").rstrip("\n")
    user = (prompts / "user_prompt.txt").read_text(encoding="utf-8").rstrip("\n")
    ids = tokenizer.encode(f"<|im_start|>system\n{system}<|im_end|>\n<|im_start|>user\n<|audio_start|>",
                           add_special_tokens=False)
    seconds = 0
    for i in range(audio_tokens):
        if i * frames >= seconds * 100 * audio_tokens:
            ids.extend(tokenizer.encode(str(seconds), add_special_tokens=False))
            seconds += 2
        ids.append(audio_token_id)
    ids.extend(tokenizer.encode(f"<|audio_end|>{user}<|im_end|>\n<|im_start|>assistant\n", add_special_tokens=False))
    return np.asarray(ids, dtype=np.int32)


@torch.inference_mode()
def dump(model, tokenizer, eos_ids: list[int], prompts: Path, folder: Path, response_tokens: int,
         repository: str, revision: str, pinned: bool):
    # Invalidate any prior provenance before overwriting tensors so an interrupted run can never leave stale metadata.
    meta_path = folder / "meta.json"
    meta_path.unlink(missing_ok=True)
    x = np.load(folder / "audio.npy").astype(np.float32)
    # Match the TM2S hop-padded serving contract: pad to whole 160-sample hops (and >=201 samples for reflect STFT).
    frames = (len(x) + 159) // 160
    target_len = max(frames * 160, 201)
    padded = np.pad(x, (0, max(0, target_len - len(x))))
    fe = WhisperFeatureExtractor(feature_size=128)
    features = fe(padded, sampling_rate=16000, padding=False, truncation=False, return_tensors="pt").input_features
    features = features[:, :, :frames]
    padding = -frames % 100
    features = torch.nn.functional.pad(features, (0, padding))
    mask = torch.nn.functional.pad(torch.ones((1, frames), dtype=torch.long), (0, padding))
    audio = model.model.get_audio_features(features, mask).pooler_output.reshape(-1, model.config.text_config.hidden_size)

    prompt_ids = build_prompt_ids(tokenizer, prompts, audio.shape[0], frames, model.config.audio_token_id)
    np.save(folder / "prompt.npy", prompt_ids)
    ids = torch.as_tensor(prompt_ids, dtype=torch.long)[None, :]
    embeddings = model.get_input_embeddings()(ids)
    embeddings[ids == model.config.audio_token_id] = audio

    # Retain full-vocabulary logits only for the first eight steps so long response dumps stay small in memory.
    first8 = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), input_features=features,
                            input_features_mask=mask, do_sample=False, max_new_tokens=8, eos_token_id=eos_ids,
                            output_logits=True, return_dict_in_generate=True)
    logit_steps = min(8, len(first8.logits))
    saved = [
        ("mel", features[0, :, :frames].T),
        ("projected", audio),
        ("embeddings", embeddings[0]),
        ("logits", torch.cat(first8.logits[:logit_steps])),
    ]
    for name, value in saved:
        np.save(folder / f"{name}.npy", value.contiguous().numpy())
        print(name, tuple(value.shape), flush=True)
    dumped_response = 0
    if response_tokens > 0:
        if response_tokens <= 8:
            resp = first8.sequences[0, ids.shape[1]:ids.shape[1] + response_tokens]
        else:
            full = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), input_features=features,
                                  input_features_mask=mask, do_sample=False, max_new_tokens=response_tokens,
                                  eos_token_id=eos_ids)
            resp = full[0, ids.shape[1]:]
        resp_np = resp.to(torch.int32).cpu().numpy()
        dumped_response = int(len(resp_np))
        np.save(folder / "response.npy", resp_np)
        print("response", tuple(resp_np.shape), flush=True)
    meta = {
        "model": {"repository": repository, "revision": revision},
        "pinned": pinned,
        "eos_token_id": eos_ids,
        "samples": int(len(x)),
        "frames": int(frames),
        "audio_tokens": int(audio.shape[0]),
        "prompt_tokens": int(len(prompt_ids)),
        "logit_steps": int(logit_steps),
        "response_tokens": dumped_response,
    }
    meta_tmp = folder / "meta.json.tmp"
    meta_tmp.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    os.replace(meta_tmp, meta_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("prompts", type=Path)
    parser.add_argument("--response-tokens", type=int, default=0,
                        help="If > 0, also dump greedy token IDs to response.npy for tm2s-replay.")
    parser.add_argument("--allow-unpinned", action="store_true",
                        help="Skip pinned SHA-256 verification (marks meta.json as unpinned).")
    parser.add_argument("--repository", default=MINI_REPO.removeprefix("https://huggingface.co/"))
    parser.add_argument("--revision", default=MINI_REVISION)
    parser.add_argument("cases", nargs="+", type=Path)
    args = parser.parse_args()
    pinned = not args.allow_unpinned
    if pinned:
        verify_pins(args.checkpoint, args.prompts)
        repository = MINI_REPO.removeprefix("https://huggingface.co/")
        revision = MINI_REVISION
    else:
        repository = args.repository
        revision = args.revision
    gen_cfg = json.loads((args.checkpoint / "generation_config.json").read_text(encoding="utf-8"))
    eos_raw = gen_cfg["eos_token_id"]
    eos_ids = [int(eos_raw)] if isinstance(eos_raw, int) else [int(x) for x in eos_raw]
    model, _ = load_model({"weights": ["model.safetensors"]}, args.checkpoint)
    tokenizer = AutoTokenizer.from_pretrained(args.checkpoint)
    for directory in args.cases:
        dump(model, tokenizer, eos_ids, args.prompts, directory, args.response_tokens, repository, revision, pinned)
