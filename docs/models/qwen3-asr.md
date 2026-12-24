# Qwen3-ASR

This page describes speech.cpp's port of Qwen's [Qwen3-ASR](https://huggingface.co/Qwen/Qwen3-ASR-1.7B), which writes
the text of speech in 30 languages, finds the language itself, and can be told the names and terms the audio holds.

| Name | Upstream | Languages | File |
|---|---|---|---|
| `qwen3-asr-0.6b` | [Qwen/Qwen3-ASR-0.6B](https://huggingface.co/Qwen/Qwen3-ASR-0.6B) | 30 languages and 22 Chinese dialects | `Qwen3-ASR-0.6B-Q8_0.gguf`, 0.84 GB |
| `qwen3-asr-1.7b` | [Qwen/Qwen3-ASR-1.7B](https://huggingface.co/Qwen/Qwen3-ASR-1.7B) | 30 languages and 22 Chinese dialects | `Qwen3-ASR-1.7B-Q8_0.gguf`, 2.18 GB |

```sh
speech asr qwen3-asr-1.7b utterance.wav                          # the language left to the model
speech asr qwen3-asr-1.7b --language ja utterance.wav            # Japanese, forced
speech asr qwen3-asr-1.7b --prompt "Claude Code、CI、渋谷" meeting.wav   # with the terms the audio holds
speech worker qwen3-asr-1.7b                                     # a recognition worker
speech serve qwen3-asr-0.6b                                      # POST /v1/audio/transcriptions, with "prompt"
```

## What it does

These behaviors apply to the two Qwen3-ASR catalog models. For speaker labels and timestamps, see [dots.scribe-mini](#dotsscribe-mini).

- It writes the text the official qwen-asr package writes, with greedy decoding.
- It says which language it heard, or the forced one: in `languages` from the worker and `speech asr --format json`,
  and in `language` of the server's `verbose_json`. It gives none for audio without speech.
- Its languages are `ar` `cs` `da` `de` `el` `en` `es` `fa` `fi` `fil` `fr` `hi` `hu` `id` `it` `ja` `ko` `mk` `ms`
  `nl` `pl` `pt` `ro` `ru` `sv` `th` `tr` `vi` `yue` `zh`, and 22 Chinese dialects under `zh` or `auto`.
- It takes up to 1200 s at once, and longer audio in parts ([below](#long-audio)).

Not supported: timestamps, which need a second model, Qwen3-ForcedAligner-0.6B; and qwen-asr's streaming.

## dots.scribe-mini

[Dots Studio's dots.scribe-mini](https://huggingface.co/dots-studio/dots.scribe-mini) transcribes English and
Mandarin meetings with overlapping speaker turns and segment timestamps.

**Single-pass 20-minute recipe (1,200 s / 22,000 output tokens).** One call keeps a single timeline and one set of
speaker labels up to 20 minutes: at 1,200 s, the audio, two-second TM2S markers and prompt take 18,022 of the 81,920
positions, leaving the full 22,000-token output budget. A longer recording is refused before decoding — split longer
meetings into 20-minute segments (each segment restarts timestamps and speaker labels).

Convert the [pinned release](https://huggingface.co/dots-studio/dots.scribe-mini/tree/4bff64777bedc9154346bfe188262676272f6906)
and its two matching prompt files to F32, then quantize to **Q8_0 (2.33 GiB)** or **F16 (4.38 GiB)** with
`speech quantize`. The converter checks the size and SHA-256 of every input file:

```sh
hf download dots-studio/dots.scribe-mini --revision 4bff64777bedc9154346bfe188262676272f6906 --local-dir mini-hf
git clone https://github.com/studio-dots-ai/dots.scribe.git dots-scribe
git -C dots-scribe checkout --detach eece12870cecc3bc68911c2dde66edd39a48ae8c

uv run --project reference/qwen3-asr --frozen python reference/qwen3-asr/convert_tm2s.py \
  mini-hf dots-scribe/src/dots_scribe/prompts dots.scribe-mini-F32.gguf

speech quantize dots.scribe-mini-F32.gguf dots.scribe-mini-Q8_0.gguf --type q8_0   # 2.33 GiB
speech quantize dots.scribe-mini-F32.gguf dots.scribe-mini-F16.gguf  --type f16    # 4.38 GiB

# Run with native speaker turns and timestamps (json-antirep is the default)
speech asr ./dots.scribe-mini-Q8_0.gguf --speakers --format json meeting_20m.wav
```

Keep the [license](https://huggingface.co/dots-studio/dots.scribe-mini/blob/4bff64777bedc9154346bfe188262676272f6906/LICENSE)
and [attribution](https://huggingface.co/dots-studio/dots.scribe-mini/blob/4bff64777bedc9154346bfe188262676272f6906/ATTRIBUTION.md)
with any redistributed weights and identify the conversion.

### Options & constrained decoding

`dots.scribe-mini` exposes `language` (checked against `en` and `zh`, does not steer the prompt), `timestamps`
(segment-level alone; `speech_model_info_token_timestamps()` is `0` and HTTP `timestamp_granularities[]=word` is
refused), `speakers`, `decoding`, and `speaker_count` (optional `0`–`99` speaker-count upper bound forced as a JSON
prefix; `0` returns an empty transcript across all decoding modes). It does not take `prompt` or `draft`. With
`--speakers` (or HTTP `diarized_json`) and `--timestamps` (or HTTP `verbose_json`), speech.cpp parses the TM2S JSON
output into native timed segments (preserving joining separators so concatenated segments equal `text`) and speaker IDs
(`0`, `1`, ... in order of first appearance). `speaker_count` acts as the declared upper bound (`0 <= speaker <
speaker_count`, `speaker_count == 0` iff `segments == []`) so a meeting-level hint or upfront overestimate with fewer
active speakers still retains valid native segments. If generation stops before closing the JSON object (exit status 3 /
`model_limit`) or fails semantic checks (speaker range, first-appearance order, chronological start times, or exact
audio duration `end_s <= audio_seconds`), completed segment text is returned with `untimed` set when timestamps or
speakers were requested; raw JSON is never published as transcript text.

`json-antirep` is enabled by default for TM2S models and runs natively without external grammar libraries:

| `decoding` | Behavior |
|---|---|
| `json-antirep` (default) | Enforce ordered TM2S JSON (`0 <= speaker_count <= 99`, `speaker_count == 0` iff `segments == []`, `0 <= start_s < end_s`, non-empty non-whitespace decoded text, valid UTF-8 and surrogate escapes, no embedded NUL) and suppress intra-turn loops, duplicate-timestamp echoes and cross-segment repetition cycles. |
| `json` | Enforce the ordered TM2S JSON schema without repetition suppression. |
| `greedy` | Choose the highest scoring token without a schema. |

The long-audio splitting below applies only to the standard Qwen3-ASR catalog models.

### Verification

Checked with `tm2s-constraint-check` (schema, parser, repetition guards and oracle `speaker_count` prefix), `tm2s-check`
(short-audio hop-padded framing, 20-minute boundary and teacher-forced FP32 reference comparison on CPU and GPU), and
public multi-speaker meeting clips in F16 and Q8_0.

## Long audio

Audio over 1200 s is cut as qwen-asr cuts it, at the quietest point near each 1200 s, and each part is recognized
alone. The texts are joined, and the languages are listed in the order of the audio, so a recording heard in Japanese
and then in English gives `ja` and `en`. The peak memory is that of the longest part.

A part stops at 4096 tokens, the most the model writes, and the request then says `model_limit`, with the text of every
part. A recording of over a few minutes may reach the limit: on 20 minutes of read Japanese, the 0.6B model repeats a
few sentences until the limit, as the official implementation does. To get the whole text of a long recording, cut it
at its pauses into pieces of a few minutes.

On the M5, 1338 s of audio took 120 s with the 0.6B model, nearly all of it the first part's 4096 tokens, with a peak
memory of 2.03 GB.

## Options

| Option | Default | Notes |
|---|---|---|
| `language` | `auto` | one of the 30 languages, which then steers the model, or `auto`, which lets it find the language |
| `prompt` | `""` | what the model is told of the audio before it hears it: the names and terms it may hold. The model uses it as background, not as instructions to follow |
| `draft` | `""` | the text the recognition is likely to write, such as an earlier recognition of the beginning of the same audio. The model checks several of its tokens at once and keeps those it would write, so it writes the same text, sooner where the draft is right. Where two tokens score almost the same, it can choose the other. Live transcription gives each reading the reading before |

## Accuracy

Every stage is checked against transformers' tensors on an Apple M5, on 10 inputs from FLEURS' test split (ja_jp,
en_us, cmn_hans_cn and de_de, and two near-silent cuts), each with four requests:

| Weights and device | 0.6B | 1.7B |
|---|---|---|
| F32 on the CPU, F32 or F16 on Metal | the official text on all 40 requests | the official text on all 40 requests |
| Q8_0 on the CPU | the official text on 37 of 40 | the official text on 35 of 40 |
| Q8_0 on Metal | the official text on 37 of 40 | the official text on all 40 |

Where a Q8_0 text differs, the official choice between two tokens was within the arithmetic's error of a tie.

Japanese recognition is measured on [asr-ja-bench](https://huggingface.co/datasets/third-intelligence/asr-ja-bench)
v1.1: the 18,318 utterances (23.4 hours) of five public test sets (JSUT, JVNV, TEDxJP-10K, FLEURS and SpeechBSD), each
heard whole and scored with jacer 1.2.0 as Haas-ja-v1.0's card scores it, each set's CER weighted by its hours.

The CER on asr-ja-bench in Q8_0, with the CER that accepts other spellings of the same words in parentheses:

| Model | CER on asr-ja-bench |
|---|---|
| `qwen3-asr-0.6b` | 9.69% (7.45%) |
| `qwen3-asr-1.7b` | 7.51% (5.24%) |

## Weight types

Each model comes in four types; `NAME:TYPE` fetches one (`speech asr qwen3-asr-1.7b:q6_k`). In the 0.6B model's Q6_K,
Q5_K and Q4_K files, the encoder and the projector stay Q8_0.

The CER is on asr-ja-bench as in [Accuracy](#accuracy), with the CER that accepts other spellings after the slash; the
memory is the process's peak on the M5, whose GPU shares it, the VRAM the video memory in use on the RTX 2080, and the
RTFx the seconds of audio over the seconds they took, so that larger is faster:

| Model | Type | File | CER | Memory, M5 | VRAM, RTX 2080 | RTFx, M5 / RTX 2080 |
|---|---|---|---|---|---|---|
| `qwen3-asr-0.6b` | Q8_0 | 0.84 GB | 9.69% / 7.45% | 1.01 GB | 1.13 GB | 34 / 40 |
| `qwen3-asr-0.6b` | Q6_K | 0.68 GB | 9.78% / 7.50% | 0.85 GB | 0.97 GB | 38 / 39 |
| `qwen3-asr-0.6b` | Q5_K | 0.59 GB | 10.28% / 8.04% | 0.76 GB | 0.88 GB | 41 / 45 |
| `qwen3-asr-0.6b` | Q4_K | 0.51 GB | 12.06% / 9.49% | 0.68 GB | 0.79 GB | 45 / 47 |
| `qwen3-asr-1.7b` | Q8_0 | 2.18 GB | 7.51% / 5.24% | 2.35 GB | 2.47 GB | 14 / 21 |
| `qwen3-asr-1.7b` | Q6_K | 1.68 GB | 7.61% / 5.33% | 1.86 GB | 1.98 GB | 16 / 25 |
| `qwen3-asr-1.7b` | Q5_K | 1.41 GB | 7.77% / 5.47% | 1.59 GB | 1.71 GB | 18 / 26 |
| `qwen3-asr-1.7b` | Q4_K | 1.16 GB | 9.03% / 6.60% | 1.33 GB | 1.45 GB | 21 / 29 |

## Speed

speech-bench, on the 4,483 utterances of Common Voice 8.0's Japanese test set, in Q8_0, one utterance at a time, with
the language left to the model:

| Model | Device | p50 latency | p90 latency | RTFx |
|---|---|---|---|---|
| `qwen3-asr-0.6b` | Apple M5 | 0.107 s | 0.188 s | 32 |
| `qwen3-asr-0.6b` | RTX 2080 | 0.081 s | 0.160 s | 39 |
| `qwen3-asr-1.7b` | Apple M5 | 0.257 s | 0.456 s | 13 |
| `qwen3-asr-1.7b` | RTX 2080 | 0.161 s | 0.322 s | 20 |

Beside llama.cpp with ggml-org's Q8_0 files, on the first 500 of those utterances:

- On the M5, speech.cpp's p50 latencies are 4% to 6% lower, and llama.cpp's p90 2% lower.
- On the RTX 2080, speech.cpp's p50 latencies are 27% lower with the 0.6B model and 13% lower with the 1.7B. Its p90 is
  5% lower with the 0.6B model, and llama.cpp's 9% lower with the 1.7B.
- llama.cpp's peak memory on the M5 is 6.07 GB with the 0.6B model and 7.59 GB with the 1.7B, against speech.cpp's
  1.01 GB and 2.35 GB. Its VRAM on the RTX 2080 is 1.95 GB and 3.32 GB, against 1.13 GB and 2.47 GB.
- llama.cpp's CER on the RTX 2080 is 0.1 points higher with the 0.6B model and 0.5 points lower with the 1.7B.

Live transcription (`speech serve`'s `/v1/realtime` with `server_vad`, and `speech asr --live`) gives each reading the
one before as its `draft`. On FLEURS' Japanese and English test clips in Q8_0, the p50 of the time from the end of
speech to the completed transcript is 0.81 s with the 0.6B model and 0.97 to 0.99 s with the 1.7B on the M5, and 0.76
to 0.78 s and 0.80 to 0.81 s on the RTX 2080. About 0.7 s of it is the detection's wait for the end of speech. On the
RTX 2080, 2 of 58 completed transcripts differed from the same audio recognized without a draft, at a near tie (a full
stop at the end, タイマー for タイマ).
