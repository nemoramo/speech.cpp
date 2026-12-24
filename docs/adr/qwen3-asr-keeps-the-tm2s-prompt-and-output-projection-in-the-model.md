# Qwen3-ASR keeps the TM2S prompt and output projection in the model and parses turns into native segments

## Context

`dots.scribe-mini` shares Qwen3-ASR's acoustic frontend, encoder and decoder architecture, but learns an untied output
projection, expects a fixed task prompt with integer two-second markers interleaved into the audio rows, and writes an
ordered JSON object of overlapping speaker turns with start and end times. Loading it with the wrong prompt or tied
output weights still produces fluent but degraded text, and returning raw JSON as the C API's transcript text would
break `--speakers`, `--timestamps`, `diarized_json`, `verbose_json` and region-based plain-text concatenation.

## Decision

- **Layout 2 adds `qwen3-asr.variant` (`"qwen3-asr"` or `"tm2s"`)**, upgraded to `"qwen3-asr"` for layout 1 files.
  The `"tm2s"` variant pairs the pinned prompt, two-second interleaved markers, checked-only language metadata, and an
  independent `dec.output` tensor that participates in `speech quantize` like every other linear matrix.
- **Constrained decoding (`json-antirep` by default)** enforces ordered JSON (`0 <= speaker_count <= 99`,
  `speaker_count == 0` iff `segments == []`, `0 <= start_s < end_s`, non-empty non-whitespace decoded text, valid UTF-8
  and surrogate escapes, no embedded NUL) and suppresses intra-turn and cross-segment repetition loops natively in the
  decoder. An optional `speaker_count` upper bound (0–99) prefills the BPE-aligned prefix `{"speaker_count":K,"segments`
  (returning an empty transcript for `0` across all decoding modes).
- **The engine parses closed TM2S JSON into speech.cpp's native recognition result** via the same grammar and semantic
  validator (enforcing `0 <= speaker < speaker_count`, contiguous `0..distinct-1` first-appearance speaker order,
  chronological `start_s`, and exact `end_s <= audio_seconds`): plain joined text in `text`, timed turns (preserving
  joining separators) in `segments` when `timestamps` or `speakers` is set, and arrival-ordered speaker IDs in
  `speakers` when `speakers` is set. Because TM2S predicts segment-level times alone,
  `speech_model_info_token_timestamps()` returns `0` and HTTP word granularity is refused. Truncated or semantically
  invalid outputs preserve any completed segment text with `untimed` set and never publish raw JSON.

The alternatives were turned down:

- Leaving the raw JSON string in `Recognized.text`. Every caller, CLI formatter and HTTP endpoint would have to parse
  a family-specific JSON format, `--speakers` and `diarized_json` would not work, and `--vad` region concatenation
  would emit invalid concatenated JSON objects.
- Supplying the TM2S prompt through the caller's `prompt` option. Different callers could pass inconsistent task
  instructions or alter the meaning of the interleaved audio markers.
- Checking `layout_version() == 2` across runtime modules instead of an explicit variant key. A future layout 3 for
  standard Qwen3-ASR models would silently lose or misclassify TM2S behavior.
- Splitting recordings longer than 1,200 s inside the recognizer. Joining independently numbered segments would silently
  merge different speakers under the same local IDs.

## Consequences

TM2S models advertise `language` (checked-only), `timestamps` (segment-only), `speakers`, `decoding` and
`speaker_count`, and omit `prompt` and `draft`. Recordings over 1,200 s are refused before decoding, and `--speakers`
with `--vad` (or `diarized_json` with `chunking_strategy`) is refused by the existing tools.
