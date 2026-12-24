"""Smoke test for TM2S (dots.scribe-mini) native segments, speaker_count, non-native sample-rate bounds, CLI, worker and HTTP server.

Usage: python3 checks/smoke/tm2s_smoke.py BUILD_DIR MODEL.gguf SPEECH_WAV
"""

import base64
import json
import os
import socket
import struct
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
import wave


def make_wav_zeros(path, n_samples, rate=16000):
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        chunk = b"\x00\x00" * 65536
        rem = n_samples
        while rem > 0:
            take = min(rem, 65536)
            w.writeframes(chunk[:take * 2])
            rem -= take


def read_wav_pcm(path):
    with wave.open(path, "rb") as w:
        assert w.getnchannels() == 1 and w.getsampwidth() == 2, path
        return w.getframerate(), w.readframes(w.getnframes())


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def multipart(fields, file_field):
    boundary = "----speechcppTm2sSmokeBoundary"
    parts = []
    for k, v in fields:
        parts.append(f"--{boundary}\r\nContent-Disposition: form-data; name=\"{k}\"\r\n\r\n{v}\r\n".encode())
    name, filename, data = file_field
    parts.append(
        f"--{boundary}\r\nContent-Disposition: form-data; name=\"{name}\"; filename=\"{filename}\"\r\n"
        f"Content-Type: audio/wav\r\n\r\n".encode() + data + b"\r\n"
    )
    parts.append(f"--{boundary}--\r\n".encode())
    return b"".join(parts), f"multipart/form-data; boundary={boundary}"


def http_post(port, fields, file_field):
    body, ctype = multipart(fields, file_field)
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/audio/transcriptions", data=body,
                                 headers={"Content-Type": ctype}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read().decode("utf-8"))


def assert_nonempty_native(res, orig_dur_s, max_speakers=None, check_tokens=True):
    assert res["text"].strip(), res
    assert not res["text"].lstrip().startswith("{\"speaker_count\""), res
    assert "untimed" not in res, res
    if check_tokens:
        assert res["tokens"] == [], res
    segs = res["segments"]
    assert len(segs) > 0, res
    assert "".join(s["text"] for s in segs) == res["text"], res
    next_spk = 0
    prev_start = 0.0
    for i, s in enumerate(segs):
        assert 0.0 <= s["start"] < s["end"] <= orig_dur_s, (s, orig_dur_s)
        if i > 0:
            assert s["start"] >= prev_start - 1e-9, (prev_start, s)
        prev_start = s["start"]
        if "speaker" in s:
            assert s["speaker"] >= 0 and s["speaker"] <= next_spk, s
            if max_speakers is not None:
                assert s["speaker"] < max_speakers, s
            if s["speaker"] == next_spk:
                next_spk += 1


def assert_exact_bound_or_untimed(res, orig_dur_s, check_tokens=True):
    assert not res["text"].lstrip().startswith("{\"speaker_count\""), res
    if check_tokens:
        assert res["tokens"] == [], res
    if "untimed" in res:
        assert res["text"] and res["segments"] == [], res
    else:
        assert "".join(s["text"] for s in res["segments"]) == res["text"], res
        for s in res["segments"]:
            assert 0.0 <= s["start"] < s["end"] <= orig_dur_s, (s, orig_dur_s)


def check_cli(speech, model, speech_wav, short159_wav, short1439_48k_wav, ok24k_wav, over24k_wav):
    info = json.loads(subprocess.check_output([speech, "info", "--json", model], text=True))
    assert info["token_timestamps"] is False, info
    opt_names = {o["name"] for o in info["options"]}
    assert {"timestamps", "speakers", "decoding", "speaker_count"}.issubset(opt_names), opt_names

    # speaker_count=0 must return empty text, zero segments, no raw JSON across all decoding modes.
    for mode in ("json-antirep", "json", "greedy"):
        out = json.loads(subprocess.check_output(
            [speech, "asr", model, "--timestamps", "--speakers", "--decoding", mode, "--speaker-count", "0", "--format", "json", speech_wav],
            text=True,
        ))
        assert out["text"] == "" and out["segments"] == [] and out["tokens"] == [], (mode, out)
        assert "untimed" not in out and out["stop"] == "complete", (mode, out)

    # Exact pre-resampling duration checks: 159 samples @ 16 kHz and 1,439 samples @ 48 kHz (0.029979167 s).
    for wav_path, orig_dur in ((short159_wav, 159 / 16000.0), (short1439_48k_wav, 1439 / 48000.0)):
        out = json.loads(subprocess.check_output(
            [speech, "asr", model, "--timestamps", "--speakers", "--format", "json", wav_path], text=True,
        ))
        assert_exact_bound_or_untimed(out, orig_dur)

    # Non-native sample-rate 20-minute admission boundary: 28,800,000 @ 24 kHz accepted; 28,800,001 @ 24 kHz rejected.
    ok_20m = json.loads(subprocess.check_output(
        [speech, "asr", model, "--speaker-count", "0", "--format", "json", ok24k_wav], text=True,
    ))
    assert ok_20m["text"] == "" and ok_20m["stop"] == "complete", ok_20m
    over = subprocess.run(
        [speech, "asr", model, "--speaker-count", "0", "--format", "json", over24k_wav],
        capture_output=True, text=True,
    )
    assert over.returncode != 0 and "1200" in (over.stderr + over.stdout), (over.returncode, over.stderr)

    # Real speech recording must produce a non-empty, native timed and speaker-attributed result.
    rate, pcm = read_wav_pcm(speech_wav)
    dur = len(pcm) / (2 * rate)
    res = json.loads(subprocess.check_output(
        [speech, "asr", model, "--timestamps", "--speakers", "--speaker-count", "2", "--format", "json", speech_wav],
        text=True,
    ))
    assert res["stop"] == "complete", res
    assert_nonempty_native(res, dur, max_speakers=2)
    print("CLI TM2S checks passed.")


def check_worker(speech, model, speech_wav, short1439_48k_wav):
    proc = subprocess.Popen([speech, "worker", model], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    try:
        ready = json.loads(proc.stdout.readline())
        assert ready["type"] == "ready" and ready["model"]["token_timestamps"] is False, ready

        def run_req(req_id, wav_path, **opts):
            rate, pcm = read_wav_pcm(wav_path)
            b64 = base64.b64encode(pcm).decode("ascii")
            proc.stdin.write(json.dumps({"type": "chunk", "id": req_id, "seq": 0, "pcm": b64}) + "\n")
            proc.stdin.write(json.dumps({"type": "transcribe", "id": req_id, "sample_rate": rate, **opts}) + "\n")
            proc.stdin.flush()
            while True:
                msg = json.loads(proc.stdout.readline())
                if msg.get("type") in ("end", "error", "cancelled"):
                    return msg

        zero = run_req("zero-greedy", speech_wav, timestamps=True, speakers=True, decoding="greedy", speaker_count=0)
        assert zero["type"] == "end" and zero["text"] == "" and zero["segments"] == [] and zero["tokens"] == [], zero
        assert "untimed" not in zero, zero

        short_48k = run_req("short-48k", short1439_48k_wav, timestamps=True, speakers=True)
        assert short_48k["type"] == "end", short_48k
        assert_exact_bound_or_untimed(short_48k, 1439 / 48000.0)

        rate, pcm = read_wav_pcm(speech_wav)
        native = run_req("native", speech_wav, timestamps=True, speakers=True)
        assert native["type"] == "end" and native["stop"] == "complete", native
        assert_nonempty_native(native, len(pcm) / (2 * rate))
        print("Worker TM2S checks passed.")
    finally:
        proc.terminate()
        proc.wait(timeout=10)


def check_server(speech, model, speech_wav, short1439_48k_wav):
    port = free_port()
    proc = subprocess.Popen([speech, "serve", model, "--port", str(port)],
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        deadline = time.time() + 90
        while time.time() < deadline:
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
                    if r.status == 200:
                        break
            except Exception:
                time.sleep(0.25)
        else:
            raise RuntimeError("speech serve did not become ready")

        rate, pcm = read_wav_pcm(speech_wav)
        dur = len(pcm) / (2 * rate)
        wav_bytes = open(speech_wav, "rb").read()
        short_bytes = open(short1439_48k_wav, "rb").read()

        code, body = http_post(port, [("response_format", "verbose_json"), ("timestamp_granularities[]", "word")],
                               ("file", "clip.wav", wav_bytes))
        assert code == 400 and body["error"]["code"] == "unsupported_value", (code, body)

        code, body = http_post(port, [("response_format", "verbose_json"), ("timestamp_granularities[]", "segment")],
                               ("file", "clip.wav", wav_bytes))
        assert code == 200, (code, body)
        assert_nonempty_native(body, dur, check_tokens=False)

        code, body = http_post(port, [("response_format", "verbose_json"), ("timestamp_granularities[]", "segment")],
                               ("file", "short48k.wav", short_bytes))
        assert code == 200, (code, body)
        assert_exact_bound_or_untimed(body, 1439 / 48000.0, check_tokens=False)

        code, body = http_post(port, [("response_format", "diarized_json"), ("speaker_count", "0")],
                               ("file", "clip.wav", wav_bytes))
        assert code == 200 and body["text"] == "" and body["segments"] == [], (code, body)
        print("HTTP server TM2S checks passed.")
    finally:
        proc.terminate()
        proc.wait(timeout=10)


def main():
    if len(sys.argv) != 4:
        raise SystemExit(__doc__)
    build_dir, model, speech_wav = sys.argv[1], sys.argv[2], sys.argv[3]
    speech = os.path.join(build_dir, "speech")
    with tempfile.TemporaryDirectory() as tmp:
        short159 = os.path.join(tmp, "short159.wav")
        short1439 = os.path.join(tmp, "short1439_48k.wav")
        ok24k = os.path.join(tmp, "ok20m_24k.wav")
        over24k = os.path.join(tmp, "over20m_24k.wav")
        make_wav_zeros(short159, 159, 16000)
        make_wav_zeros(short1439, 1439, 48000)
        make_wav_zeros(ok24k, 28800000, 24000)
        make_wav_zeros(over24k, 28800001, 24000)
        check_cli(speech, model, speech_wav, short159, short1439, ok24k, over24k)
        check_worker(speech, model, speech_wav, short1439)
        check_server(speech, model, speech_wav, short1439)


if __name__ == "__main__":
    main()
