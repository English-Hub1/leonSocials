#!/usr/bin/env python3
"""
Generate relaxed, timestamp-aligned Kokoro TTS narration and mix it with a walkthrough video via FFmpeg.
"""
import argparse
import json
import math
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf

SAMPLE_RATE = 24_000


def run_cmd(cmd: list[str]) -> str:
    res = subprocess.run(cmd, check=True, capture_output=True, text=True)
    return res.stdout.strip()


def probe_duration(path: Path) -> float:
    out = run_cmd([
        "ffprobe", "-v", "error",
        "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1",
        str(path),
    ])
    return float(out)


def has_audio_stream(path: Path) -> bool:
    out = run_cmd([
        "ffprobe", "-v", "error",
        "-select_streams", "a:0",
        "-show_entries", "stream=codec_type",
        "-of", "default=noprint_wrappers=1:nokey=1",
        str(path),
    ])
    return bool(out.strip())


def trim_silence(samples: np.ndarray, threshold: float = 0.008, pad_sec: float = 0.05) -> np.ndarray:
    if samples.size == 0:
        return samples
    active = np.where(np.abs(samples) > threshold)[0]
    if active.size == 0:
        return samples
    pad = int(SAMPLE_RATE * pad_sec)
    start = max(0, int(active[0]) - pad)
    end = min(samples.size, int(active[-1]) + pad)
    return samples[start:end]


def time_stretch_ffmpeg(samples: np.ndarray, tempo: float) -> np.ndarray:
    if abs(tempo - 1.0) < 0.01:
        return samples
    with tempfile.TemporaryDirectory() as td:
        in_wav = Path(td) / "in.wav"
        out_wav = Path(td) / "out.wav"
        sf.write(str(in_wav), samples, SAMPLE_RATE, subtype="FLOAT")
        factors = []
        rem = tempo
        while rem > 2.0:
            factors.append(2.0)
            rem /= 2.0
        while rem < 0.5:
            factors.append(0.5)
            rem /= 0.5
        factors.append(rem)
        af = ",".join(f"atempo={f:.4f}" for f in factors)
        subprocess.run([
            "ffmpeg", "-y", "-i", str(in_wav),
            "-af", af,
            "-ar", str(SAMPLE_RATE), "-ac", "1",
            str(out_wav),
            "-loglevel", "error",
        ], check=True)
        stretched, _ = sf.read(str(out_wav), dtype="float32")
        return stretched


def fmt_srt_time(seconds: float) -> str:
    ms = int(round(max(0.0, seconds) * 1000))
    h, ms = divmod(ms, 3_600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def normalize_peak(samples: np.ndarray, target_db: float = -1.5) -> np.ndarray:
    peak = float(np.max(np.abs(samples))) if samples.size else 0.0
    if peak < 1e-6:
        return samples
    target = 10.0 ** (target_db / 20.0)
    gain = min(target / peak, 3.0)
    return np.clip(samples * gain, -0.98, 0.98).astype(np.float32)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", required=True)
    parser.add_argument("--script", required=True)
    parser.add_argument("--output-mp4", required=True)
    parser.add_argument("--output-srt", required=True)
    parser.add_argument("--voice", default="af_heart")
    parser.add_argument("--speed", type=float, default=0.85)
    parser.add_argument("--bitrate", default="128k")
    parser.add_argument("--lang-code", default="a")
    parser.add_argument("--max-fit-tempo", type=float, default=1.0)
    parser.add_argument("--bg-volume", type=float, default=0.12)
    args = parser.parse_args()

    video_path = Path(args.video)
    script_path = Path(args.script)
    out_mp4 = Path(args.output_mp4)
    out_srt = Path(args.output_srt)
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    out_srt.parent.mkdir(parents=True, exist_ok=True)

    video_dur = probe_duration(video_path)
    video_has_audio = has_audio_stream(video_path)
    segments = json.loads(script_path.read_text(encoding="utf-8"))
    print(f"[Video] {video_path.name}: duration={video_dur:.2f}s, has_audio={video_has_audio}")
    print(f"[Kokoro] Loading KPipeline(lang_code={args.lang_code!r}, voice={args.voice!r}, speed={args.speed}, bitrate={args.bitrate})")

    from kokoro import KPipeline
    pipeline = KPipeline(lang_code=args.lang_code, repo_id="hexgrad/Kokoro-82M")

    # Pass 1: Synthesize all segments at relaxed natural speed (e.g. 0.85)
    raw_clips: list[np.ndarray] = []
    for idx, seg in enumerate(segments):
        caption_text = seg["text"].strip()
        spoken_text = seg.get("tts_text", caption_text).strip()
        chunks = []
        for _, _, audio in pipeline(spoken_text, voice=args.voice, speed=args.speed):
            arr = audio.detach().cpu().numpy() if hasattr(audio, "detach") else np.asarray(audio, dtype=np.float32)
            chunks.append(arr.astype(np.float32))
        clip = np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.float32)
        clip = trim_silence(clip)
        raw_clips.append(clip)
        print(f"  [{idx+1}] target {seg['start']:5.2f}-{seg['end']:5.2f}s | raw={clip.size/SAMPLE_RATE:5.2f}s | {caption_text}")

    # Pass 2: Place segments sequentially without overlap or rushed speedup
    placements: list[tuple[float, float, np.ndarray, str]] = []
    prev_end = 0.0
    min_gap = 0.25
    for idx, seg in enumerate(segments):
        target_start = float(seg["start"])
        target_end = float(seg["end"])
        slot_start = max(target_start, prev_end + min_gap if idx > 0 else target_start)
        next_target = float(segments[idx + 1]["start"]) if idx + 1 < len(segments) else video_dur
        available = max(0.8, max(target_end, next_target - min_gap) - slot_start)
        clip = raw_clips[idx]
        raw_dur = clip.size / SAMPLE_RATE
        applied_tempo = 1.0
        if args.max_fit_tempo > 1.0 and raw_dur > available and available > 0.5:
            needed = raw_dur / available
            applied_tempo = min(needed, args.max_fit_tempo)
            clip = time_stretch_ffmpeg(clip, applied_tempo)
        final_dur = clip.size / SAMPLE_RATE
        actual_end = slot_start + final_dur
        prev_end = actual_end
        placements.append((slot_start, actual_end, clip, seg["text"].strip()))
        print(f"  [Place {idx+1}] {slot_start:5.2f}s -> {actual_end:5.2f}s (dur={final_dur:4.2f}s, tempo={applied_tempo:.2f}x)")

    total_dur = max(video_dur, prev_end + 0.5)
    master = np.zeros(int(math.ceil(total_dur * SAMPLE_RATE)), dtype=np.float32)
    srt_lines: list[str] = []
    for idx, (s, e, clip, text) in enumerate(placements, start=1):
        start_i = int(round(s * SAMPLE_RATE))
        end_i = min(master.size, start_i + clip.size)
        master[start_i:end_i] += clip[: end_i - start_i]
        srt_lines.append(f"{idx}\n{fmt_srt_time(s)} --> {fmt_srt_time(e)}\n{text}\n")

    master = normalize_peak(master, target_db=-1.5)
    out_srt.write_text("\n".join(srt_lines), encoding="utf-8")

    with tempfile.TemporaryDirectory() as td:
        narration_wav = Path(td) / "narration.wav"
        sf.write(str(narration_wav), master, SAMPLE_RATE, subtype="PCM_16")

        pad_sec = max(0.0, total_dur - video_dur)
        if pad_sec > 0.05:
            print(f"[Video] Holding final frame by {pad_sec:.2f}s so narration finishes cleanly.")
            vf = f"tpad=stop_mode=clone:stop_duration={pad_sec:.3f},format=yuv420p"
        else:
            vf = "format=yuv420p"

        cmd = [
            "ffmpeg", "-y",
            "-i", str(video_path),
            "-i", str(narration_wav),
        ]
        if video_has_audio and args.bg_volume > 0.0:
            af = (
                f"[0:a]volume={args.bg_volume:.2f}[bg];"
                f"[1:a]volume=1.0[vo];"
                f"[bg][vo]amix=inputs=2:duration=longest:dropout_transition=0:normalize=0[aout]"
            )
            cmd += [
                "-filter_complex", af,
                "-map", "0:v:0",
                "-map", "[aout]",
            ]
        else:
            cmd += [
                "-map", "0:v:0",
                "-map", "1:a:0",
            ]
        cmd += [
            "-vf", vf,
            "-c:v", "libx264", "-preset", "medium", "-crf", "20",
            "-c:a", "aac", "-b:a", args.bitrate, "-ar", "44100", "-ac", "2",
            "-t", f"{total_dur:.3f}",
            "-movflags", "+faststart",
            str(out_mp4),
            "-loglevel", "warning",
        ]
        print(f"[FFmpeg] Mixing narration with video (audio bitrate={args.bitrate})...")
        subprocess.run(cmd, check=True)

    final_dur = probe_duration(out_mp4)
    size_mb = out_mp4.stat().st_size / (1024 * 1024)
    print(f"[Done] {out_mp4.name}: duration={final_dur:.2f}s, size={size_mb:.2f} MB")


if __name__ == "__main__":
    main()
