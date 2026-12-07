"""Decode any common audio/video file to 16 kHz mono float32 (no system ffmpeg needed).

Source files are only ever opened for reading.
"""

from dataclasses import dataclass
from pathlib import Path

import av
import numpy as np

SAMPLE_RATE = 16_000
# A broken frame can claim any length; never fill more than this for a single one.
_MAX_FILL_SECONDS = 1.0


@dataclass
class Audio:
    samples: np.ndarray
    damaged_seconds: float = 0.0  # replaced with silence so later timestamps stay correct
    cut_short: bool = False  # reading stopped before the end of the file


def decode(path: str | Path, start: float = 0.0, end: float | None = None) -> Audio:
    """Read audio, skipping frames that cannot be decoded (common in phone recordings)."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Audio file not found: {path}")

    chunks: list[np.ndarray] = []
    damaged, cut_short, decoded_frames, produced = 0.0, False, 0, 0
    try:
        with av.open(str(path), "r") as container:
            if not container.streams.audio:
                raise ValueError(f"No audio track in {path.name}")
            stream = container.streams.audio[0]
            resampler = av.AudioResampler(format="flt", layout="mono", rate=SAMPLE_RATE)
            try:
                for packet in container.demux(stream):
                    try:
                        frames = packet.decode()
                    except av.error.FFmpegError:
                        seconds = float((packet.duration or 0) * (packet.time_base or 0))
                        seconds = min(max(seconds, 0.0), _MAX_FILL_SECONDS)
                        damaged += seconds
                        chunks.append(np.zeros(round(seconds * SAMPLE_RATE), dtype=np.float32))
                        produced += len(chunks[-1])
                        continue
                    for frame in frames:
                        decoded_frames += 1
                        for out in resampler.resample(frame):
                            chunks.append(out.to_ndarray().reshape(-1))
                            produced += len(chunks[-1])
                    if end is not None and produced >= end * SAMPLE_RATE:
                        break  # no need to read the rest of a long file
            except av.error.FFmpegError:
                cut_short = True
            if decoded_frames:
                chunks.extend(f.to_ndarray().reshape(-1) for f in resampler.resample(None))
    except av.error.FFmpegError as exc:
        raise ValueError(f"Could not read audio from {path.name}: {exc}") from exc

    if not decoded_frames:
        raise ValueError(f"No audio could be decoded from {path.name}")
    samples = np.concatenate(chunks).astype(np.float32)

    first = int(start * SAMPLE_RATE)
    last = len(samples) if end is None else int(end * SAMPLE_RATE)
    samples = samples[first:last]
    if len(samples) < SAMPLE_RATE:
        raise ValueError("Less than one second of audio in the selected range")
    return Audio(samples, round(damaged, 3), cut_short)


def load_audio(path: str | Path, start: float = 0.0, end: float | None = None) -> np.ndarray:
    return decode(path, start, end).samples
