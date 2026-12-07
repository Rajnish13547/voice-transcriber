"""Reading damaged audio, protecting originals, and resumable batch runs."""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import av
import numpy as np

from transcriber import RECORDINGS_DIR, batch
from transcriber.audio import SAMPLE_RATE, decode
from transcriber.pipeline import check_output_dir


def write_aac(path: Path, seconds: float) -> None:
    rate = 48_000
    tone = (0.2 * np.sin(2 * np.pi * 220 * np.arange(int(seconds * rate)) / rate)).astype(np.float32)
    with av.open(str(path), "w", format="adts") as container:
        stream = container.add_stream("aac", rate=rate, layout="stereo")
        for start in range(0, len(tone), 1024):
            block = tone[start : start + 1024]
            frame = av.AudioFrame.from_ndarray(np.stack([block, block]), format="fltp", layout="stereo")
            frame.sample_rate = rate
            container.mux(stream.encode(frame))
        container.mux(stream.encode(None))


def damage_frames(path: Path, which: range) -> None:
    """Scramble the contents of some ADTS frames, leaving their headers intact."""
    data = bytearray(path.read_bytes())
    position, index = 0, 0
    while position + 7 <= len(data):
        length = ((data[position + 3] & 3) << 11) | (data[position + 4] << 3) | (data[position + 5] >> 5)
        if index in which:
            data[position + 7 : position + length] = b"\xff" * (length - 7)
        position, index = position + length, index + 1
    path.write_bytes(bytes(data))


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class DamagedAudio(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / "clip.aac"
        write_aac(self.path, 10)

    def test_healthy_file(self):
        audio = decode(self.path)
        self.assertAlmostEqual(len(audio.samples) / SAMPLE_RATE, 10, delta=0.1)
        self.assertEqual(audio.damaged_seconds, 0)

    def test_damaged_frames_become_silence_and_timing_is_kept(self):
        healthy = len(decode(self.path).samples)
        damage_frames(self.path, range(100, 150))
        before = digest(self.path)
        audio = decode(self.path)
        self.assertGreater(audio.damaged_seconds, 0.5)
        self.assertAlmostEqual(len(audio.samples) / SAMPLE_RATE, healthy / SAMPLE_RATE, delta=0.1)
        self.assertEqual(digest(self.path), before, "reading must not change the file")

    def test_excerpt(self):
        self.assertAlmostEqual(len(decode(self.path, 2, 5).samples) / SAMPLE_RATE, 3, delta=0.01)

    def test_garbage_is_a_clear_error(self):
        self.path.write_bytes(b"not audio at all" * 100)
        with self.assertRaises(ValueError):
            decode(self.path)


class Originals(unittest.TestCase):
    def test_output_inside_recordings_is_refused(self):
        for target in (RECORDINGS_DIR, RECORDINGS_DIR / "out", RECORDINGS_DIR / "x" / ".."):
            with self.assertRaises(ValueError):
                check_output_dir(target)

    def test_output_inside_any_batch_source_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                check_output_dir(Path(tmp) / "transcripts", Path(tmp))


class Batch(unittest.TestCase):
    def test_continues_past_failures_and_skips_finished_files(self):
        calls = []

        def fake(source, output_dir, **_):
            calls.append(source.name)
            if source.name == "b.aac":
                raise RuntimeError("boom")
            output_dir.mkdir(parents=True)
            (output_dir / "transcript.json").write_text(json.dumps({
                "source": source.name, "duration_seconds": 60, "recording_type": "test",
                "speakers": {"Me": {"seconds": 30}, "Interviewer": {"seconds": 10}}, "warnings": [],
            }))

        with tempfile.TemporaryDirectory() as tmp:
            source, output = Path(tmp) / "in", Path(tmp) / "out"
            source.mkdir()
            for name in ("a.aac", "b.aac", "c.aac", ".hidden.aac", "notes.txt"):
                (source / name).write_bytes(b"x")
            with mock.patch.object(batch, "transcribe_interview", fake):
                self.assertEqual(batch.transcribe_folder(source, output), 1)
                self.assertEqual(calls, ["a.aac", "b.aac", "c.aac"])
                calls.clear()
                batch.transcribe_folder(source, output)
                self.assertEqual(calls, ["b.aac"])
            summary = (output / "SUMMARY.md").read_text()
            self.assertIn("2 of 3 recordings transcribed", summary)
            self.assertIn("75%", summary)
            self.assertIn("boom", summary)


if __name__ == "__main__":
    unittest.main()
