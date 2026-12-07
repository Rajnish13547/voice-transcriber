"""End-to-end: audio file in, labelled transcript out."""

import json
import time
from datetime import datetime
from pathlib import Path

from . import OUTPUT_DIR, RECORDINGS_DIR, VOCABULARY_PATH, asr, merge, speakers
from .audio import SAMPLE_RATE, decode

# Shorter damage than this is a harmless quirk of many phone recorders.
_REPORT_DAMAGE_SECONDS = 0.5


def check_output_dir(out: Path, source_dir: Path | None = None) -> None:
    """Nothing is ever written among the original recordings."""
    for protected in (RECORDINGS_DIR, source_dir):
        if protected and out.resolve().is_relative_to(protected.resolve()):
            raise ValueError(f"Output folder must be outside the recordings folder: {protected}")


def default_vocabulary(path: Path = VOCABULARY_PATH) -> str | None:
    """Names and terms from vocabulary.txt: separated by commas or new lines."""
    if not path.exists():
        return None
    terms = path.read_text(encoding="utf-8").replace("\n", ",").split(",")
    return ", ".join(t.strip() for t in terms if t.strip()) or None


def transcribe_interview(
    path: str | Path,
    model: str = asr.DEFAULT_MODEL,
    language: str | None = "en",
    vocabulary: str | None = None,
    me_threshold: float = speakers.DEFAULT_ME_THRESHOLD,
    cluster_threshold: float = speakers.DEFAULT_CLUSTER_THRESHOLD,
    output_dir: Path | None = None,
) -> Path:
    path = Path(path)
    out = output_dir or OUTPUT_DIR / f"{path.stem}_{datetime.now():%Y%m%d-%H%M%S}"
    check_output_dir(out)
    vocabulary = vocabulary or default_vocabulary()
    started = time.time()
    voiceprint = speakers.load_voiceprint()

    print("[1/4] Reading audio", flush=True)
    audio = decode(path)
    samples = audio.samples
    duration = len(samples) / SAMPLE_RATE

    print(f"[2/4] Separating speakers ({merge.timestamp(duration)} of audio)", flush=True)
    turns = speakers.diarize(samples, cluster_threshold)
    who = speakers.identify_me(samples, turns, voiceprint, me_threshold)
    warnings = list(who.warnings)
    if audio.damaged_seconds >= _REPORT_DAMAGE_SECONDS:
        warnings.append(
            f"{audio.damaged_seconds:.1f}s of damaged audio could not be read and is silent here."
        )
    if audio.cut_short:
        warnings.append(
            f"The file is damaged: reading stopped at {merge.timestamp(duration)}."
        )

    print("[3/4] Transcribing speech", flush=True)
    words = asr.transcribe_words(samples, model, language, vocabulary)

    print("[4/4] Writing transcript", flush=True)
    labelled, unplaced = merge.assign_speakers(words, turns, who.labels)
    if unplaced:
        warnings.append(
            f"{len(unplaced)} words fell where no speech was detected and were left out of the "
            "conversation (they are listed in transcript.json under 'unplaced_words')."
        )
    utterances = merge.group_utterances(labelled)

    stats = {}
    for label in sorted(set(who.labels.values()), key=lambda s: (s != "Me", s)):
        stats[label] = {
            "words": sum(w["speaker"] == label for w in labelled),
            "seconds": round(
                sum(t.end - t.start for t in turns if who.labels[t.cluster] == label), 1
            ),
        }

    result = {
        "source": path.name,
        "duration_seconds": round(duration, 1),
        "damaged_seconds": audio.damaged_seconds,
        "recording_type": speakers.KINDS[who.kind],
        "kind": who.kind,
        "asr_model": asr.MODELS.get(model, model),
        "language": language or "auto",
        "vocabulary": vocabulary,
        "processing_seconds": round(time.time() - started, 1),
        "warnings": warnings,
        "speakers": stats,
        "speaker_clusters": who.clusters,
        "utterances": utterances,
        "words": labelled,
        "unplaced_words": unplaced,
    }

    out.mkdir(parents=True, exist_ok=True)
    (out / "transcript.md").write_text(merge.to_markdown(result), encoding="utf-8")
    # Written last and in one step: its presence means the transcript is complete.
    partial = out / "transcript.json.part"
    partial.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    partial.replace(out / "transcript.json")
    for warning in warnings:
        print(f"WARNING: {warning}", flush=True)
    print(f"Done in {merge.timestamp(time.time() - started)}: {out / 'transcript.md'}", flush=True)
    return out
