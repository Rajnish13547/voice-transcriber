"""Learn your voice from many recordings: it is the voice that keeps coming back."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import DATA_DIR, speakers
from .audio import SAMPLE_RATE, decode
from .merge import timestamp

REPORT_PATH = DATA_DIR / "voice_report.md"
CANDIDATES_PATH = DATA_DIR / "voice_candidates.npz"

# Two voices at least this similar are treated as the same person.
MATCH_THRESHOLD = 0.7
# A voice needs this much speech in an excerpt to give a dependable voiceprint.
MIN_VOICE_SECONDS = 15.0
# A second voice this widespread (relative to the first) means a person has to decide.
AMBIGUOUS_RATIO = 0.8


@dataclass
class Voice:
    file: str
    vector: np.ndarray
    seconds: float
    example_at: float  # where to listen to this voice in the original file


@dataclass
class Candidate:
    vector: np.ndarray
    matches: dict[str, tuple[Voice, float]]  # file -> (best matching voice, similarity)


def _best_matches(
    vector: np.ndarray, voices: list[Voice], threshold: float
) -> dict[str, tuple[Voice, float]]:
    matches: dict[str, tuple[Voice, float]] = {}
    for voice in voices:
        score = float(np.dot(vector, voice.vector))
        if score >= threshold and (voice.file not in matches or score > matches[voice.file][1]):
            matches[voice.file] = (voice, score)
    return matches


def recurring_voices(
    voices: list[Voice], threshold: float = MATCH_THRESHOLD, count: int = 2
) -> list[Candidate]:
    """The voices found in the most files, most widespread first."""
    found: list[Candidate] = []
    remaining = list(voices)
    while remaining and len(found) < count:

        def spread(seed: Voice) -> tuple[int, float]:
            matches = _best_matches(seed.vector, remaining, threshold)
            return len(matches), sum(score for _, score in matches.values())

        seed = max(remaining, key=spread)
        vector = seed.vector
        # Averaging across files removes the influence of any one room or phone position.
        for _ in range(2):
            matches = _best_matches(vector, remaining, threshold)
            if not matches:
                break
            mean = np.mean([v.vector for v, _ in matches.values()], axis=0)
            vector = mean / np.linalg.norm(mean)
        matches = _best_matches(vector, remaining, threshold)
        if not matches:
            break
        found.append(Candidate(vector, matches))
        remaining = [
            v for v in remaining if float(np.dot(vector, v.vector)) < threshold
        ]
    return found


def is_ambiguous(candidates: list[Candidate]) -> bool:
    return (
        len(candidates) > 1
        and len(candidates[1].matches) >= 2
        and len(candidates[1].matches) >= AMBIGUOUS_RATIO * len(candidates[0].matches)
    )


def voices_in_file(path: Path, minutes: float) -> list[Voice]:
    """Voiceprints of the people heard in an excerpt of one recording."""
    window = int(minutes * 60 * SAMPLE_RATE)
    # Take the excerpt after the first minute (often greetings or setup) when there is room.
    head = decode(path, 0.0, 60 + minutes * 60).samples
    samples = head[-window:]
    offset = (len(head) - len(samples)) / SAMPLE_RATE

    turns = speakers.diarize(samples, progress=False)
    embedder = speakers.Embedder()
    voices = []
    for cluster_turns in speakers.by_cluster(turns).values():
        seconds = speakers.talk_time(cluster_turns)
        if seconds < MIN_VOICE_SECONDS:
            continue
        vector = embedder.embed_turns(samples, cluster_turns)
        if vector is not None:
            longest = max(cluster_turns, key=lambda t: t.end - t.start)
            voices.append(Voice(path.name, vector, seconds, offset + longest.start))
    return voices


def closest_scores(vector: np.ndarray, voices: list[Voice]) -> dict[str, float]:
    """For each file, how alike its most similar voice is to `vector`."""
    scores: dict[str, float] = {}
    for voice in voices:
        score = float(np.dot(vector, voice.vector))
        scores[voice.file] = max(score, scores.get(voice.file, -1.0))
    return scores


def _report(
    files: list[str], candidates: list[Candidate], skipped: dict[str, str], voices: list[Voice]
) -> str:
    lines = ["# Voice learning report", ""]
    for number, candidate in enumerate(candidates, 1):
        lines += [
            f"## Voice {number}: heard in {len(candidate.matches)} of {len(files)} recordings",
            "",
            "| Recording | Match | Listen at |",
            "|---|---|---|",
        ]
        for name, (voice, score) in sorted(candidate.matches.items()):
            lines.append(f"| {name} | {score:.2f} | {timestamp(voice.example_at)} |")
        lines.append("")
    if candidates:
        missing = [f for f in files if f not in candidates[0].matches and f not in skipped]
        closest = closest_scores(candidates[0].vector, voices)
        lines += ["## Recordings where Voice 1 was not found", ""]
        lines += [f"- {name} (closest match {closest[name]:.2f})" for name in missing] or ["- none"]
    if skipped:
        lines += ["", "## Skipped", ""]
        lines += [f"- {name}: {reason}" for name, reason in skipped.items()]
    return "\n".join(lines) + "\n"


def learn_voice(paths: list[Path], minutes: float = 4.0) -> list[str]:
    """Find your voice across recordings and save it. Returns messages for the user."""
    voices: list[Voice] = []
    skipped: dict[str, str] = {}
    for index, path in enumerate(paths, 1):
        print(f"[{index}/{len(paths)}] Listening to {path.name}", flush=True)
        try:
            heard = voices_in_file(path, minutes)
        except (ValueError, OSError, RuntimeError) as exc:
            skipped[path.name] = str(exc)
            continue
        if heard:
            voices.extend(heard)
        else:
            skipped[path.name] = f"no one spoke for {MIN_VOICE_SECONDS:.0f}s in the excerpt"

    candidates = recurring_voices(voices)
    if not candidates or len(candidates[0].matches) < 2:
        raise ValueError(
            "No voice was found in two or more recordings, so yours cannot be identified. "
            "Use the 'enroll' command with a clip of only you."
        )

    speakers.save_voiceprint(candidates[0].vector)
    np.savez(CANDIDATES_PATH, *[c.vector for c in candidates], model=speakers.EMBEDDING_NAME)
    REPORT_PATH.write_text(
        _report([p.name for p in paths], candidates, skipped, voices), encoding="utf-8"
    )

    messages = [
        f"Saved Voice 1 as yours: heard in {len(candidates[0].matches)} of {len(paths)} recordings.",
        f"Details: {REPORT_PATH}",
    ]
    if is_ambiguous(candidates):
        messages.append(
            f"CHECK: Voice 2 appears almost as often ({len(candidates[1].matches)} recordings). "
            "Listen at the times in the report. If Voice 2 is you, run: learn-voice --use 2"
        )
    return messages


def use_candidate(number: int) -> None:
    if not CANDIDATES_PATH.exists():
        raise ValueError("Run learn-voice on your recordings first")
    with np.load(CANDIDATES_PATH) as data:
        key = f"arr_{number - 1}"
        if key not in data:
            raise ValueError(f"There is no Voice {number} in the last report")
        speakers.save_voiceprint(data[key])
