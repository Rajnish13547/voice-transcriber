"""Combine recognised words with speaker turns, and render the transcript."""

import bisect
from collections import defaultdict

from .speakers import Turn

# A word further than this from any detected speech is most likely invented by the model.
MAX_GAP_SECONDS = 2.0
# Start a new paragraph when the same person pauses this long.
PARAGRAPH_PAUSE_SECONDS = 8.0


def assign_speakers(
    words: list[dict], turns: list[Turn], labels: dict[int, str]
) -> tuple[list[dict], list[dict]]:
    """Give each word a speaker label. Returns (labelled words, unplaced words)."""
    turns = sorted(turns, key=lambda t: t.start)
    starts = [t.start for t in turns]
    # longest_end[i] = latest end among turns[0..i], so the backward scan can stop early.
    longest_end, latest = [], 0.0
    for t in turns:
        latest = max(latest, t.end)
        longest_end.append(latest)

    labelled, unplaced = [], []
    for word in words:
        overlap: defaultdict[str, float] = defaultdict(float)
        nearest, nearest_gap = None, float("inf")

        i = bisect.bisect_right(starts, word["end"] + MAX_GAP_SECONDS) - 1
        while i >= 0 and longest_end[i] >= word["start"] - MAX_GAP_SECONDS:
            turn = turns[i]
            who = labels[turn.cluster]
            shared = min(word["end"], turn.end) - max(word["start"], turn.start)
            if shared > 0:
                overlap[who] += shared
            gap = max(0.0, -shared)
            if gap < nearest_gap:
                nearest, nearest_gap = who, gap
            i -= 1

        if overlap:
            speaker = max(overlap, key=overlap.get)
        elif nearest_gap <= MAX_GAP_SECONDS:
            speaker = nearest
        else:
            unplaced.append(word)
            continue
        labelled.append({**word, "speaker": speaker})
    return labelled, unplaced


def group_utterances(words: list[dict]) -> list[dict]:
    utterances: list[dict] = []
    for word in words:
        last = utterances[-1] if utterances else None
        if (
            last
            and last["speaker"] == word["speaker"]
            and word["start"] - last["end"] < PARAGRAPH_PAUSE_SECONDS
        ):
            last["text"] += word["text"]
            last["end"] = max(last["end"], word["end"])
        else:
            utterances.append({k: word[k] for k in ("speaker", "start", "end", "text")})
    for u in utterances:
        u["text"] = u["text"].strip()
    return utterances


def timestamp(seconds: float) -> str:
    hours, rest = divmod(int(seconds), 3600)
    minutes, secs = divmod(rest, 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


def to_markdown(result: dict) -> str:
    lines = [
        f"# Transcript: {result['source']}",
        "",
        f"- Length: {timestamp(result['duration_seconds'])}",
        f"- Speech model: {result['asr_model']}",
        f"- Recording type: {result['recording_type']}",
    ]
    for speaker, stats in result["speakers"].items():
        lines.append(
            f"- {speaker}: {stats['words']} words, about {timestamp(stats['seconds'])} of talking"
        )
    if result["warnings"]:
        lines += ["", "## Check before relying on this", ""]
        lines += [f"- {w}" for w in result["warnings"]]
    lines += ["", "## Conversation", ""]
    for u in result["utterances"]:
        lines += [f"**[{timestamp(u['start'])}] {u['speaker']}:** {u['text']}", ""]
    return "\n".join(lines)
