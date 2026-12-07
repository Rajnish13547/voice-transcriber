"""Transcribe every recording in a folder, resumable, with a one-page summary."""

import json
from pathlib import Path

from . import OUTPUT_DIR
from .merge import timestamp
from .pipeline import check_output_dir, transcribe_interview

AUDIO_EXTENSIONS = {".aac", ".m4a", ".mp3", ".wav", ".ogg", ".opus", ".flac", ".mp4", ".mov", ".webm"}


def find_recordings(folder: Path) -> list[Path]:
    if not folder.is_dir():
        raise ValueError(f"Not a folder: {folder}")
    files = sorted(
        p for p in folder.iterdir()
        if p.is_file() and not p.name.startswith(".") and p.suffix.lower() in AUDIO_EXTENSIONS
    )
    if not files:
        raise ValueError(f"No audio files found in {folder}")
    return files


def _finished(out: Path, source: Path) -> dict | None:
    try:
        result = json.loads((out / "transcript.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return result if result.get("source") == source.name else None


def _summary(rows: list[tuple[Path, Path, dict | None, str]], output: Path) -> str:
    done = sum(result is not None for _, _, result, _ in rows)
    lines = [
        "# Transcript summary",
        "",
        f"{done} of {len(rows)} recordings transcribed.",
        "",
        "| Recording | Length | Type | Your share of talking | Notes |",
        "|---|---|---|---|---|",
    ]
    for source, out, result, error in rows:
        name = source.name.replace("|", "\\|")
        if result is None:
            note = error.replace("|", "\\|") or "not started"
            lines.append(f"| {name} | - | - | - | {note} |")
            continue
        total = sum(s["seconds"] for s in result["speakers"].values())
        mine = result["speakers"].get("Me", {}).get("seconds", 0)
        share = f"{mine / total:.0%}" if total and "Me" in result["speakers"] else "-"
        link = f"[{name}](<{(out / 'transcript.md').relative_to(output).as_posix()}>)"
        notes = " ".join(result["warnings"]).replace("|", "\\|")
        lines.append(
            f"| {link} | {timestamp(result['duration_seconds'])} | {result['recording_type']} "
            f"| {share} | {notes} |"
        )
    return "\n".join(lines) + "\n"


def transcribe_folder(folder: Path, output: Path = OUTPUT_DIR, **options) -> int:
    """Returns the number of recordings that failed."""
    check_output_dir(output, folder)
    files = find_recordings(folder)
    stems = [f.stem for f in files]
    targets = [output / (f.stem if stems.count(f.stem) == 1 else f.name) for f in files]
    results = [_finished(out, f) for f, out in zip(files, targets)]
    errors = [""] * len(files)
    output.mkdir(parents=True, exist_ok=True)

    def write_summary() -> None:
        rows = list(zip(files, targets, results, errors))
        (output / "SUMMARY.md").write_text(_summary(rows, output), encoding="utf-8")

    for i, (source, out) in enumerate(zip(files, targets)):
        if results[i]:
            print(f"=== {i + 1}/{len(files)} {source.name}: already done, skipping", flush=True)
            continue
        print(f"=== {i + 1}/{len(files)} {source.name}", flush=True)
        try:
            transcribe_interview(source, output_dir=out, **options)
            results[i] = _finished(out, source)
        except Exception as exc:  # one bad file must not stop an overnight run
            errors[i] = f"failed: {type(exc).__name__}: {exc}"
            print(f"ERROR: {source.name}: {errors[i]}", flush=True)
        write_summary()

    write_summary()
    failed = sum(bool(e) for e in errors)
    print(f"Summary: {output / 'SUMMARY.md'} ({failed} failed)", flush=True)
    return failed
