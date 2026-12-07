"""Speaker separation (diarization) and matching each speaker against your voiceprint."""

import tarfile
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import DATA_DIR, MODELS_DIR
from .audio import SAMPLE_RATE

_RELEASES = "https://github.com/k2-fsa/sherpa-onnx/releases/download"
_SEGMENTATION_URL = (
    f"{_RELEASES}/speaker-segmentation-models/sherpa-onnx-pyannote-segmentation-3-0.tar.bz2"
)
# The release tag really is spelled "recongition" upstream.
# Chosen by testing on phone recordings of interviews: TitaNet scored the same person 0.91-0.95
# across recordings and different people 0.14-0.50. WeSpeaker ResNet34 and CAM++ overlapped badly.
EMBEDDING_NAME = "nemo_en_titanet_small.onnx"
_EMBEDDING_URL = f"{_RELEASES}/speaker-recongition-models/{EMBEDDING_NAME}"

VOICEPRINT_PATH = DATA_DIR / "voiceprint.npz"

# Cosine similarity at or above this means "this speaker is you". Tune with --me-threshold.
# Across 25 phone recordings, files with the learned voice scored 0.82-0.96 and the rest 0.64 or less.
DEFAULT_ME_THRESHOLD = 0.70
# Larger value = fewer speaker clusters. Extra clusters are harmless here, because every
# cluster is mapped to "Me" or "Interviewer"; merging two people into one is not.
DEFAULT_CLUSTER_THRESHOLD = 0.6
# How far the analysis window moves each step, as a share of its length. 0.25 is several times
# faster than the library default of 0.1.
WINDOW_SHIFT_RATIO = 0.25
# Scores between this and the "me" threshold are unclear (for example you muttering a
# calculation). They are settled by comparing with the clear voices in the same recording.
UNCLEAR_FROM = 0.50


@dataclass
class Turn:
    start: float
    end: float
    cluster: int


def _download(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    partial = dest.with_suffix(dest.suffix + ".part")
    print(f"Downloading {dest.name} ...", flush=True)
    urllib.request.urlretrieve(url, partial)
    partial.replace(dest)


def ensure_models() -> tuple[Path, Path]:
    segmentation = MODELS_DIR / "segmentation.onnx"
    if not segmentation.exists():
        archive = MODELS_DIR / "segmentation.tar.bz2"
        _download(_SEGMENTATION_URL, archive)
        with tarfile.open(archive) as tar:
            # Read the single file we need instead of extracting the whole archive.
            member = tar.extractfile("sherpa-onnx-pyannote-segmentation-3-0/model.onnx")
            segmentation.write_bytes(member.read())
        archive.unlink()

    embedding = MODELS_DIR / EMBEDDING_NAME
    if not embedding.exists():
        _download(_EMBEDDING_URL, embedding)
    return segmentation, embedding


def _normalise(vector: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(vector)
    return vector / norm if norm else vector


def diarize(
    samples: np.ndarray,
    cluster_threshold: float = DEFAULT_CLUSTER_THRESHOLD,
    num_threads: int = 4,
    progress: bool = True,
) -> list[Turn]:
    import sherpa_onnx

    segmentation, embedding = ensure_models()
    config = sherpa_onnx.OfflineSpeakerDiarizationConfig(
        segmentation=sherpa_onnx.OfflineSpeakerSegmentationModelConfig(
            pyannote=sherpa_onnx.OfflineSpeakerSegmentationPyannoteModelConfig(
                model=str(segmentation), window_shift_ratio=WINDOW_SHIFT_RATIO
            ),
            num_threads=num_threads,
        ),
        embedding=sherpa_onnx.SpeakerEmbeddingExtractorConfig(
            model=str(embedding), num_threads=num_threads
        ),
        clustering=sherpa_onnx.FastClusteringConfig(num_clusters=-1, threshold=cluster_threshold),
        min_duration_on=0.3,
        min_duration_off=0.5,
    )
    if not config.validate():
        raise RuntimeError("Speaker model configuration is invalid; delete models/ and retry")

    last_percent = -10

    def on_progress(done: int, total: int) -> int:
        nonlocal last_percent
        percent = 100 * done // max(total, 1)
        if progress and percent >= last_percent + 10:
            last_percent = percent
            print(f"  separating speakers: {percent}%", flush=True)
        return 0

    result = sherpa_onnx.OfflineSpeakerDiarization(config).process(samples, callback=on_progress)
    return [Turn(s.start, s.end, s.speaker) for s in result.sort_by_start_time()]


class Embedder:
    def __init__(self, num_threads: int = 4):
        import sherpa_onnx

        _, model = ensure_models()
        self._extractor = sherpa_onnx.SpeakerEmbeddingExtractor(
            sherpa_onnx.SpeakerEmbeddingExtractorConfig(model=str(model), num_threads=num_threads)
        )

    def _embed_chunk(self, chunk: np.ndarray) -> np.ndarray | None:
        stream = self._extractor.create_stream()
        stream.accept_waveform(SAMPLE_RATE, chunk)
        stream.input_finished()
        if not self._extractor.is_ready(stream):
            return None
        return _normalise(np.array(self._extractor.compute(stream), dtype=np.float32))

    def embed_turns(
        self, samples: np.ndarray, turns: list[Turn], max_seconds: float = 120.0
    ) -> np.ndarray | None:
        """Duration-weighted voice embedding over the longest turns (the most reliable ones)."""
        total, weighted = 0.0, None
        for turn in sorted(turns, key=lambda t: t.end - t.start, reverse=True):
            clip = samples[int(turn.start * SAMPLE_RATE) : int(turn.end * SAMPLE_RATE)]
            # Split long turns so one noisy stretch cannot dominate.
            for offset in range(0, len(clip), 10 * SAMPLE_RATE):
                chunk = clip[offset : offset + 10 * SAMPLE_RATE]
                vector = self._embed_chunk(chunk)
                if vector is None:
                    continue
                seconds = len(chunk) / SAMPLE_RATE
                weighted = vector * seconds if weighted is None else weighted + vector * seconds
                total += seconds
            if total >= max_seconds:
                break
        return None if weighted is None else _normalise(weighted)


def by_cluster(turns: list[Turn]) -> dict[int, list[Turn]]:
    clusters: dict[int, list[Turn]] = {}
    for turn in turns:
        clusters.setdefault(turn.cluster, []).append(turn)
    return clusters


def talk_time(turns: list[Turn]) -> float:
    return sum(t.end - t.start for t in turns)


def enroll(samples: np.ndarray) -> list[str]:
    """Save your voiceprint from audio that is (mostly) only you. Returns warnings."""
    turns = diarize(samples)
    if not turns:
        raise ValueError("No speech detected in the voice sample")
    clusters = by_cluster(turns)
    main = max(clusters.values(), key=talk_time)
    main_seconds = talk_time(main)
    if main_seconds < 10:
        raise ValueError(
            f"Only {main_seconds:.0f}s of speech found. Record at least 30s of yourself talking."
        )

    warnings = []
    if main_seconds < 30:
        warnings.append(f"Only {main_seconds:.0f}s of speech used; 60s or more is more reliable.")
    share = main_seconds / talk_time(turns)
    if share < 0.85:
        warnings.append(
            f"The sample seems to contain more than one voice (main voice = {share:.0%}). "
            "Only the main voice was used."
        )

    vector = Embedder().embed_turns(samples, main)
    if vector is None:
        raise ValueError("Could not compute a voiceprint from this sample")
    save_voiceprint(vector)
    return warnings


def save_voiceprint(vector: np.ndarray) -> None:
    VOICEPRINT_PATH.parent.mkdir(parents=True, exist_ok=True)
    np.savez(VOICEPRINT_PATH, embedding=vector, model=EMBEDDING_NAME)


def load_voiceprint() -> np.ndarray | None:
    if not VOICEPRINT_PATH.exists():
        return None
    with np.load(VOICEPRINT_PATH) as data:
        if str(data["model"]) != EMBEDDING_NAME:
            raise ValueError("Voiceprint was made with a different model; enroll your voice again")
        return data["embedding"]


@dataclass
class Identification:
    labels: dict[int, str]  # cluster -> "Me", "Interviewer" or "Speaker N"
    clusters: list[dict]  # per-cluster talk time and similarity, for checking
    kind: str  # one of KINDS
    warnings: list[str]


KINDS = {
    "conversation": "you and at least one other person",
    "only_you": "only your voice",
    "without_you": "your voice was not found",
    "unverified": "no saved voice, so 'Me' is a guess",
    "no_speech": "no speech detected",
}
# Other people must talk at least this much for a recording to count as a conversation.
_MIN_OTHER_SECONDS = 10.0
_MIN_OTHER_SHARE = 0.05
# Mention unclear speech in the transcript's warnings once it adds up to this much.
_MIN_UNCLEAR_SECONDS = 10.0


def settle_unclear(
    vectors: dict[int, np.ndarray], talk: dict[int, float], scores: dict[int, float],
    me_threshold: float,
) -> dict[int, bool]:
    """For each unclear cluster: is it closer to your voice here than to the other voices here?

    Empty if the recording lacks a clear example of both you and someone else.
    """

    def centre(clusters: list[int]) -> np.ndarray:
        return _normalise(sum(vectors[c] * talk[c] for c in clusters))

    mine = [c for c, s in scores.items() if s >= me_threshold]
    others = [c for c, s in scores.items() if s < UNCLEAR_FROM]
    if not mine or not others:
        return {}
    me, other = centre(mine), centre(others)
    return {
        c: float(vectors[c] @ me) > float(vectors[c] @ other)
        for c, s in scores.items()
        if UNCLEAR_FROM <= s < me_threshold
    }


def label_clusters(
    talk: dict[int, float], scores: dict[int, float | None], has_voiceprint: bool,
    me_threshold: float, unclear: dict[int, bool] | None = None,
) -> Identification:
    """Name each speaker cluster from its talk time and similarity to your voice."""
    if not talk:
        return Identification({}, [], "no_speech", ["No speech was detected."])
    order = sorted(talk, key=talk.get, reverse=True)
    warnings: list[str] = []

    if not has_voiceprint:
        mine = {order[0]}
        warnings.append(
            "No voiceprint saved, so 'Me' is a GUESS: the person who talked the most. "
            "Run learn-voice or enroll for reliable labels."
        )
    else:
        mine = {c for c in order if scores.get(c) is not None and scores[c] >= me_threshold}
        mine |= {c for c, is_me in (unclear or {}).items() if is_me}

    if mine:
        labels = {c: "Me" if c in mine else "Interviewer" for c in order}
        others = sum(talk[c] for c in order if c not in mine)
        if not has_voiceprint:
            kind = "unverified"
        elif others >= max(_MIN_OTHER_SECONDS, _MIN_OTHER_SHARE * sum(talk.values())):
            kind = "conversation"
        else:
            kind = "only_you"
            warnings.append("Only your voice was found in any quantity (solo recording).")
    else:
        labels = {c: f"Speaker {i}" for i, c in enumerate(order, 1)}
        kind = "without_you"
        known = [s for s in scores.values() if s is not None]
        closest = f" (closest match {max(known):.2f}, needed {me_threshold:.2f})" if known else ""
        warnings.append(f"Your voice was not found{closest}, so nobody is labelled 'Me'.")

    clusters = [
        {
            "cluster": c,
            "talk_seconds": round(talk[c], 1),
            "similarity_to_me": None if scores.get(c) is None else round(scores[c], 3),
            "label": labels[c],
        }
        for c in order
    ]
    return Identification(labels, clusters, kind, warnings)


def identify_me(
    samples: np.ndarray,
    turns: list[Turn],
    voiceprint: np.ndarray | None,
    me_threshold: float = DEFAULT_ME_THRESHOLD,
) -> Identification:
    """Decide which speaker clusters are you."""
    clusters = by_cluster(turns)
    vectors: dict[int, np.ndarray] = {}
    if voiceprint is not None and clusters:
        embedder = Embedder()
        for cluster, cluster_turns in clusters.items():
            vector = embedder.embed_turns(samples, cluster_turns)
            if vector is not None:
                vectors[cluster] = vector
    talk = {c: talk_time(t) for c, t in clusters.items()}
    known = {c: float(np.dot(v, voiceprint)) for c, v in vectors.items()}
    unclear = settle_unclear(vectors, talk, known, me_threshold)
    scores = {c: known.get(c) for c in clusters}
    result = label_clusters(talk, scores, voiceprint is not None, me_threshold, unclear)

    doubtful = [t for t in turns if t.cluster in unclear]
    seconds = talk_time(doubtful)
    if seconds >= _MIN_UNCLEAR_SECONDS:
        longest = sorted(doubtful, key=lambda t: t.start - t.end)[:5]
        places = ", ".join(_clock(t.start) for t in sorted(longest, key=lambda t: t.start))
        result.warnings.append(
            f"About {seconds:.0f}s of speech had an unclear voice match. "
            f"Check the speaker labels around {places}."
        )
    return result


def _clock(seconds: float) -> str:
    hours, rest = divmod(int(seconds), 3600)
    return f"{hours:02d}:{rest // 60:02d}:{rest % 60:02d}"
