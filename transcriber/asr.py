"""Speech-to-text with word timestamps. Add new engines here to compare them."""

from contextlib import contextmanager
from dataclasses import replace
from importlib import import_module

import numpy as np

MODELS = {
    "turbo": "mlx-community/whisper-large-v3-turbo",  # ~1.6 GB, fast
    "large-v3": "mlx-community/whisper-large-v3-mlx",  # ~3 GB, slower
}
DEFAULT_MODEL = "turbo"


@contextmanager
def _vocabulary_hint(repo: str, vocabulary: str | None):
    """Show the model your names and terms in every 30 s window of the recording.

    The library's own `initial_prompt` only reaches the first window when earlier text is not
    carried forward, so the hint is added to each decoding step instead.
    """
    if not vocabulary:
        yield
        return
    import mlx.core as mx
    from mlx_whisper.tokenizer import get_tokenizer

    # The library's loader caches the model, so transcribe() receives this same object.
    model = import_module("mlx_whisper.transcribe").ModelHolder.get_model(repo, mx.float16)
    tokenizer = get_tokenizer(model.is_multilingual, num_languages=model.num_languages)
    # A bare list: any introductory words tend to leak into unclear parts of the transcript.
    hint = tokenizer.encode(f" {vocabulary.strip().rstrip('.')}.")
    original = model.decode

    def decode(mel, options):
        return original(mel, replace(options, prompt=hint + list(options.prompt or [])))

    model.decode = decode
    try:
        yield
    finally:
        del model.decode


def transcribe_words(
    samples: np.ndarray,
    model: str = DEFAULT_MODEL,
    language: str | None = "en",
    vocabulary: str | None = None,
) -> list[dict]:
    """Return [{"start", "end", "text"}] for every recognised word."""
    import mlx_whisper

    repo = MODELS.get(model, model)
    with _vocabulary_hint(repo, vocabulary):
        result = mlx_whisper.transcribe(
            samples,
            path_or_hf_repo=repo,
            language=language,
            word_timestamps=True,
            # Stops one mistake from snowballing into repeated text on long recordings.
            condition_on_previous_text=False,
            # Skip invented text over long silences.
            hallucination_silence_threshold=2.0,
            verbose=False,  # shows a progress bar
        )
    return [
        {"start": float(w["start"]), "end": float(w["end"]), "text": w["word"]}
        for segment in result["segments"]
        for w in segment.get("words", [])
        if w["word"].strip()
    ]
