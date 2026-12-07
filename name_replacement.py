"""Replace detected person names in plain text."""

import argparse
from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path
import sys
from typing import Any

MODEL_ID = "nikhilgawai007/token_classification_NER"
REPLACEMENT = "XXXXX"


def load_detector() -> Callable[[str], Iterable[Mapping[str, Any]]]:
    """Load the pretrained NER model once and return a reusable detector."""
    # Import Transformers only when the CLI has nonblank text to process.
    from transformers import pipeline

    # Group tokens into entity spans and overlap adjacent windows by 64 tokens
    # so the model can use nearby context when processing long text.
    return pipeline(
        "token-classification",
        model=MODEL_ID,
        aggregation_strategy="simple",
        stride=64,
        device="cpu",
    )


def replace_names(text: str, detections: Iterable[Mapping[str, Any]]) -> str:
    """Replace detected names with XXXXX using offsets into the original text."""
    spans: list[tuple[int, int]] = []
    for detection in detections:
        if detection["entity_group"] != "person":
            continue
        # Each offset pair identifies the first character and the exclusive end.
        start, end = detection["start"], detection["end"]
        if type(start) is not int or type(end) is not int or not 0 <= start < end <= len(text):
            raise ValueError("The model returned an invalid person-name span.")
        spans.append((start, end))

    if not spans:
        return text

    # Merge overlapping results so each covered section gets one placeholder.
    merged: list[tuple[int, int]] = []
    for start, end in sorted(spans):
        if merged and start < merged[-1][1]:
            previous_start, previous_end = merged[-1]
            merged[-1] = (previous_start, max(previous_end, end))
        else:
            merged.append((start, end))

    # Copy the text between names and join once to preserve spacing and punctuation.
    parts = []
    cursor = 0
    for start, end in merged:
        parts.extend((text[cursor:start], REPLACEMENT))
        cursor = end
    parts.append(text[cursor:])
    return "".join(parts)


def process_text(
    text: str,
    detect: Callable[[str], Iterable[Mapping[str, Any]]],
) -> str:
    """Use the supplied detector to find names, skipping inference for blank input."""
    if not text or text.isspace():
        return text
    return replace_names(text, detect(text))


def main(argv: Sequence[str] | None = None) -> int:
    """Read a UTF-8 file, print the result, and return the CLI exit status."""
    parser = argparse.ArgumentParser(description="Replace detected person names with XXXXX.")
    parser.add_argument("file", type=Path, help="UTF-8 text file to process")
    args = parser.parse_args(argv)

    try:
        # Keep the input's original line endings when reading it as text.
        with args.file.open(encoding="utf-8", newline="") as source:
            text = source.read()
    except (OSError, UnicodeError) as error:
        print(f"Error reading {args.file}: {error}", file=sys.stderr)
        return 1

    try:
        # Load the model only when there is text to analyze.
        if text and not text.isspace():
            text = process_text(text, load_detector())
    except Exception as error:
        # Model loading and inference can raise library-specific exceptions.
        print(f"Error processing text: {error}", file=sys.stderr)
        return 1

    try:
        sys.stdout.write(text)
        sys.stdout.flush()
    except BrokenPipeError:
        # Prevent a second flush error during interpreter shutdown.
        sys.stdout = sys.stderr
        return 1
    except (OSError, UnicodeError) as error:
        print(f"Error writing output: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("Interrupted.", file=sys.stderr)
        raise SystemExit(130) from None
