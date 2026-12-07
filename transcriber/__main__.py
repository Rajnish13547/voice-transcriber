"""Command line: python -m transcriber {learn-voice,enroll,transcribe,transcribe-folder,web}"""

import argparse
import sys
from pathlib import Path

from . import RECORDINGS_DIR, asr, speakers


def main() -> int:
    parser = argparse.ArgumentParser(prog="transcriber", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    learn = commands.add_parser("learn-voice", help="find your voice across many recordings")
    learn.add_argument("folder", type=Path, nargs="?", default=RECORDINGS_DIR)
    learn.add_argument("--minutes", type=float, default=4.0, help="excerpt length per recording")
    learn.add_argument("--use", type=int, help="save voice number N from the last report instead")

    enroll = commands.add_parser("enroll", help="save your voiceprint from audio of only you")
    enroll.add_argument("audio", type=Path)
    enroll.add_argument("--start", type=float, default=0.0, help="clip start, in seconds")
    enroll.add_argument("--end", type=float, help="clip end, in seconds")

    options = argparse.ArgumentParser(add_help=False)
    options.add_argument("--model", default=asr.DEFAULT_MODEL, help=f"{list(asr.MODELS)} or a HF repo")
    options.add_argument("--language", default="en", help="'en', 'hi', ... or 'auto'")
    options.add_argument("--vocab", help="names and technical terms likely to come up")
    options.add_argument("--me-threshold", type=float, default=speakers.DEFAULT_ME_THRESHOLD)
    options.add_argument(
        "--cluster-threshold", type=float, default=speakers.DEFAULT_CLUSTER_THRESHOLD
    )
    options.add_argument("--output", type=Path, help="output folder")

    run = commands.add_parser("transcribe", parents=[options], help="transcribe one recording")
    run.add_argument("audio", type=Path)

    batch = commands.add_parser(
        "transcribe-folder", parents=[options], help="transcribe every recording in a folder"
    )
    batch.add_argument("folder", type=Path, nargs="?", default=RECORDINGS_DIR)

    web = commands.add_parser("web", help="open the upload page on this computer")
    web.add_argument("--port", type=int, default=8765)

    args = parser.parse_args()
    try:
        if args.command == "enroll":
            from .audio import load_audio

            warnings = speakers.enroll(load_audio(args.audio, args.start, args.end))
            for warning in warnings:
                print(f"WARNING: {warning}")
            print(f"Voiceprint saved to {speakers.VOICEPRINT_PATH}")
        elif args.command == "learn-voice":
            from .batch import find_recordings
            from .learn import learn_voice, use_candidate

            if args.use is not None:
                use_candidate(args.use)
                print(f"Voice {args.use} saved as yours.")
            else:
                for message in learn_voice(find_recordings(args.folder), args.minutes):
                    print(message)
        elif args.command in ("transcribe", "transcribe-folder"):
            settings = dict(
                model=args.model,
                language=None if args.language == "auto" else args.language,
                vocabulary=args.vocab,
                me_threshold=args.me_threshold,
                cluster_threshold=args.cluster_threshold,
            )
            if args.command == "transcribe":
                from .pipeline import transcribe_interview

                transcribe_interview(args.audio, output_dir=args.output, **settings)
            else:
                from .batch import transcribe_folder

                if args.output:
                    settings["output"] = args.output
                return 1 if transcribe_folder(args.folder, **settings) else 0
        else:
            from .web import serve

            serve(args.port)
    except (FileNotFoundError, ValueError, RuntimeError, OSError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
