# Voice Transcriber for Interviews

[![tests](https://github.com/Rajnish13547/voice-transcriber/actions/workflows/tests.yml/badge.svg)](https://github.com/Rajnish13547/voice-transcriber/actions/workflows/tests.yml)
[![license: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

**Turn your interview recordings into transcripts that show what you said and what you were asked.
Everything runs on your own Mac.**

It learns your voice from your own recordings, labels you **Me** and everyone else
**Interviewer**, and writes a timestamped transcript you can review.

## Example output

*An invented example of the format:*

> **[00:00:04] Interviewer:** Could you tell me about a project you are proud of?
>
> **[00:00:09] Me:** Sure. I built a dashboard that cut our weekly reporting from two days to an hour.
>
> **[00:00:17] Interviewer:** How did you measure that?

## Features

- **Local and private:** no recordings or transcripts leave your computer.
- **Knows your voice:** finds the voice that recurs across your recordings. No setup clip needed.
- **Long recordings and whole folders:** batch runs can be stopped and resumed.
- **Copes with phone recordings:** skips unreadable audio frames and keeps timestamps correct.
- **Honest output:** warns you where speaker labels are uncertain.
- **Never alters your originals:** audio files are only read.

## How it works

```mermaid
flowchart LR
    A[Recording] --> B[Decode to mono audio]
    B --> C[Split by speaker]
    C --> D[Match against your voice]
    B --> E[Speech to text]
    D --> F[Transcript: Me / Interviewer]
    E --> F
```

## Requirements

- A Mac with Apple Silicon (M1 or newer)
- Python 3.11
- About 3 GB of free disk space for packages and models
- Internet for the first run, to download models

## Install

```bash
git clone https://github.com/Rajnish13547/voice-transcriber.git
cd voice-transcriber
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Quick start

Put your recordings in a folder named `voice_recordings/` inside the project.

```bash
# 1. Learn your voice from the recordings (needs your voice in at least two)
python -m transcriber learn-voice

# 2. Transcribe one recording
python -m transcriber transcribe voice_recordings/interview.m4a

# 3. Or transcribe the whole folder
python -m transcriber transcribe-folder

# Prefer a browser? Open the upload page at http://127.0.0.1:8765
python -m transcriber web
```

With only one recording, teach it your voice from a clip of just you:
`python -m transcriber enroll my_voice.m4a`

## Your voice

`learn-voice` listens to a few minutes of each file and saves the voice heard in the most of them.
It writes `data/voice_report.md`, listing where each voice was found and a time to listen at. If the
saved voice is not yours, run `python -m transcriber learn-voice --use 2`.

## Output

| File | Contents |
|---|---|
| `transcripts/<name>/transcript.md` | The conversation, with times, speakers and warnings |
| `transcripts/<name>/transcript.json` | The same, plus every word with its timing |
| `transcripts/SUMMARY.md` | One line per recording after `transcribe-folder` |

`transcribe-folder` skips finished recordings; delete a recording's folder to redo it.

## Names and technical terms

Copy `vocabulary.example.txt` to `vocabulary.txt` and list names and terms that are likely to come
up, or pass `--vocab "Name, Term"`. Keep the list short and avoid acronyms that sound like everyday
words, which the model may then write by mistake.

## Options

For `transcribe` and `transcribe-folder`:

| Option | Default | Use |
|---|---|---|
| `--language` | `en` | `hi` for Hindi, `auto` to detect |
| `--model` | `turbo` | `large-v3` is slower and downloads about 3 GB |
| `--me-threshold` | `0.70` | Lower it if your speech is labelled as someone else |
| `--cluster-threshold` | `0.6` | Lower it if two people are merged into one |
| `--output` | `transcripts/...` | Another output folder |

## Speed

On one M2 Mac with 8 GB of memory, a 32-minute recording took about 14 minutes. For long runs, keep
the Mac awake: `caffeinate -i python -m transcriber transcribe-folder`

## Limitations

- Transcripts contain mistakes, especially in names, numbers, quiet speech and overlapping talk.
  Accuracy has not been measured against a reference transcript.
- Developed with Indian-accented English interviews. Hindi has not been tested.
- The speech model may drop fillers and short words.
- Speaker labels can be wrong for very short remarks and quick changes of speaker.
- All interviewers share one label.
- Voice thresholds were tuned on one person's phone recordings and may need adjusting for yours.
- File names from some phones contain a special space; use Tab completion to type them.

## Privacy and consent

Your recordings, transcripts, saved voice and vocabulary stay on your machine and are excluded from
git by [.gitignore](.gitignore). Recording a conversation may require the consent of everyone in it.
Check the rules that apply to you before recording.

## Roadmap

- [x] Transcripts that separate you from the interviewer
- [ ] Compare speech models on accented English
- [ ] Feedback on interview performance: answer length, structure, filler words

## Development

```bash
python -m unittest discover tests
```

| Path | Responsibility |
|---|---|
| `transcriber/audio.py` | Reading audio |
| `transcriber/speakers.py` | Speaker separation and voice matching |
| `transcriber/learn.py` | Learning your voice across recordings |
| `transcriber/asr.py` | Speech to text |
| `transcriber/merge.py` | Combining words with speakers |
| `transcriber/pipeline.py`, `batch.py` | One recording, or a folder |
| `transcriber/web.py`, `page.html` | Upload page |

## Credits

The models are downloaded on first use and are not part of this repository. Check their terms
before relying on them.

| Component | Used for | License |
|---|---|---|
| [Whisper large-v3-turbo](https://huggingface.co/openai/whisper-large-v3-turbo) ([MLX conversion](https://huggingface.co/mlx-community/whisper-large-v3-turbo)) | Speech to text | MIT (original model) |
| [mlx-whisper](https://github.com/ml-explore/mlx-examples) | Running Whisper on Apple Silicon | MIT |
| [pyannote segmentation 3.0](https://huggingface.co/pyannote/segmentation-3.0) | Finding speaker turns | MIT |
| [NVIDIA TitaNet-S](https://catalog.ngc.nvidia.com/orgs/nvidia/teams/nemo/models/titanet_small) | Telling voices apart | [NeMo Toolkit license](https://github.com/NVIDIA/NeMo/blob/main/LICENSE) |
| [sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx) | Running the speaker models | Apache-2.0 |

## License

[MIT](LICENSE)
