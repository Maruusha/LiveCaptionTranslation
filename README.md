# Live Caption Translation

A Windows desktop app for live French ↔ English captions. Choose a microphone or the sound playing through your speakers or headphones. Speech recognition and translation run locally after model installation.

## Features

- Read the original caption first. Its translation appears in the same bubble when ready. An optional overlay shows the latest caption.
- Pause and resume the same recording while earlier captions finish. Reopen saved conversations, search all messages or search one chat, and finish pending translations later.
- Turn on speaker labels or choose which voices to remember. Each chunk gets at most one label, including when people talk over each other.
- Open **Graphs and detailed metrics** for CPU, memory, queue lengths and caption delays. Saved conversations retain a summary. **Open logs** shows recent diagnostic entries.

## Packages

| Package | Version | Purpose |
| --- | --- | --- |
| PySide6 | 6.12.0 | Desktop interface and overlay |
| NumPy | 2.5.4 | Audio data processing |
| sounddevice | 0.5.6 | Microphone capture |
| SoundCard | 0.4.6 | Computer audio capture |
| soxr | 1.1.0 | Audio sample-rate conversion |
| PyTorch (`torch`) | 2.14.1 | Tensor support for speech detection |
| ONNX Runtime | 1.31.0 | Runs the Silero speech detection model |
| silero-vad | 6.2.3 | Detects speech and silence |
| faster-whisper | 1.2.1 | Converts speech to captions |
| CTranslate2 | 4.8.3 | Runs speech recognition and translation models |
| PyAV (`av`) | 16.0.1 | Audio decoding for Whisper and local replay tools |
| SentencePiece | 0.2.2 | Prepares text for translation |
| sherpa-onnx | 1.12.33 | Speaker identification and offline diagnostics |

The development dependency **pytest 9.1.1** runs the automated tests. Python's built-in `sqlite3` module stores conversation history. The complete pinned package lists are in [requirements.txt](requirements.txt) and [requirements-dev.txt](requirements-dev.txt).

## Run the app

Use Windows and Python 3.12. From the project folder in PowerShell:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m app.main
```

If `.venv` is already set up, run only the last command.

The app also needs local model files in `models/`. They are not included in Git and must be installed separately; there is no automatic model downloader yet. The expected locations are:

```text
models/speech/faster-whisper-small/
models/translation/opus-mt-en-fr-ct2-int8/
models/translation/opus-mt-fr-en-ct2-int8/
models/speakers/nemo_en_titanet_small.onnx  # optional speaker detection
```

Check the installed files and recorded speaker-model checksums before starting the app:

```powershell
.\.venv\Scripts\python.exe -m app.diagnostics.preflight --verify-checksums
```

The check reports missing or malformed model metadata, missing weights and optional speaker assets. It does not open audio devices or load the models for inference. A local Whisper tokenizer is required.

See the [speaker model sources and checksums](app/speakers/MODELS.md) and the [project plan](PLAN.md).

## Data and tests

Conversation history and voice signatures are stored locally in `data/history.sqlite3`. Raw audio is processed in memory and is not saved as a recording. Logs are stored in `logs/`.

History uses SQLite write-ahead logging with normal synchronization. Committed captions survive an application crash. An operating-system crash or power loss can lose recent commits. Keep complete SQLite backups when preserving history. A backup can contain both transcripts and voice signatures.

Use **Back up…** in Conversations to save a consistent snapshot. **Restore copy…** verifies a backup and writes it to a new file. To open that copy, close the app and start it with `LIVE_CAPTION_HISTORY_PATH` set to the restored file in the launch environment.

Voice matching across conversations requires explicit approval. **Forget voice** removes reusable signatures and restores the original Person labels in linked conversations. Conversation-specific signatures stay with their saved conversations and are removed when those conversations are deleted. Existing backup files retain their copies.

To install test tools and run the tests:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe -m pytest
```

GitHub Actions runs the Windows tests on pull requests. To start them manually, choose **Actions → Tests → Run workflow**. For repeatable local measurements, see the [metrics and replay guide](Improvement-metrics.md). Open engineering work is in the [improvement plan](plan-to-improve.md).
