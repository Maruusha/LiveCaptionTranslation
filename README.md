# Live Caption Translation

A Windows desktop app that captions French or English speech and translates it into the other language. Choose a microphone or the sound playing through a headset or speakers, including browsers, media players and games. Capture, models and conversation history run locally.

## Run on Windows

Use Python 3.12. From the project folder in PowerShell, create the local environment and install the dependencies once.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --cache-dir .cache\pip -r requirements.txt
```

Install these model files locally. The app expects the following paths under `models/`.

| Path | Used for |
| --- | --- |
| `speech/faster-whisper-small/` | Multilingual Whisper small. Include the local tokenizer. |
| `translation/opus-mt-en-fr-ct2-int8/` | English to French |
| `translation/opus-mt-fr-en-ct2-int8/` | French to English |
| `speakers/nemo_en_titanet_small.onnx` | Optional live speaker labels |

Silero VAD ships with its Python package. Check the files, then start the app. On later launches, run the last command.

```powershell
.\.venv\Scripts\python.exe -m app.diagnostics.preflight --verify-checksums
.\.venv\Scripts\python.exe -m app.main
```

Preflight checks required files, JSON metadata and the recorded speaker-model hashes. Model paths and optional speaker assets are documented in the [asset manifest](app/core/model_assets.py) and [speaker model guide](app/speakers/MODELS.md).

## Use the app

- **Record.** Choose the audio source and spoken language, then click Start. Each original appears first. Its translation and optional speaker label update the same bubble. The timestamp shows when that speech began.
- **Pause or Stop.** Both drain accepted audio. Resume continues the same conversation while older captions finish. At Stop, **Translate later** leaves eligible translations pending. Reopen the conversation and choose **Finish pending translate captions** to finish them.
- **Browse.** Search across conversations in the sidebar or use **Search this chat**. **Refresh chat** keeps your place. The overlay displays live captions in a separate window.
- **Remember a speaker.** Live detection assigns up to one label per chunk. Only voices you approve are matched across conversations. **Forget voice** removes reusable signatures and restores session labels. Conversation-specific signatures stay with their conversations, and earlier backups retain their copies.
- **Inspect performance.** **Graphs and detailed metrics** shows CPU, RAM, queues and caption delays. Saved conversations retain a summary. **Open logs** opens the local log viewer.

## History and recovery

History defaults to `data/history.sqlite3`. Raw audio stays in memory. SQLite uses write-ahead logging with NORMAL synchronization. An application crash preserves committed work. A power loss can lose recent commits.

Use **Back up…** in the sidebar to save a consistent snapshot. **Restore copy…** checks the schema, relationships and search index before publishing a new file. To use the restored copy, close the app and launch it from PowerShell with the desired path.

```powershell
$env:LIVE_CAPTION_HISTORY_PATH = 'E:\Backups\history-restored.sqlite3'
.\.venv\Scripts\python.exe -m app.main
```

Use your actual restored file path. Remove the override with `Remove-Item Env:LIVE_CAPTION_HISTORY_PATH` to return to the default on your next launch.

## Packages and tests

| Component | Direct packages |
| --- | --- |
| Desktop UI, graphs and overlay | PySide6 |
| Capture and resampling | sounddevice, SoundCard, NumPy, soxr |
| Speech detection and captions | silero-vad, torch, onnxruntime, faster-whisper |
| Model inference, translation and audio decoding | ctranslate2, sentencepiece, av |
| Speaker identification and diagnostics | sherpa-onnx |
| History and tests | Python’s built-in sqlite3, pytest |

Exact versions are in [requirements.txt](requirements.txt) and [requirements-dev.txt](requirements-dev.txt).

```powershell
.\.venv\Scripts\python.exe -m pip install --cache-dir .cache\pip -r requirements-dev.txt
.\.venv\Scripts\python.exe -m pytest
```

GitHub Actions runs the Windows suite on pull requests. For a manual run, choose **Actions → Tests → Run workflow**. See the [product plan](PLAN.md), [engineering backlog](plan-to-improve.md) and [measurements](Improvement-metrics.md).
