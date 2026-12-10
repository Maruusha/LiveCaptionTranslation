# Local French ↔ English Live Captions

## Goal and rules

A Windows desktop app for local microphone/computer-audio captions, French ↔ English translation, optional speaker labels, and saved conversations.

- Run offline after models are installed. Keep audio, text, and voice signatures local; do not save raw audio by default.
- Save every final caption and visible skip/error to history; users can delete conversations afterward.
- Work and verify in small stages. Finish major runtime validation before the WhatsApp-inspired UI redesign, then package the app.
- Use project-local environments, packages, models, caches, and helpers. Use `.venv`; use local `.conda` only if needed. Do not install globally.
- Keep one Whisper worker: multiple workers previously harmed game performance on this PC.
- Make Git changes only when requested. Keep the current branch, main, and develop locally.

## Stack and files

| Component | Current choice |
|---|---|
| UI | PySide6 widgets |
| Microphone / computer output | sounddevice / SoundCard WASAPI loopback |
| Conversion / speech detection | soxr to mono 16 kHz / package-bundled Silero ONNX VAD |
| Captions | faster-whisper small, CPU INT8, one worker with four CPU threads |
| Translation | Marian OPUS-MT FR→EN and EN→FR through CTranslate2 INT8 |
| Live speaker labels | sherpa-onnx TitaNet embeddings, one CPU thread |
| Offline speaker diagnostic | sherpa-onnx segmentation + embeddings, two CPU threads |
| History | SQLite, WAL, FTS5, schema version 5 |
| Packaging | PyInstaller planned |

See the [runtime pins](requirements.txt), [test dependencies](requirements-dev.txt) and [speaker model checksums](app/speakers/MODELS.md).

```text
.venv/                 Local Python environment
.cache/                Package/download/test caches
models/speech/         faster-whisper-small
models/translation/    OPUS-MT CTranslate2 INT8, both directions
models/speakers/       TitaNet, segmentation model, evaluation sample
data/history.sqlite3   Conversations and speaker data
logs/application.log   Rotating diagnostics
vendor/ or tools/      Future bundled helpers
```

These generated/local directories stay outside Git. UI settings use Qt's application configuration directory unless LIVE_CAPTION_SETTINGS_PATH overrides it. LIVE_CAPTION_HISTORY_PATH overrides history. Tests use in-memory stores by default and temporary files for disk-specific checks.

GitHub Desktop Git on this PC: `C:\Users\duong\AppData\Local\GitHubDesktop\app-3.6.7\resources\app\git\cmd\git.exe`.
Locate the newest app-* copy after Desktop updates; never hardcode it in the application.

The [README](README.md) covers installation, launch and tests.

For a separate live test, point `LIVE_CAPTION_HISTORY_PATH` at a test database under `.cache/test-audio/`. Set the override for the test process so your usual launch still opens your regular history. At the end of the run, stop capture, close the test copy normally, and verify that the process exited and released its history lock.

## Processing and controls

```text
Microphone OR selected computer output
  → bounded native queue → mono 16 kHz → bounded processed queue
  → Silero VAD → completed speech chunks
      ├→ one Whisper worker → save and show the original caption
      │                    └→ FR/EN gate → translation → update the same caption
      └→ optional speaker embedding → attach the speaker to the matching caption
```

- Only one source is active. Computer audio covers the selected speaker/headphone endpoint: browsers, players, calls, games. Protected media/unusual drivers may need a virtual cable. Per-app capture is future work.
- Audio queues hold five seconds each. The main recognition, speaker and translation queues hold eight jobs each. When the oldest waiting speech reaches 60 seconds, Whisper takes the newest waiting chunk next. It keeps older speech in memory for up to 32 chunks, 120 seconds and 8 MiB and processes it when the live queue is clear. If translation falls behind, the original stays saved and its translation can be finished later.
- The microphone and computer-audio recorders use one shared caption pipeline. Queue drops preserve the missing interval on the timeline and split speech at the gap.
- Speech chunks: user maximum 5–60 seconds, default 30; silence can finish sooner. Silero defaults: threshold 0.5, 400 ms end silence, 100 ms padding, 200 ms minimum segment. Sensitivity adjusts the threshold.
- The chat orders captions by speech time, even when older audio is processed later. The sidebar previews the latest speech in each conversation. Translation and speaker results update the matching message.
- With four or more live chunks waiting for Whisper, the app skips new speaker checks and defers new eligible translations. Already accepted optional work can finish. Pause and Stop turn off this live policy.
- A failed history save stops new audio and keeps up to 64 writes in memory. The app marks unsaved captions and offers **Retry saving history** after Stop. Close with unsaved changes offers **Retry**, **Keep open** or **Discard**. Caption and speaker writes roll back together and can be retried without duplicate rows.
- Automatic locks to French or English after five confident detections in a row (at least 90%). It rechecks every fifth chunk while locked and returns to detection when it finds a confident language change or three weak captions in a row. It retries the third weak chunk unless it was already a detection check. Empty results count as possible silence. Older deferred chunks use detection independently. Manual French/English keep using the selected language. Only French and English are translated.
- Pause stops capture and finalizes VAD audio. Caption queues keep processing. Resume reuses the session, models, and speaker clusters without waiting for caption queues. Cold VAD loading can still delay the initial pause boundary.
- Stop drains work in the background and shows an estimate. **Hide progress** hides the dialog. **Skip remaining** cancels queued work. **Translate later** finishes accepted speech, saves pending translations, and lets the active translation finish safely.
- Shutdown waits for actual pipeline completion instead of releasing the session after a fixed model timeout. Audio/VAD failures mark it incomplete. Stop keeps the app open; accepted main-window close requests exit.
- Runtime states: idle, starting, live, pausing, paused, resuming, stopping, error. Database statuses: live, paused, incomplete, completed. Startup acquires a lock on the history file before recovering interrupted live or paused sessions. Another instance can open a different history file.

## UI and speaker behavior

- Saved conversations appear on the left, newest first, with search, date, preview, status, rename, delete and maintenance controls. Messages on the right show the speaker, time, original and translation.
- The sidebar search groups matching conversation titles and messages across history. **Search this chat** finds messages only in the open conversation. Both search originals and translations. Select a message result to jump to it.
- **Hide** sits beside **Conversations** in the sidebar. **Show conversations** appears above the chat when the sidebar is hidden.
- **Finish pending translate captions** translates saved originals with the local models, including after a restart. Captions whose translation failed can be retried from the same button.
- **Refresh chat** above the messages reloads the open conversation and updates the sidebar while preserving the selection, search and both scroll positions. New messages auto-scroll when you are near the bottom. **To bottom** jumps to the latest caption.
- **Graphs and detailed metrics** opens a separate window for app CPU, RAM, and caption and translation queues. Graphs show up to 15 minutes of the current or latest run. A final performance summary is saved with each recording and can be reopened from its conversation. **Open logs** opens a separate viewer for the live log and its three backups.
- Persist source/device, language/display modes, chunk/sensitivity/voice-match controls, speaker detection, window/sidebar layout, and overlay appearance/visibility/geometry. Never start capture automatically; missing devices fall back to available ones.
- Overlay: movable, resizable, always on top; configurable font, colours, opacity, click-through. DPI/multiple-monitor/game checks remain open.
- Keep speakers left-aligned. Labels continue Person A…Z, AA, AB… without an application-level cap. A future explicit **You** action may right-align one speaker; never assume the first voice is the user.
- Detection is optional, initially off, and restored if previously enabled. Compare each chunk with up to five signatures per session speaker and approved remembered profiles. Voice match 1–9 maps to similarity 0.49–0.81; default 5 = 0.65. Speech shorter than 0.8 seconds stays Unknown.
- **Live limitation:** one embedding/label per chunk. Live mode does not reliably split speaker changes within a chunk or flag overlap. The separate offline diagnostic supports timeline analysis. Mixed-chunk handling, overlap flags, quality filtering, candidate confirmation, and false-match tuning remain unfinished.
- Create a permanent person only through **Remember or rename speaker…**. Manager actions: rename, recognition enable/disable, merge, Forget voice, delete. Voice matching is a guess, never identity proof.
- Management works idle or after paused caption work drains. Workers reload approved changes before the next chunk. Forget/delete keep conversation text and restore Person labels. Merge keeps up to five distinct signatures. Session signatures can refresh an approved profile; stronger quality filtering remains pending.
- Current captions are final chunks only. Future previews must update one stable bubble, avoid saving/translating revisions, and replace it with final text. Manual editing is separate future work.

## History, logging, and performance

- SQLite stores sessions, messages, speaker profiles and signatures. `session_events` records pauses, resumes and audio gaps. `message_completion_times` stores model completion timestamps and `session_performance` stores the final summary. The chat shows the local time at which speech started.
- FTS5 searches caption/translation text alongside title search. Closed-session deletion cascades through session data. Approved signatures survive conversation deletion with null provenance; delete-all preserves active sessions.
- History search waits briefly after typing. The sidebar and chat load pages in the background. Scroll up in a conversation for older captions and timeline events. When live updates build up, visible changes refresh first and newly saved captions are recovered in bounded batches.
- Fresh databases start at schema v5 with foreign keys, indexes, and FTS5. Startup checks the version of existing history and opens compatible files. Maintenance checks, optimizes, and vacuums healthy databases.
- Log to terminal and logs/application.log: four files total (current + three backups), 2 MiB each, about 8 MiB total. Native crash tracing follows the current log across rotation. Include lifecycle, device changes, manual refresh, drops, warnings, timings. Never log raw audio, caption text, signatures, or secrets.
- Simple stats count CPU across cores, so 200% means two cores’ worth of work. The performance window shows CPU as a share of the whole machine, along with queue peaks, session phases and median/p95 chat delays. The offline replay command measures pipeline delivery. [Measurement definitions and results](Improvement-metrics.md)
- Computer-audio Start has an intermittent Windows access violation. Capture a native trace if it recurs and check repeated Start and Stop with real audio.

See the [improvement plan](plan-to-improve.md) for engineering priorities and the [metrics sheet](Improvement-metrics.md) for measured baselines.

## Stages and remaining work

| Stage | Status | Remaining |
|---|---|---|
| 0 — Foundation | Implemented | Refresh idle baseline for packaging |
| 1 — Microphone | Implemented | 30-minute stability, memory, device-loss test |
| 2 — VAD | Basic milestone complete | Optional 400 vs 700 ms silence tuning |
| 3 — Recognition | Basic milestone complete | Quality/overload tuning on this CPU |
| 4 — Translation | Both directions run | Human quality review: names, numbers, accents, long speech, direction switching; offline test |
| 5 — Computer audio | Browser runs pass. Headphone disconnect ended capture and saved the session as incomplete. Reconnect and restart worked. Intermittent Start crash open. | Capture native failure trace/retest; player/call, output switch, long run, cold-start loss, game CPU/FPS and clean Stop |
| 6 — Controls | Live test verified Pause → Resume with Whisper still working and Pause → Stop with chunks waiting. | Check Resume with chunks still waiting, Close with backlog, Hide progress, and Stop during a game |
| 7 — Chat/overlay | Foundation implemented | Live refresh/settings restoration, DPI/multi-monitor/game/resizing; planned WhatsApp-style redesign |
| 8 — History | Fresh schema v5 verified | Normal-use checks and packaged database startup |
| 9 — Session speakers | Live labels implemented | Ground-truth 2/3/4+ speakers, merges/splits, similar voices, short turns, overlap/mixed chunks |
| 10 — Remembered people | Management implemented; initial reuse observed | Confirm known/unknown voices across sessions; manager actions, quality filtering, false accepts/rejects |
| 11 — Packaging | Not started | Windows package, first-run downloader, hash/file verification, disk/progress UI, clean-PC/offline tests, upgrades/uninstall preserving history |

Finish runtime quality and device tests before the full UI redesign, then check display, stability, and packaging. Include quiet and noisy inputs, music, silence, short and overlapping speech, deliberate overload, queued Stop and Close, crash recovery, database compatibility, deletion, backups, and large history.

## Deferred work

- Local voice separation; per-app capture.
- Caption/speaker/translation corrections; temporary previews; speaker colours; explicit You alignment.
- Export text/Markdown/SRT/VTT, shortcuts, consent-based recording.
- Settings import/export and user-managed history backup/restore.
- Advanced model management/rollback, portable builds, saved performance charts, terminology lists, macOS/Linux.
- Fast/Balanced/Accurate presets; automatic hardware/model choice, RAM-based chunk sizes, multiple Whisper workers/scaling on stronger hardware.
- French ↔ Vietnamese only after FR↔EN is stable: reuse the pipeline and add vi models, language choices, font checks, language-specific tests later.
