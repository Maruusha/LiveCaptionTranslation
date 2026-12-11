# Live Caption Translation — product plan

The first release targets local French ↔ English captions on Windows. The app saves conversations for later reading and lets users delete them. Keep dependencies, caches and models in the project. Use one Whisper worker with four CPU threads. Validate the runtime before the chat redesign and Windows packaging. For requested Git work, use the shell or the current GitHub Desktop installation. [Setup and controls](README.md)

## From sound to a saved message

```text
Microphone (sounddevice) or selected Windows output (SoundCard loopback)
  → downmix to mono (NumPy) → bounded input queue → resample to 16 kHz (soxr)
  → bounded processed queue → Silero VAD → completed speech chunk
      ├─ faster-whisper small, CPU INT8 → save original in SQLite
      │    ├─ show original in chat
      │    └─ French or English → OPUS-MT via CTranslate2 → update translation
      └─ optional TitaNet embedding → match speaker → update same message
```

- **Capture.** One endpoint at a time. Loopback captures everything playing through that output. Each audio queue holds up to five seconds. Dropped audio creates a gap on the timeline. Pause and Stop drain accepted frames, including a frame arriving as a waiting worker shuts down.
- **Speech boundaries.** Maximum chunk length is 5–60 seconds, default 30. Silero defaults to 0.5 sensitivity threshold, 400 ms of end silence and 100 ms of padding. Isolated speech under 200 ms is filtered. The short tail of a longer utterance stays attached to its speech timeline when a chunk reaches the cap.
- **Language.** Manual French or English supplies the language to Whisper. Automatic locks after five consecutive strong French or English detections at 90% confidence or higher. It rechecks every fifth locked chunk, unlocks on a confident switch or three weak chunks, and retries the third weak chunk unless it was a detection check. Deferred older chunks use independent language detection. Only French and English route to translation.
- **Backlog.** Recognition, speaker matching and translation each allow eight waiting jobs. With four live Whisper chunks waiting, new speaker checks are skipped and eligible translations can be saved for later. Accepted speaker jobs can still update their own bubbles. At 60 seconds of waiting, Whisper takes the newest available chunk next. It backfills older audio when the live queue clears, within limits of 32 chunks, 120 seconds and 8 MiB. Speech beyond those limits is marked skipped.
- **Controls.** Pause finishes the current speech span and leaves model queues running. Resume keeps the session and speaker labels. Stop drains work in the background. **Hide progress** hides the estimate, **Translate later** defers eligible translations, and **Skip remaining** cancels queued inference. Stop keeps the app open.
- **Lifecycle.** Runtime states are idle, starting, live, pausing, paused, resuming, stopping and error. Saved sessions are live, paused, completed or incomplete. Critical capture, VAD or worker failure stops intake. After a process interruption, the next opener recovers unfinished sessions under a per-history-file lock.

## Chat and speakers

- The sidebar lists conversations and searches titles, originals and translations. In-chat search jumps to a matching message. Refresh preserves the selection and scroll position. New captions follow the bottom when the reader is already there.
- Bubbles use local speech-start time in **HH:MM:SS**. Older captions completed later go back into speech order. Translations and late speaker matches update the existing message.
- Optional speaker detection starts off by default. Each chunk gets at most one label. Session labels run from Person A through Z, AA and onward. Speech under 0.8 seconds yields Unknown when checked. Voice match settings 1–9 cover similarity thresholds 0.49–0.81, with 0.65 as the default. Each session speaker can keep up to five signatures.
- **Remember or rename speaker…** approves cross-session recognition. The people manager supports renaming, disabling recognition, merging, forgetting and deletion. Changes to people preserve conversation text. Offline diarization can estimate speaker turns and overlap. Reliable live separation of simultaneous voices remains open.
- PySide6 restores the selected source, devices, language, display mode, processing controls, sidebar and overlay settings. The movable overlay supports font, colour, opacity, click-through and position reset. Capture starts on user request.

## Storage and diagnostics

| Store | Contents and behavior |
| --- | --- |
| `data/history.sqlite3` | Schema v5, foreign keys, WAL and FTS5. Stores conversations, originals, translations, people, signatures, pauses, resumes and gaps. Capture timestamps and model completion times are separate. |
| History recovery | A failed live save stops intake. Up to 64 writes stay in memory for **Retry saving history** after Stop. Close offers **Retry**, **Keep open** or **Discard**. Backups and restored copies validate required schema objects and data integrity before publication. Compatible v5 histories may lack the two later completion-time and performance tables. |
| Settings | Qt application settings by default. `LIVE_CAPTION_SETTINGS_PATH` overrides settings and `LIVE_CAPTION_HISTORY_PATH` overrides history. Use separate paths for manual tests. |
| Performance | The current or latest run has up to 15 minutes of chart data. Each completed recording can retain a summary. Simple stats use core-equivalent CPU, detailed graphs use a share of total CPU capacity. |
| `logs/application.log` | Current log plus three rotated backups, each about 2 MiB, about 8 MiB total. Includes timing, job IDs, device changes and native crash traces. Raw audio, transcript text and voice embeddings stay out of diagnostic entries. |

## Stages

| Stage | Current state | Remaining check or deliverable |
| --- | --- | --- |
| 0 · Foundation | Local environment and Windows CI | Clean-install and idle baseline before packaging |
| 1 · Microphone | Live capture and shared processing pipeline | 30-minute stability, device loss and memory |
| 2 · Speech detection | Silence boundaries, chunk cap and tail preservation | Compare 400/700 ms end silence on labelled clips |
| 3 · Recognition | Originals, automatic/manual language, bounded catch-up | French/English accuracy and sustained overload |
| 4 · Translation | Both directions and saved-caption retry run locally | Bilingual review of names, numbers, accents and long speech |
| 5 · Computer audio | Browser audio, disconnect, reconnect and restart exercised | Intermittent native Start crash, output switching, calls, players and game frame time |
| 6 · Controls | Live Pause/Resume and Pause/Stop exercised, shutdown races covered by automated tests | Resume with waiting chunks, Close under backlog and Stop during gaming |
| 7 · Chat and overlay | Search, paging, refresh, saved preferences and overlay | Mixed DPI, multiple monitors, keyboard navigation and game focus before redesign |
| 8 · History | Schema v5, backup, validated restore and interrupted-write recovery | Large histories, low disk space and packaged startup |
| 9 · Session speakers | Optional per-chunk labels and late updates | Labelled 2-, 3- and 4+ speaker clips, similar voices, short turns and overlap |
| 10 · Remembered people | Opt-in reuse and profile management | Cross-session false matches, missed matches and signature quality |
| 11 · Packaging | Development folder build and diagnostic scripts available | Rebuild and test the merged app on a clean Windows PC. First-run model installation, signing, installer, upgrades and uninstall remain open. |

The Windows folder build keeps model files beside the executable and stores history, logs and caches under `%LOCALAPPDATA%\LiveCaptionTranslation` by default. Use `--models` and `--data-dir` to select other folders. [Windows packaging guide](packaging/README.md)

## Deferred product work

Per-app capture, voice separation, interim previews, editable captions and speaker corrections, explicit **You** alignment, text/subtitle export, shortcuts, consent-based recording, settings import/export, saved chart series and terminology lists. Hardware-based model choice, RAM-based chunk sizes and multiple Whisper workers need stronger-PC benchmarks. French ↔ Vietnamese follows a stable French ↔ English release. Portable builds and other desktop platforms are later options.

The [engineering backlog](plan-to-improve.md) preserves design alternatives and item IDs. The [metrics guide](Improvement-metrics.md) records measured results and remaining comparisons.
