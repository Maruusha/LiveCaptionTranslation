# Project improvement plan

Initial review **25 November 2026**. Progress updated **1 December 2026**.

**Implemented:** R1–R4, R5 B, R6 A, R7, R8 A+B, Q1 A+C, Q6 A+B+C, M3 and D3. The session service coordinates both recorders through a shared caption pipeline. The active database starts fresh on schema v5, which saves capture times and audio gaps. R6 C stays on the future-work list.

**Partly implemented:** Q3 and D2 link late results to saved captions. Q5 and T1 support deferring and finishing saved translations. D7 uses capture time to order new history entries. A1 and A2 have device-selection and refresh safeguards. Stable microphone identity and a safer refresh still need work.

The latest automated run passed **174 tests**. Windows device open and release passed with audio intake disabled. Full live-caption, timeline-gap and game-performance checks remain open. See the [suggested next change](#22-suggested-next-change).

Reading guide: start with the [recommendation](#1-main-recommendation) and [first priorities](#3-current-design-what-to-retain-and-where-it-strains). Sections 4–16 contain **90 improvement items**, each with alternative approaches. Then see the [8 architecture options](#17-larger-architecture-alternatives), [implementation order](#19-step-by-step-implementation-order), [test checklist](#20-measurement-and-acceptance-checklist) and [file map](#21-file-to-work-map). Technical terms are explained in the [glossary](#23-short-glossary).

## 1. Main recommendation

Keep Python, PySide6, SQLite and the existing models as the starting point. The biggest opportunities are in how work is coordinated, bounded, saved and displayed—not simply replacing libraries.

Recommended order:

1. Make failures safe: worker ownership, result delivery, database errors and shutdown.
2. Measure real delay and resource use across the complete pipeline.
3. Reduce CPU competition and improve chunking on this PC, keeping one Whisper worker.
4. Make speaker matching more cautious and test it against known speakers.
5. Separate application logic from the UI; page and virtualize large conversations.
6. Compare larger architecture changes using small experiments before committing to a rewrite.

The detailed alternatives below include changes to the architecture, UI framework, audio backend, speech engine and storage design. They are options, not approved replacements.

## 2. Review coverage and evidence

### What was reviewed

The file counts below describe the initial audit on 25 November.

- All **33 Python files under `app/`**, including package initializers.
- All **22 Python files under `tests/`**, including fixtures.
- `README.md`, `PLAN.md`, `app/speakers/MODELS.md`, both requirements files, `pytest.ini`, `.gitignore`, `.gitattributes`, and `.github/workflows/tests.yml`.
- The diagram's README and complete builder, its asset/source inventory, and the text of `docs/project-design-explanation.docx`.
- The three local document-generation/QA helper scripts in `.cache/doc-qa/`.
- Model/artifact inventories, speaker-model documentation and bundled segmentation licence; existing application logs were searched for errors and performance summaries.
- `.git/HEAD` was read to check the branch. No Git mutation was performed.

“Every file” needs a practical distinction: `.venv`, downloaded packages, Git internals, model weights, tokenizer assets, media, databases, generated images/PDFs and caches are not application source. They were inventoried or inspected where relevant, **not audited byte-by-byte**. Third-party model example programs were not treated as maintained application code. Private saved conversation contents were not needed for this review. This is not a dependency security audit or a fresh visual inspection of every generated document page.

Priority runs from P0 (correctness and data safety) through P1 (next improvements) and P2 (polish or measured optimization). Future items are deferred. S, M and L indicate relative effort.

### Decisions to preserve

- Local Windows processing, offline after installation; no cloud speech or translation service.
- One selected input source at a time. No raw audio saved by default.
- Save final captions and visible skips/errors; let the user delete history afterward.
- Pause stops capture, while queued work continues. Resume must not wait for the caption queue to empty. Stop keeps the app open.
- One Whisper worker on the current PC. Multiple workers, automatic hardware/model selection and RAM-adaptive chunks remain distant-future work.
- Remembering a permanent person is explicit opt-in. Voice similarity is not proof of identity. Person labels can continue beyond Z.
- Preserve device selection and conversation reading position on refresh where possible. Keep all speakers left-aligned unless the user explicitly chooses otherwise later.
- Keep dependencies, models, caches and development tools project-local. Settings currently default to Qt's app-config folder; document this exception clearly.
- Logs currently mean **4 files total × 2 MiB each = about 8 MiB total**, not four 8 MiB files.
- French ↔ Vietnamese, a full chat-style visual redesign and packaging remain separate later decisions. Packaging was reverted previously; this plan does not restart it.

## 3. Current design: what to retain and where it strains

The session service starts the selected recorder. Both sources feed the same pipeline from bounded audio queues to mono 16 kHz, Silero speech chunks and Whisper. Queue drops preserve a gap on the timeline. Originals are saved and shown in audio order. Translation and speaker matching update the same saved message and bubble when ready. The overlay applies updates for the caption it is currently showing.

Useful foundations include a state machine, immutable audio copies, bounded work queues, separate speech and translation engines, language gating, explicit speaker approval, SQL parameters, foreign keys, WAL, FTS5, a database backup API, log rotation, injectable test doubles and shutdown-drain tests.

| First priorities | Why | Detailed items |
| --- | --- | --- |
| Verify the lifecycle on real devices | Automated checks cover callback failures and blocked cleanup. Device open and release passed with audio intake disabled. Full live lifecycle checks remain. | R4, R8 and section 20 |
| Bound the entire pipeline | Bounded input queues do not bound result dictionaries or UI handoffs | Q1–Q4 |
| Make mandatory history genuinely reliable | A failed save currently leaves a visible caption without a durable copy | D1–D3 |
| Protect late updates | Original delivery is independent. A failed save or a stale result can still leave a caption without its later updates. | Q3, D1, D2 |
| CPU and latency measurements | More threads and longer chunks can make some metrics worse | M1, O1–O3 |
| Trustworthy speaker data | Mixed chunks, weak samples and model changes can produce wrong names | S1–S7 |
| Efficient history rendering | Every message becomes widgets; searches/reloads run on the GUI thread | D5, U1–U3 |
| Reproducible setup and truthful docs | Models are manually installed and PLAN contains stale branch information | C1–C3, H1–H3 |

## 4. Runtime, ownership and architecture boundaries

Sources: [main window](app/ui/main_window.py), [entry point](app/main.py), [state machine](app/core/state.py), [microphone](app/audio/microphone.py), [loopback](app/audio/loopback.py), and the worker modules.

### R1. Keep ownership of capture threads until they really stop — P0 / M

- **Implemented A+B.** The app keeps track of the computer-audio recorder until its thread exits. Each Start or Resume gets a fresh stop signal. The app blocks another Start while the old recorder is being released.
- **Verified.** Automated tests cover a blocked recorder at startup, a blocked read, repeated Stop, and a retry after release.
- **Still open.** Check real Windows devices and investigate the historical access violation. If a Windows device call stays blocked, Start and normal exit wait for that call. A supervised capture process is the larger alternative.

### R2. Report fatal worker failures as state changes — P0 / M

- **Implemented failure events and basic health checks.** A critical failure in capture, audio preparation, speech detection or the Whisper worker stops new audio. The app finishes what it can, shows the failed stage, and saves an active conversation as **Incomplete**.
- **Caption fallbacks.** Translation failures keep the original text. Speaker failures use **Unknown**. A failed individual Whisper caption lets later chunks process.
- **Verified.** Automated tests cover all six stages, inactive devices, required workers that exit silently, and a failure arriving during Stop.
- **Still open.** Detecting a worker that stays alive but hangs and monitoring the exits of separate worker processes.

### R3. Make startup transactional and asynchronous — P0 / M

- **Implemented A+B.** Start and Resume show **Preparing captions…** while Whisper, speech detection, and the selected audio device get ready in the background. Audio intake begins once the conversation is ready. Resume keeps the same conversation.
- **Cancel and rollback.** A cancelled or failed Start releases prepared resources and leaves no empty conversation. If a device or model call is still running, the window stays responsive while cleanup waits.
- **Verified.** Automated tests cover readiness, missing models, permission denial, failed worker startup, failed history writes, Cancel, Close during device startup, and Resume.
- **Still open.** Verify cold Start and Resume on real devices. Model reuse across new conversations remains an option under M6.

### R4. Contain callback exceptions and model-load races — P0 / M

- **Implemented A.** A regression test verifies that speaker admission and load failure share the same lock. Queued and later submissions receive one Unknown result if the model fails to load. Recognition, translation and speaker workers report callback errors and continue processing later results. The service keeps accepted queued captions and guards display updates after saving.
- **Verified.** Tests cover a receiver raising after accepting a result, both translation delivery paths, a failed display update and a failed queue notification.
- **Further options.** A single mailbox or a supervisor could reconcile unfinished work. Q1 and Q4 cover result bounds and callback lock boundaries. Q3 covers missing speaker results and stale delivery.

### R5. Move session coordination out of MainWindow — P1 / L

- **Implemented B.** The plain Python [session service](app/core/session.py) owns Start, Pause, Resume, Stop, worker failures, live caption writes, and saved-translation runs. The main window passes the selected source and settings to the service, displays its events, and uses Qt to deliver worker notifications on the GUI thread.
- **Ways:** A) extract a Qt-aware SessionController; B) a Qt-independent application service with UI adapters; C) separate headless engine process plus a presentation client.
- **Verified.** A test runs Start, Pause, Resume, Stop and an update to a saved caption without a Qt window. Existing window tests cover simulated native workers, shutdown, history and deferred translation.
- **Remaining.** History browsing and settings stay in the window. D5 covers moving slow database operations off the GUI thread. Option C remains available for crash isolation.

### R6. Prefer composition for audio sources — P1 / M

- **Implemented A.** The microphone and Windows loopback each own their device and use the same `CaptionPipeline` for processing, voice activity detection, recognition, translation and optional speakers. The session service starts and stops either source through the same interface.
- **Verified.** Both sources pass the same Start, Pause, Resume, Stop and caption-saving test with simulated devices.
- **Future C.** Evaluate a native capture adapter behind the same interface if the app needs better access to Windows audio formats, device failures or timestamps. [Shared pipeline](app/audio/pipeline.py)

### R7. Reduce duplicated runtime flags — P1 / M

- **Implemented A+B.** One set of rules controls which capture buttons are enabled and whether their actions can run. The app tracks the active device and its pending shutdown request together until cleanup finishes.
- **Resume and Close.** Resume stays available while queued captions finish. Repeated Close requests during Pause trigger one final cleanup. Late speech events leave the **Paused** status intact.
- **Verified.** Tests cover button availability in every runtime state, queued work during Pause, repeated commands, Close during Pause, and a failure from a previous recorder arriving during a new conversation.
- **Further option.** Separate capture and caption processing into their own state machines if future workflows need it.

### R8. Make ownership and application shutdown explicit — P1 / M

- **Implemented A+B.** Cleanup attempts each worker in pipeline order and reports unexpected errors. A blocked native release keeps capture owned and shows a wait message. A failed cleanup that leaves resources in use offers **Retry Stop**. The window closes the database it owns after the last run finishes.
- **Verified.** Tests cover blocked release, retry, incomplete history on cleanup errors, and owned versus borrowed databases. Real Windows open and release checks exposed a COM setup error when switching to computer audio. The loopback thread now initializes and releases its own COM apartment. Four runs of each source passed with audio intake disabled after the fix. [COM thread lifetime](https://learn.microsoft.com/en-us/windows/win32/api/combaseapi/nf-combaseapi-coinitializeex)
- **Remaining.** Run Stop and Close with real captions queued. Consider process isolation if a native call can still hang permanently or crash the app.

## 5. Queues, job identity and data flow

Sources: [audio queue](app/core/queues.py), [recognition](app/speech/recognition.py), [translation](app/translation/translator.py), [speaker join](app/audio/pipeline.py), [session handoff](app/core/session.py).

### Q1. Bound all result buffers, not just work queues — P0 / M

- **Implemented A+C.** Recognition groups consecutive rejected chunks into one timed notice. Speaker matching and ordered translation results have fixed limits. If the combined-caption translation path fills its ordered slots, it delivers later originals as soon as possible. Live keyed updates already deliver independently.
- **SQLite and display.** Worker callbacks commit live results before sending a display update. The UI holds up to 64 updates and displays batches of 32. If updates fill the buffer, the UI reloads the affected committed rows in pages of 32. A database write failure stops new audio and reports the error.
- **Verified.** With Whisper stalled and 100 submissions, eight chunks waited and one result described the 91 rejected chunks. A blocked UI recovered all its committed captions in order. The 60-second catch-up and deferred audio belong to Q2. A job ledger (B) remains an option for more detailed recovery.

### Q2. Budget by audio time, bytes and age — P1 / M

- **Observed:** eight waiting ASR jobs could represent eight short utterances or up to eight 60-second chunks. A job-count cap does not describe the user's waiting time.
- **Ways:** A) fixed count plus audio-seconds cap; B) cap estimated processing backlog; C) selectable freshness-versus-completeness policies.
- **Planned live catch-up.** When the oldest chunk waiting for Whisper reaches 60 seconds since the end of its audio, take the newest available chunk next and move older waiting chunks into a bounded deferred-audio buffer. While an active job finishes, update the next slot as newer audio arrives and defer the previous candidate. Give live chunks priority after the jump.
- **Finish deferred chunks.** When the live queue is empty, transcribe deferred chunks oldest first. Check for fresh work again after each chunk. Save results in the same conversation at their original timestamps. Mark deferred ranges as pending and reserve skipped markers for audio the app could not retain.
- **Audio retention.** Keep deferred audio in memory by default and cap the buffer by duration and bytes. Finishing deferred audio after restarting the app requires separately enabling temporary local audio storage.
- **Test:** stall Whisper and verify that it takes the newest chunk first, then returns to older deferred chunks. Check that deferred captions appear in the right place in history, newly arrived speech gets priority, and both buffers stay within their limits.

### Q3. Use stable job IDs and avoid blocking on optional speaker work — P0–P1 / M

- **Implemented.** The live path matches a chunk by its start and end sample within a session. SQLite assigns the original a message ID. Translation and speaker updates use that ID, so a slow speaker cannot delay the original or its translation.
- **Ways:** A) `(session_id, generation, job_id)` with bounded join deadlines; B) original caption first, then speaker/translation updates; C) a job table with independently completed stage fields.
- **Remaining.** Carry the originating session or capture generation on worker events. Live callbacks currently look up the active session at delivery time. Test stale callbacks after restart, duplicate originals and speaker results that never arrive.

### Q4. Do not call external code while holding ordering locks — P0 / M

- **Observed.** Recognition calls downstream code under its ordering lock. Live capture persists the original under the speaker lock, then releases it before submitting translation. The combined-caption path can still submit translation under the speaker lock and deliver results under the translation ordering lock.
- **Ways:** A) collect ready results under the lock, dispatch afterward; B) a single serialized result-dispatch worker; C) immutable events handled by the application controller.
- **Recommend:** A with one ordered dispatcher where necessary. Simply releasing the lock is insufficient if competing callers can then reorder emissions. Test re-entrant callbacks, cancellation racing completion and intentionally slow consumers.

### Q5. Treat cancellation as a session policy — P1 / M

- **Implemented for translation.** Stop normally finishes accepted work. **Translate later** finishes accepted speech, lets the active translation finish, and leaves other eligible captions pending. A full live translation queue also leaves the original pending for later. **Skip remaining** cancels queued work and skips translation for captions recognized after the click.
- **Ways:** A) shared cancellation token for the pipeline; B) generation-based rejection at every stage; C) a central ledger that marks pending stages cancelled and handles active completion.
- **Remaining:** verify repeated Skip and speaker queue behavior. Continue testing late worker results, warnings, and counters across stages.

### Q6. Preserve timeline gaps when audio is dropped — P1 / M

- **Implemented A+B+C.** Both audio queues number submissions and track their positions on the session timeline, including dropped frames. The resampler and speech detector start fresh at applicable discontinuities. The capture clock uses monotonic elapsed time and sample counts, with a fixed UTC anchor for the conversation. History saves caption and gap ranges, and shows dropped audio separately from Pause and Resume.
- **Verified.** Tests cover a drop before resampling, a drop between speech blocks, a dropped tail after Resume and saved timing. Run the same checks with real Windows audio. Loopback block times are estimated at read completion because the current adapter supplies audio blocks without device timestamps.

### Q7. Give queues explicit lifecycle and admission validation — P2 / S–M

- **Observed:** the audio queue has clear/get operations but no closed/end-of-stream state; consumers mostly poll. Samples are copied before oversized input is rejected by capacity handling.
- **Ways:** A) add close/drain semantics and validate before allocation; B) typed sentinels; C) a bounded ring buffer with explicit producer/consumer ownership.
- **Recommend:** A first. Validate finite positive limits/rates and mono shape, retain safe ownership of callback buffers, and make closure wake waiting consumers. Benchmark before replacing the queue with a more complex ring buffer.

## 6. Audio capture and preparation

Sources: [devices](app/audio/devices.py), [loopback](app/audio/loopback.py), [microphone](app/audio/microphone.py), [resampling](app/audio/processing.py).

### A1. Make device identity reliable — P1 / M

- **In place.** Refresh keeps a playback device by its endpoint ID. Microphone selection and settings use the normalized device name and host API, so they can survive a PortAudio index change. Microphone disconnect checks use device descriptions from Qt.
- **Remaining.** PortAudio groups microphone aliases with ASCII-only name matching. Identical names and different descriptions across Qt and PortAudio can give an ambiguous or wrong match. Playback restore can also use a saved name when the endpoint ID is unavailable.
- **Ways:** A) Unicode-safe matching with ambiguous-match rejection; B) Windows endpoint IDs as the primary identity; C) one backend for discovery and capture.
- **Recommend:** A now, evaluate B. Keep the current selection when still connected; clearly announce a fallback. Test identical names, renamed devices, accented/non-Latin names, changed indices and no default endpoint.

### A2. Refresh devices without global backend disruption — P1 / M

- **In place.** Microphone refresh wraps the private PortAudio terminate and initialize calls in one helper. The capture controls allow a refresh when idle or after an error once capture has been released. Device changes can defer refresh until Stop. Computer-audio refresh re-queries the playback endpoints through SoundCard.
- **Remaining.** The PortAudio reset affects the entire app process. The helper checks whether the private functions are callable. Device discovery still runs on the GUI thread, and bursts of device-change notifications can trigger repeated queries.
- **Ways:** A) encapsulate/version-check the reset and require no live streams; B) discover via stable Windows endpoint APIs; C) isolate discovery/capture in a helper process.
- **Recommend:** A with lifecycle tests, then B if needed. Debounce device-change bursts and keep discovery off the GUI thread. Test connect/disconnect while starting, pausing and stopping—not only while idle.

### A3. Negotiate capture formats — P1 / M

- **Observed:** loopback assumes 48 kHz stereo. Microphone fallback changes backend indices but does not provide one documented format-selection policy.
- **Ways:** A) query preferred rates/channels and try a short ordered fallback list; B) let a native shared-mode adapter expose the mix format; C) user-selected advanced format override.
- **Recommend:** A. Test 44.1/48 kHz, mono/stereo/multichannel, USB, HDMI and Bluetooth profile changes. Retain the actual negotiated format with diagnostics; avoid silently opening a different microphone.

### A4. Keep callback work small and predictable — P2 / M

- **Observed:** callbacks downmix, copy, calculate level and call notification paths. The level is already throttled to 20 Hz, which should be preserved.
- **Ways:** A) move remaining nonessential work to a processing worker; B) preallocated audio blocks; C) a native ring-buffer capture helper.
- **Recommend:** measure callback duration/allocation first, then A. Do not remove necessary copies of driver-owned memory. Rate-limit warnings outside the callback. Test CPU load, overflow and buffer reuse to catch corruption as well as speed regressions.

### A5. Validate samples and choose a downmix policy — P1–P2 / S–M

- **Observed/risk:** inputs are averaged across channels; NaN/Inf and unusual shapes are not consistently rejected at the boundary. Opposite-phase stereo can cancel speech.
- **Ways:** A) strict validation plus the current average; B) selectable channel/mono strategy; C) channel-aware capture with independent tracks later.
- **Recommend:** A, then test B on real media. Clip or reject malformed blocks with a counted warning; never let invalid samples break the meter or reach models. Use anti-phase, empty, clipped and multichannel fixtures.

### A6. Add minimum input level only as an optional gate — P2 / M

- **Observed:** speech sensitivity exists; the separately discussed minimum-volume slider is not implemented. These are different controls.
- **Ways:** A) disabled-by-default dBFS gate with current level and hysteresis; B) warning/preview-only threshold before applying it; C) adaptive noise-floor gate later.
- **Recommend:** B then A if it reduces false jobs. Keep pre-roll and a release delay to avoid cutting word beginnings/endings. Compare quiet speakers, quiet videos and game noise. It will not solve a backlog of genuine speech.

### A7. Per-application sound capture — Future / L

- **Current:** loopback captures the selected output endpoint, not just YouTube or one game.
- **Ways:** A) retain endpoint capture with clear wording; B) Windows process-loopback adapter; C) optional virtual-device routing with user setup.
- **Recommend:** A now; prototype B later behind a capability check. Microsoft's sample requires Windows build 20348 or later and supports including/excluding a process tree. Test browser child processes and app restarts; do not assume every Windows 10 installation supports it. [Microsoft sample](https://learn.microsoft.com/en-us/samples/microsoft/windows-classic-samples/applicationloopbackaudio-sample/)

### A8. Compare optional noise reduction without changing the baseline — P2–Future / M

- **Ways:** A) retain unmodified audio and tune VAD; B) lightweight filtering/level normalization for a specific diagnosed problem; C) optional RNNoise-style speech noise reduction before recognition.
- **Trade-offs:** preprocessing can suppress useful speech or change speaker signatures; another model adds latency and packaging work. Computer media may already be processed.
- **Recommend:** A as default. Compare raw/processed versions of the same approved noisy clips, and evaluate VAD, ASR and identity errors together. If separate ASR/speaker preprocessing is used, version both and retain identical timeline mapping. [RNNoise project](https://github.com/xiph/rnnoise)

## 7. Voice activity detection and chunking

Sources: [VAD](app/speech/vad.py), [VAD diagnostic](app/diagnostics/vad_evaluation.py).

### V1. Separate utterance boundaries from maximum length — P1 / M

- **Observed:** the slider is a maximum, not a guaranteed chunk length. Silence currently ends chunks after about 400 ms; long uninterrupted speech is split at the configured cap.
- **Ways:** A) compare 400/700 ms end silence and minimum chunk duration; B) merge adjacent short chunks within a fixed latency budget; C) sentence-aware finalization using recognition feedback.
- **Recommend:** A+B experiments first. Measure jobs/minute, word error, caption delay and queue age together. Larger chunks may reduce per-job overhead but delay first text and increase mixed-speaker chunks.

### V2. Protect words at forced split boundaries — P1 / M

- **Observed:** hard-length splitting has no recognition overlap/context reconciliation.
- **Ways:** A) split at a recent low-energy/silence point; B) small audio overlap with timestamp-based text deduplication; C) true streaming recognition.
- **Recommend:** A first; B only with duplication tests. Test a word crossing the limit, repeated phrases, punctuation and a 60-second uninterrupted speaker. Never concatenate overlapping transcription blindly or lose the original sample positions.

### V3. Warm VAD without carrying speech state across pauses — P1 / M

- **Current.** R3 implements option B. Resume prepares a fresh speech detector before opening the device. Whisper stays loaded across Pause.
- **Alternatives.** A) Keep the loaded detector and reset its speech state. C) Keep the VAD worker running and give it explicit pause and reset commands.
- **Recommend.** Measure the current Resume delay before comparing A and C. Check that the app finishes the last utterance once and resets speech state on Resume.

### V4. Reduce repeated array assembly only after profiling — P2 / M

- **Observed:** VAD concatenates pending samples repeatedly and assembles segment-part lists. Slices can retain larger backing arrays.
- **Ways:** A) consume chunks with a small leftover buffer; B) preallocated bounded rolling storage; C) reusable owned segment blocks.
- **Recommend:** A first if allocations are significant. Verify exact speech samples, min/max lengths, partial final windows and read-only output ownership. A clever buffer that alters audio boundaries is worse than a few extra copies.

### V5. Compare VAD engines and dependency cost — P2 / M

- **Current:** Silero ONNX runs through a wrapper that also uses PyTorch and globally sets its thread count.
- **Ways:** A) keep Silero and tune it; B) a direct ONNX Runtime adapter with equivalent streaming state; C) another small VAD backend, such as sherpa-onnx's supported VAD path, behind the same interface.
- **Recommend:** A as baseline; B/C only if startup, installation size or CPU improves without more missed speech. Removing `torch` from requirements alone will not work. Silero documents ONNX-only usage, but wrapper/model-state behavior must be preserved. [Silero](https://github.com/snakers4/silero-vad)

Another comparison candidate is WebRTC VAD: its binary speech decisions and frame/sample format requirements differ from Silero's confidence-based interface, so its controls cannot be substituted blindly. Verify a maintained Windows/Python distribution and benchmark noise/quiet-speech behavior before choosing it. [Python WebRTC VAD interface](https://github.com/wiseman/py-webrtcvad)

### V6. Make the VAD diagnostic measure quality — P1 / M

- **Observed:** current synthetic noise/tones and injected detectors test mechanics; a run without warnings is not proof of correct speech boundaries.
- **Ways:** A) labelled French/English fixtures with expected intervals; B) recorded, consented examples from the actual devices; C) a broader public licensed test corpus.
- **Recommend:** A+B. Measure missed speech, false speech, onset/end error and unnecessary ASR jobs. Include breaths, laughs, whispering, music with vocals, game dialogue, noise bursts and speech shorter than the current 200 ms minimum.

## 8. Speech recognition

Source: [recognition worker](app/speech/recognition.py).

### M1. Tune one Whisper worker for the current PC — P1 / M

- **Current/historical:** Whisper small uses CPU INT8 and four threads. Other engines run concurrently; past game tests suffered large FPS drops.
- **Ways:** A) compare 1/2/4 ASR threads while limiting other engines; B) manual Low CPU/Balanced presets; C) serialize expensive model calls when a gaming preset is active.
- **Recommend:** A, then B. Judge captions/minute, p95 delay, game frame-time and memory—not CPU percentage alone. One worker can use several CPU threads. CTranslate2 warns against oversubscribing physical cores; benchmark the whole application. [Performance guidance](https://opennmt.net/CTranslate2/performance.html)

### M2. Compare speech models without changing the app — P2 / M

- **Benchmark on this PC.** Compare the current multilingual Whisper `small` with multilingual `base` on the same French and English clips. Use the same chunk limit and language settings for each comparison. Measure time to the original caption, queue buildup, and errors in names, numbers and accented speech. Try multilingual `tiny` if `base` still takes too long. Use the results to decide whether to offer a lower-CPU model option.
- **Ways:** A) current multilingual small; B) multilingual base/tiny for a lower-cost mode; C) a different engine such as quantized whisper.cpp or a suitable streaming sherpa-onnx model.
- **Trade-offs:** smaller models may lose names/accents; a different runtime changes deployment and may not be faster here; language-specific streaming models change automatic-language behavior.
- **Recommend:** a common recognizer interface and a fixed French/English benchmark before selecting anything. Do not pick an English-only model for the bilingual default. Upstream benchmark numbers are not this PC's results. [faster-whisper](https://github.com/SYSTRAN/faster-whisper), [whisper.cpp](https://github.com/ggml-org/whisper.cpp)

### M3. Show ready original text sooner — P1 / L

- **Implemented:** save and show each original when Whisper finishes. The translation and speaker label update the same saved message and bubble as they arrive. Pending translations have their own status.
- **Future option:** add a streaming preview before the final original. Save and translate the final original once.

### M4. Retain useful recognition metadata — P1 / M

- **Observed:** native segments are flattened into one text string; word timing and recognition confidence are not retained in the live message model.
- **Ways:** A) retain segment timestamps and available confidence/no-speech indicators; B) optional word timestamps when speaker alignment/export needs them; C) keep minimal live output and run a separate later refinement.
- **Recommend:** A, benchmark B. Test timestamp consistency and empty/hallucinated output on silence/music. Do not present a model score as a calibrated probability of correctness, or silently drop uncertain real speech.

### M5. Improve language detection and context carefully — P1–P2 / M

- **Current:** automatic language is detected per chunk; manual French/English is already supported. Previous-text conditioning is disabled.
- **Ways:** A) a confidence-aware language indicator and explicit override; B) bounded session language evidence with easy switching; C) bounded vocabulary/context prompts for names and terms.
- **Recommend:** A first. Evaluate code-switching, very short utterances and unsupported languages; avoid forcing ambiguous audio to French/English. Context may improve terminology but can also repeat or invent text. Keep source language separate from requested translation direction.

### M6. Reuse models across sessions under a memory policy — P2 / M

- **Observed:** pause keeps ASR alive, but a new monitor/session creates new model workers.
- **Ways:** A) lazy warm model reuse; B) explicit unload after idle time; C) isolated long-lived inference process with a memory budget.
- **Recommend:** compare A+B with the current cold-start path. Ensure no prompts, speaker state or pending jobs leak into the next session. Record cold/warm load time, resident memory and repeated-start stability before making reuse the default.

## 9. Translation

Source: [translator](app/translation/translator.py).

### T1. Separate display choice from processing choice — P2 / M

- **Implemented.** The **Original only** display mode still runs live translation. After capture stops, open a saved conversation and choose **Finish pending translate captions** to translate pending or failed French or English captions locally. This works after an app restart. Completed and explicitly skipped translations stay out of the retry queue.
- **Remaining:** a separate Translate on/off setting and translation model provenance.

### T2. Handle long text and translation failures deliberately — P1 / M

- **Observed/risk:** generation has a 256-token cap; long chunks can produce incomplete translation. A missing/broken direction can be loaded repeatedly for subsequent jobs.
- **Ways:** A) sentence/token-aware splitting with ordered reassembly; B) a tested dynamic output limit; C) bounded micro-batches plus per-direction load-failure backoff.
- **Recommend:** A plus failure caching with explicit Retry. Keep original text on every error. Test long French/English paragraphs, unpunctuated text, token-limit detection, missing tokenizer files and alternating directions.

### T3. Strengthen language routing without duplicating existing work — P1 / S–M

- **Already implemented.** Live translation uses a shared language helper to normalize case and hyphenated regional codes. French and English route to the opposite language. Other detected languages keep their original captions.
- **Ways:** A) central normalized language-code parser, including regional forms; B) explicit supported-pair registry; C) confidence-aware routing with user confirmation when ambiguous.
- **Recommend:** A+B. The current hyphen split does not cover every possible code form; define supported forms rather than guessing. Test `fr`, `en`, regional codes, unknown/empty values and low confidence. Unsupported is a normal status, not a model failure.

### T4. Evaluate translation quality and terminology — P1–P2 / M

- **Ways:** A) bilingual human review of the current two OPUS-MT models; B) optional terminology rules with careful boundary handling; C) bounded surrounding sentence context or a different translation model.
- **Recommend:** A before B/C. Include names, dates, numbers, negation, informal speech, accents and incomplete sentences; keep ASR errors separate from translation errors. Compare quality, latency and RAM. Both current model cards describe the language directions and list their licences. [EN→FR](https://huggingface.co/Helsinki-NLP/opus-mt-en-fr), [FR→EN](https://huggingface.co/Helsinki-NLP/opus-mt-fr-en)

### T5. Keep future language/model changes modular — Future / L

- **Ways:** A) add another directional model pair behind the current translator interface; B) one multilingual translation model; C) local general-purpose language-model translation.
- **Trade-offs:** A is simpler to test; B shares a language interface but can cost more memory; C adds prompt/output-control and hallucination risks and is not justified for this PC now.
- **Recommend:** A when Vietnamese is actually scheduled. Verify language coverage, conversion support and redistribution terms per model. For example, NLLB-200-distilled-600M lists a non-commercial licence; it is not a drop-in unrestricted product choice. [Model card](https://huggingface.co/facebook/nllb-200-distilled-600M)

## 10. Speaker detection and remembered people

Sources: [live identification](app/speakers/identification.py), [offline diarization](app/speakers/diarization.py), [speaker model notes](app/speakers/MODELS.md), [people manager](app/ui/people_dialog.py).

### S1. Separate mixed-speaker chunks from simultaneous speech — P1 / M

- **Confirmed:** offline `assign_caption_speaker()` flags overlap when two speakers occupy parts of a caption, even if their turns never overlap each other. The current test encodes that behavior. Live matching does not use this helper.
- **Ways:** A) separate `mixed_speakers` and `simultaneous_overlap` fields; B) calculate true interval intersections and union coverage; C) conservative Unknown without claiming simultaneous speech.
- **Recommend:** A+B. Test sequential turns, actual overlap, duplicate turns and no coverage. Fix the test's meaning, not only its expected output.

### S2. Handle speaker changes within a VAD chunk — P1–Future / L

- **Observed:** one embedding represents the entire chunk, which may contain several speakers.
- **Ways:** A) keep one label but identify ambiguous chunks as Unknown/mixed; B) shorter sliding speaker windows and change-point detection; C) integrate diarization turns and align ASR segment/word times.
- **Recommend:** A now; compare B/C in an offline replay harness before live integration. Shorter windows cost more work and may weaken embeddings. Test two, three and four-plus speakers and compare speaker-attributed text, not just number of labels.

### S3. Distinguish diarization from voice separation — Future / L

- **Current limit:** naming who spoke when is not the same as recovering separate voices from one mixed recording.
- **Ways:** A) mark overlapping sections uncertain; B) use separate channels/devices when available; C) source-separation model followed by ASR and speaker matching on separated streams.
- **Recommend:** A. B needs a genuinely separate source; stereo alone does not guarantee one person per channel. C can introduce artifacts and multiple inference streams, so evaluate offline on stronger hardware first. Never promise perfect simultaneous-speaker transcription.

### S4. Be more cautious about known versus new voices — P1 / M

- **Observed:** remembered matching has a margin rule, but session matching is less cautious; an unmatched acceptable-length chunk can create a new speaker immediately. A new cluster receives confidence 1.0, which is not identity certainty.
- **Ways:** A) Unknown/temporary-candidate state until repeated evidence; B) margin and quality rules for both session and remembered matching; C) a calibrated probabilistic classifier.
- **Recommend:** A+B. Test similar voices, one person changing volume/device, short utterances and many new speakers. Report false accepts, false rejects and accidental extra people; avoid showing similarity as a certainty percentage.

### S5. Prevent weak or mixed chunks from changing saved identities — P1 / M

- **Observed:** matched samples update a rolling signature set; approved profiles can collect more signatures. This can reinforce a mistaken match. Stored quality currently reuses match confidence.
- **Ways:** A) freeze approved signatures unless explicitly updated; B) admit only long, clean, unambiguous samples; C) use a separate reviewed enrolment workflow and representative samples.
- **Recommend:** B with a user-selectable freeze option. Define audio quality separately from identity similarity. Test a deliberately wrong/mixed sample and verify it cannot progressively pull another person's profile toward itself.

### S6. Version voice signatures by model identity — P1 / M

- **Observed:** `SPEAKER_MODEL_VERSION` is `sherpa-onnx-1.12.33`, the runtime version, not a model fingerprint. Same-size embeddings from different models need not be comparable.
- **Ways:** A) store model SHA-256 plus preprocessing/embedding schema; B) a versioned model manifest referenced by signature rows; C) explicit profile re-enrolment after incompatible changes.
- **Recommend:** A+B. Keep runtime version separately for diagnostics. Reject incompatible signatures clearly and preserve the user's data. Because raw audio is not retained, incompatible embeddings generally cannot be regenerated automatically.

### S7. Validate each profile independently — P1 / S–M

- **Risk:** malformed embedding bytes can fail conversion; a zero/non-finite profile can fail normalization and prevent the speaker worker from loading otherwise valid profiles.
- **Ways:** A) validate byte length, dtype, dimensions, finite values and norm per signature; B) quarantine invalid rows and report the affected profile; C) a database consistency/repair tool.
- **Recommend:** A+B, never silently delete. Test one corrupt signature among healthy people, wrong dimensions, invalid session labels and obsolete model metadata; other people must continue working.

### S8. Scale matching and make profile updates consistent — P2 / M

- **Observed:** matching scans signatures and sorts remembered matches; the manager refreshes worker profiles, while remembering from a bubble mainly updates storage/display. Larger profile sets need measurement.
- **Ways:** A) versioned profile snapshots and vectorized dot products; B) cached normalized matrices with invalidation; C) approximate vector search only at much larger scale.
- **Recommend:** A+B, not a vector database now. Test remember/rename/merge/forget during supported states and verify storage, running workers and UI agree. Benchmark 10/100/1,000 profiles before adding indexing machinery.

### S9. Clarify identity correction and forgetting — P1–Future / M

- **Observed:** Forget voice removes reusable signatures and unlinks people, but conversation-scoped signatures remain with saved sessions; historical displayed names are restored to Person labels. This needs clear wording.
- **Ways:** A) document separate “stop remembering” and “erase all associated voice data” actions; B) offer a deletion-scope choice; C) later add per-message reassignment and undoable merges/splits.
- **Recommend:** A before B/C. Preserve current conversation text and explicit opt-in. Test linked sessions, backups, disabled profiles and merged people; explain that existing external backups are separate copies, not magically erased.

### S10. Compare speaker embedding models, not only thresholds — P2 / M–L

- **Ways:** A) current TitaNet small with better sample selection; B) another compatible sherpa-onnx embedding model behind the existing adapter; C) a SpeechBrain ECAPA-TDNN adapter as a research comparison.
- **Trade-offs:** larger/different models can add CPU, RAM and dependencies; benchmark results on VoxCeleb do not establish accuracy on French game/video audio. Saved embeddings and thresholds are not interchangeable between models.
- **Recommend:** A first; B/C only on a held-out same/different-speaker set covering both languages and devices. Apply S6's compatibility rules and measure false identity assignments before replacing the default. [SpeechBrain model card](https://huggingface.co/speechbrain/spkrec-ecapa-voxceleb)

## 11. Database, history and privacy

Sources: [database repository](app/history/database.py), [history/display integration](app/ui/main_window.py). SQLite remains a good fit for a local single-user application; a database server is not needed to solve the following issues.

### D1. Make a failed history write impossible to overlook — P0 / M

- **Observed:** `_save_caption_to_history()` catches a write failure, sets a status message and returns; the caption is still displayed. There is no retry record or persistent unsaved indicator. Later status updates can hide the failure.
- **Ways:** A) bounded retry buffer and an unsaved badge; B) durable text-result journal before updating views; C) stop/pause admission when persistence cannot succeed.
- **Recommend:** A+C, evaluating B for crash recovery. Distinguish processed from saved. Never promise recovery after a crash if text exists only in memory. Test disk full, read-only storage, locks and failed final session updates.

### D2. Store one caption atomically and idempotently — P0 / M

- **Partly implemented.** A unique database key prevents two originals from sharing the same session and chunk key. Translation updates apply only to pending or failed rows. A duplicate original still raises an insert error. Speaker identity, signature and message writes use separate transactions, so a failure can save only part of a speaker update.
- **Ways:** A) a repository `save_caption()` transaction; B) unit-of-work around existing repository methods; C) versioned message/upsert commands keyed by session/job ID.
- **Recommend:** A+C. Include provenance and a clear original/translation/speaker status. Test failure between every write and duplicate result replay; either the complete intended change commits or it rolls back safely.

### D3. Create and validate the current database schema — Implemented

- **Current.** The app creates schema v5 in one transaction on a fresh database. It checks an existing file's schema version before running schema or journal setup. Older, newer and unrecognized schemas raise an error.
- **Reset.** The active local history database was reset to an empty schema v5. Fresh database tests cover search, capture timestamps, audio gaps and pending translation. Compatibility tests verify that rejected files retain their original contents.

### D4. Define durability and integrity guarantees — P1 / M

- **Current:** WAL, `synchronous=NORMAL`, foreign keys and `quick_check` are useful foundations. NORMAL trades some power-loss durability for lower sync cost; a quick check is not a complete application-consistency check.
- **Ways:** A) retain NORMAL with documented limitations; B) benchmark FULL for important transcript writes; C) configurable durability with bounded batching.
- **Recommend:** benchmark B and explicitly document the chosen guarantee. Add foreign-key, FTS consistency and domain checks separately. Test abrupt app exit versus OS/power loss as different scenarios. [WAL](https://www.sqlite.org/wal.html), [SQLite pragmas](https://www.sqlite.org/pragma.html)

### D5. Move slow history work off the GUI thread — P1 / M

- **Partly implemented through Q1.** Live caption writes run through worker callbacks. Saved translation reads and writes in a background worker. Both use a shared, locked SQLite connection. Search, full conversation loads, backup and maintenance still run on the GUI thread.
- **Ways:** A) a dedicated database worker owning its connection; B) one writer and short-lived/read-only reader connections; C) asynchronous repository API with cancellable paged requests.
- **Recommend:** A with C-shaped commands, then B if measured contention warrants it. Preserve save-before-success acknowledgements. A cancelled search must not overwrite a newer selection. Test a slow disk/large history while audio results arrive.

### D6. Page queries and debounce search — P1 / M

- **Observed.** Opening a conversation loads its full timeline. The sidebar can query all sessions and filtered sessions on each keystroke. Saved translation already fetches pending or failed messages in pages of 32 ordered by message ID.
- **Ways:** A) short search debounce plus indexed keyset pagination; B) session summary fields maintained transactionally; C) incremental models with background queries and cached pages.
- **Recommend:** A+C before denormalizing counts. Measure query plans using representative data, not only one session with 2,000 messages. Test many sessions, 10,000+ messages, punctuation, accents, non-Latin text and concurrent arrivals; keep all saved records accessible.

### D7. Store event time separately from processing time — P1 / M

- **Partly implemented through Q6.** Schema v5 stores capture start and end separately from the time the original was saved. History uses capture time to position new captions around Pause, Resume and gap events. Older messages use their saved timestamp.
- **Ways:** A) store capture range, finalized time and saved time; B) a session event sequence ordering all timeline entries; C) map audio offsets to pause-aware wall time.
- **Remaining.** Evaluate a shared event sequence and a separate model-completion timestamp. Verify ordering across Pause and Resume with delayed recognition and real devices.

### D8. Keep schema fields meaningful and relationships valid — P1–P2 / M

- **Observed:** fields such as `model_settings_json`, recognition confidence, overlap status, colours and local-user flags are present but not fully populated/exposed. A foreign key alone does not ensure a message's session-person belongs to the same session.
- **Ways:** A) document reserved fields and validate writes; B) populate useful provenance/status fields now; C) remove genuinely obsolete fields through a backed-up migration later.
- **Recommend:** A+B for settings/model provenance; do not delete reserved columns just because today's UI ignores them. Validate time ranges, score ranges, embedding sizes and cross-session relationships. Test rejected invalid writes without damaging valid history.

### D9. Improve backup, restore and maintenance UX — P1–P2 / M

- **Current.** The backup API and maintenance tools are available. A user-facing restore workflow remains open. Maintenance can run while paused inference is still producing results.
- **Ways:** A) background consistent backup with progress; B) verified restore into a separate file with original retained; C) scheduled/size-based maintenance only when safe.
- **Recommend:** A+B, with maintenance gated on actual outstanding work. Do not copy only the main SQLite file while an active WAL holds changes. Check destination overwrite races, free space, partial backup cleanup, checkpoint effects and restore integrity. [SQLite backup API](https://www.sqlite.org/backup.html)

### D10. Protect against a second app instance — P0 / M

- **Risk:** each new MainWindow calls `recover_interrupted_sessions()` for all live/paused sessions. With two app instances on one database, the second can mark the first instance's session incomplete.
- **Ways:** A) single-instance lock keyed by database path; B) owner IDs with leases/heartbeats and scoped recovery; C) separate explicitly selected workspaces/databases.
- **Recommend:** A for this desktop prototype; B only if multi-instance support is intended. Test two processes starting together, stale locks after a crash, two different databases and safe handoff to the existing window.

### D11. Give voice data and transcripts an explicit privacy policy — P1–Future / M–L

- **Observed.** Local storage uses standard SQLite. Session voice signatures persist for the saved conversation. Database backups can also contain transcripts and voice signatures.
- **Ways:** A) clear retention/delete scopes and restricted filesystem permissions; B) encrypt selected voice fields with a user-bound OS mechanism; C) whole-database encryption with backup/key recovery designed alongside it.
- **Recommend:** A now. Evaluate B/C against an actual threat model; a same-user malicious process is a different threat from someone copying a disk. DPAPI is user/machine-bound by default and complicates portability. No secure-erasure promise for SSDs/backups. [Microsoft DPAPI](https://learn.microsoft.com/en-us/windows/win32/api/dpapi/nf-dpapi-cryptprotectdata)

## 12. UI, chat, overlay and accessibility

Sources: all files under [app/ui](app/ui), especially [chat view](app/ui/chat_view.py), [sidebar](app/ui/history_sidebar.py), [overlay](app/ui/caption_overlay.py) and [finishing dialog](app/ui/finishing_dialog.py).

### U1. Render only the message rows that are needed — P1 / L

- **Observed:** each caption creates a frame, labels, layout and row widget. Every saved message is rebuilt when a conversation is loaded; display-mode changes visit all bubbles.
- **Ways:** A) page a limited widget window; B) `QListView` with a `QAbstractListModel` and painted delegates; C) Qt Quick/QML ListView with item reuse.
- **Recommend:** B for the current Widgets app. Preserve selectable text, wrapping, context menus, keyboard access and variable row heights. Validate 10,000-message browsing, memory and p95 scrolling latency. [Qt model/view](https://doc.qt.io/qt-6/model-view-programming.html), [QML ListView](https://doc.qt.io/qt-6/qml-qtquick-listview.html)

### U2. Preserve the reader's position by message identity — P1 / M

- **Current:** manual Refresh preserves pixel positions, and auto-follow occurs near the bottom. Renaming/remembering and other reloads do not consistently preserve the same reading anchor.
- **Ways:** A) preserve first visible message ID plus pixel offset; B) incremental row updates rather than full reloads; C) per-conversation scroll/unread state.
- **Recommend:** A+B. Test refresh while new rows arrive, changing font/display mode, speaker renaming, switching conversations and loading older pages. Keep To bottom, and optionally show a new-message count instead of moving a user who is reading earlier text.

### U3. Bound work per GUI update — P1 / M

- **Partly implemented through Q1.** The GUI applies live results in batches of 32 and can replay committed messages in pages if its display buffer fills. Stop drains the final notifications. Full history loads and ordinary widget layout still need separate performance work.
- **Ways:** A) batch by a small time/row budget then reschedule; B) persist results in a worker and notify the UI of changed IDs; C) coalesce redundant wake-up signals.
- **Recommend:** A+C first, B with D5. Final Stop must still acknowledge all accepted results, not discard the tail because a batch limit was reached. Test a burst of hundreds of results while clicking Pause, Refresh and Close.

### U4. Make the layout responsive before adding more controls — P1–P2 / M

- **Observed/historical:** many fixed horizontal control rows, minimum widths and group-box dimensions leave limited room on small/high-DPI screens. Previous overlap/button-clipping reports are documented in the conversation history.
- **Ways:** A) move advanced controls to a collapsible settings panel; B) responsive tabs/drawer and compact toolbar; C) full chat-first UI redesign.
- **Recommend:** A now; C only after core validation. Keep the requested taller capture buttons. Test minimum window size, 125/150/200% scaling, long translated labels, large fonts and laptop resolutions; do not judge layout only at 1050×760.

### U5. Make processing states obvious and actionable — P1 / M

- **Partly implemented.** Bubbles can show pending, failed and skipped translations. Saved conversations offer a retry for pending or failed captions. Status-bar messages can still overwrite save errors, and the Stop estimate covers recognition and translation.
- **Ways:** A) persistent stage/status badges and a small issue panel; B) a task drawer with progress and Retry; C) inline message states for saved/pending/failed/skipped results.
- **Recommend:** A+C. Show warm-up, capture paused, processing backlog, unsaved history and unavailable model distinctly. Estimate using stage-aware recent timings, label it approximate, and show a stall instead of an endless confident ETA. Do not add a meaningless Keep waiting action back.

### U6. Make overlay behavior robust across screens and games — P1–P2 / M

- **Observed:** geometry recovery accepts any screen intersection, so an overlay can remain mostly off-screen; one long caption can exceed useful space. Click-through removes direct mouse control.
- **Ways:** A) clamp a usable part of the overlay to the active monitor and add Reset position; B) adaptive line/font limits with an explicit expansion path; C) a dedicated native overlay later.
- **Recommend:** A+B. Keep a keyboard/main-window escape route from click-through. Test monitor removal, mixed DPI, borderless/fullscreen games and focus behavior. Always-on-top is not a guarantee of visibility over every exclusive-fullscreen game.

### U7. Add accessibility and consistent visual rules — P2 / M

- **Observed:** colours and styles are embedded across widgets; many actions rely on mouse/context menus. Plain-text caption labels already avoid unintended rich-text interpretation.
- **Ways:** A) shared theme tokens, accessible names, tab order and shortcuts; B) system palette/high-contrast support; C) a declarative UI design system during a future redesign.
- **Recommend:** A+B. Provide keyboard access to remember/rename and a safe Pause/Resume shortcut. Test screen-reader announcements, contrast, focus, text zoom, non-Latin/RTL content and keyboard-only navigation. Keep plain-text rendering unless a sanitized rich-text feature is explicitly added.

### U8. Add correction/export features with clear data semantics — Future / M–L

- **Current:** captions are final model outputs; Clear screen is not Delete history. Export and manual corrections remain future features.
- **Ways:** A) export saved original/translation as text/Markdown; B) versioned user edits and speaker reassignment; C) SRT/VTT export once capture timing/gaps are trustworthy.
- **Recommend:** A before B/C when scheduled. Retain original machine text and an edit marker; decide whether editing original text triggers retranslation. Exports must not silently replace unsupported-language text or use model-completion timestamps as subtitle timing. Test round trips and deletion boundaries.

## 13. Configuration, installation and dependencies

Sources: [requirements](requirements.txt), [development requirements](requirements-dev.txt), [settings](app/ui/overlay_settings.py), [README](README.md), [entry point](app/main.py).

### C1. Make a fresh environment reproducible — P1 / M

- **Observed:** direct packages are pinned, but transitive versions, package hashes and model acquisition are not fully locked. An already-working local environment does not prove a fresh install works.
- **Ways:** A) hashed, fully resolved requirements for supported Windows/Python; B) `pyproject.toml` with a uv lock; C) a locally managed Conda environment if native compatibility actually requires it.
- **Recommend:** A or B, choosing one documented workflow. Keep environment/cache/tools in the project and avoid global installs. Test a separate clean environment without replacing the current `.venv`. [uv locking](https://docs.astral.sh/uv/concepts/projects/sync/)

### C2. Centralize model manifests and validation — P1 / M

- **Observed:** speech/translation paths and settings are hardcoded in adapters; speaker hashes are documented, but there is no common manifest/preflight for all required files.
- **Ways:** A) local manifest listing source revision, files, hashes, format, languages and licence; B) a model registry with install/validate/load adapters; C) signed model bundles later.
- **Recommend:** A+B without requiring a downloader yet. Check tokenizer/config/weights together, supported runtime and available memory/disk. Cache validation by known artifact identity where safe; do not hash gigabytes before every Start. Test incomplete, corrupted and wrong-format model folders.

### C3. Provide useful preflight and first-run guidance — P1 / M

- **Observed:** the README gives model locations but not a complete install/conversion procedure. Start can discover missing assets only after capture begins.
- **Ways:** A) a read-only diagnostic command and exact manual setup guide; B) a first-run readiness screen with actionable errors; C) resumable downloader/installer with checksum and extraction safeguards.
- **Recommend:** A+B now; C belongs with future installation work. Distinguish missing optional speaker models from required speech/translation assets. Check device permission, path writability and disk space. Never download silently during offline operation.

### C4. Save validated settings before a crash loses them — P1 / M

- **Observed:** most main-interface settings are saved on close; overlay saves happen separately. Parsing/default helpers are duplicated, settings have no explicit schema version, and write status is not surfaced.
- **Ways:** A) typed settings object with per-field validation and debounced save; B) versioned JSON/TOML with atomic replacement; C) continue QSettings behind a typed service with migration/status checks.
- **Recommend:** A+C. Avoid resetting unrelated valid fields when one value is bad. Never auto-start capture after restoration. Test crash-after-setting-change, invalid values, read-only destination, unsupported device and reset/import behavior.

### C5. Centralize paths and reduce unnecessary dependency coupling — P2 / M

- **Observed:** project roots and paths are computed in several modules; settings are stored elsewhere by default. Optional speakers/diagnostics and model libraries influence imports/setup.
- **Ways:** A) one application-path/config service and lazy optional imports; B) runtime/dev/diagnostic dependency groups; C) an ONNX-focused backend to remove redundant runtimes after parity tests.
- **Recommend:** A+B, evaluate C with V5. Keep direct-file startup working until a replacement entry point is documented. Do not remove PyAV merely because the live path passes NumPy arrays: it supports faster-whisper's dependency path. Test imports with optional assets absent.

### C6. Packaging and upgrades remain a separate future stage — Future / L

- **Ways:** A) documented project-local environment; B) one-folder Windows package with external model/data directories; C) installer or portable distribution with validated model bundles.
- **Recommend:** A until runtime gates pass, then compare B/C. Evaluate PyInstaller versus another supported packager using the same smoke tests rather than assuming one solves native crashes. Keep history outside replaceable application files; preserve backups/settings on upgrade and uninstall unless the user chooses deletion. Test clean Windows, offline startup, model licences, signatures and rollback. No packaging files are added by this plan.

## 14. Performance measurements, logs and diagnostics

Sources: [performance counters](app/core/performance.py), [logging](app/core/log_setup.py), worker statistics and both diagnostic modules.

### O1. Measure delay from sound to visible text — P1 / M

- **Observed.** The app logs model timings. End-to-end measurements still need two milestones per message ID: sound to visible original, and visible original to displayed translation. Measure offline retries separately from live latency.
- **Ways:** A) monotonic timestamps on every job/stage; B) a bounded local event trace; C) a profiling session with a sampling profiler plus application counters.
- **Recommend:** A and a small bounded trace. Report median/p95, queue age, model load, database latency and render time separately. Avoid logging transcript content. Test metrics against an injected clock so waiting is not accidentally counted as inference.

### O2. Make CPU/RAM statistics easy to interpret — P1 / S–M

- **Observed:** process CPU can exceed 100%; peak RAM belongs to the process lifetime. Paused wall time can dilute session averages, and final RAM after model unloading hides peak active usage.
- **Ways:** A) show core-equivalent CPU plus machine-normalized CPU; B) separate capture/inference/pause/drain durations; C) rolling CPU/RAM/queue graphs later.
- **Recommend:** A+B. For illustration, 331% process CPU is roughly 3.31 logical-core equivalents, not 331% of the entire computer. Label memory units and measurement scope. Graphs should use a bounded sample buffer, not unlimited history in memory.

Also separate overload skips, user cancellations, unsupported languages, Unknown speakers and actual engine errors in counters. Current failed totals can include intentionally skipped work; they should not be interpreted as accuracy scores or all as model failures.

### O3. Use a whole-application resource budget — P1–Future / M

- **Current:** one ASR worker still competes with translation, speaker inference, VAD, rendering and the game; individual engine thread settings do not guarantee a total CPU limit.
- **Ways:** A) manually tested thread presets; B) a lightweight scheduler prioritizing capture/ASR and limiting optional work; C) hardware-aware model/thread scaling later.
- **Recommend:** A+B with user-visible trade-offs. Keep speech recognition at one worker. Do not claim a hard CPU cap from a thread count, or use realtime process priority. Compare game frame-time spikes, not only average FPS. C stays distant future.

### O4. Strengthen logs without storing private content — P1–P2 / M

- **Current:** rotation and native faulthandler tracing already exist. Bootstrap imports occur before logging setup, and native trace writes are outside the normal logger's rotation accounting.
- **Ways:** A) earlier minimal crash logging plus session/job/thread IDs; B) central queued log writer with warning rate limits; C) opt-in diagnostic bundle with redaction and retention limits.
- **Recommend:** A, then B if logging contention is measured. Preserve four roughly 2 MiB files; describe the cap as approximate when a single record/trace is large. Test unwritable logs, rollover failure, duplicate setup, crash tracing after rotation and exceptions that might contain sensitive strings.

### O5. Make diagnostic tools portable and trustworthy — P2 / M

- **Observed:** diagnostics rely on fixed local sample paths; offline WAV reading is limited to 16-bit PCM and can load the whole file. Reports mostly count events rather than score accuracy.
- **Ways:** A) CLI options for input/config/output plus explicit format checks; B) reusable replay engine used by diagnostics and tests; C) a benchmark dashboard later.
- **Recommend:** A+B. Include fixture source/licence/hash and actual configuration in results. Handle missing input, unsupported WAV, long files and cancellation cleanly. Do not overwrite user media, and keep synthetic test results separate from real-model results.

## 15. Tests, CI and engineering quality

Sources: [tests](tests), [fixtures](tests/conftest.py), [GitHub workflow](.github/workflows/tests.yml), [pytest configuration](pytest.ini).

### X1. Separate fast logic tests from native/model tests — P1 / M

- **Observed.** Lifecycle tests use simulated devices and models. Real WASAPI behavior and translation quality need separate coverage. The startup test file mixes several responsibilities.
- **Ways:** A) unit/integration/UI/native/model test markers; B) small dedicated contract suites per adapter; C) a headless end-to-end replay harness.
- **Recommend:** A+B, then C. Split `test_startup.py` by responsibility while preserving coverage. Keep PR tests quick/offline; run real-model checks manually or in a dedicated job with explicit assets. A mocked transcript is not a quality benchmark.

### X2. Make lifecycle and concurrency tests deterministic — P0–P1 / M

- **Observed:** many tests use polling, short timeouts and simplified monitors. The isolated direct-file startup subprocess has no timeout. Existing teardown correctly destroys Qt objects on the GUI thread and should be retained.
- **Ways:** A) event/barrier-controlled workers and fake clocks; B) parameterized state-transition tests; C) property-based operation sequences with reproducible seeds.
- **Progress.** Controlled-delay tests cover capture and shutdown races, a slow speaker, and Stop while recognition and translation are active. An on-disk restart test checks that pending captions finish in the same bubbles and a failed translation can be retried.
- **Next.** Add deterministic tests for result callbacks that raise, the speaker model-load race, missing speaker results, and queue overflow. Add timeouts and diagnostics for the startup subprocess test.

### X3. Test storage failures, schema checks and recovery — P1 / M

- **Current.** Tests cover fresh creation, rejecting incompatible versions, and reopening a backup copy. Many other tests use in-memory SQLite.
- **Remaining.** Use temporary on-disk files to test locked or full storage, multi-instance recovery, and crashes during save. Check that related writes stay consistent and search reflects updates and deletions.

### X4. Build an accuracy and performance test set — P1 / M

- **Ways:** A) small licensed French/English reference clips with transcripts/speaker intervals; B) user-approved representative device/game recordings; C) larger public corpora for periodic comparisons.
- **Recommend:** A first, B only with explicit recording consent. Track word error, important translation meaning errors, speaker false accepts/rejects, diarization error where applicable, latency and memory. Define expected results before tuning thresholds, separate tuning/test clips, and retain counterexamples. Current success counts do not establish accuracy.

### X5. Make CI repeatable and useful for merges — P1 / M

- **Current:** Windows/Python 3.12 tests run for pull requests and manually, with read-only repository permission and a 30-minute job timeout.
- **Ways:** A) retain this job and add dependency caching, JUnit output, failure diagnostics and concurrency cancellation; B) split static/fast/native jobs; C) optional scheduled model benchmarks or merge-queue checks if the repository uses them.
- **Recommend:** A then B. Use explicit temporary history/settings paths, run `pip check`, avoid uploading user data, pin actions to reviewed commit SHAs and maintain update automation. Required status checks need repository settings; a YAML file alone does not enforce merges. [GitHub security guidance](https://docs.github.com/en/actions/reference/security/secure-use)

### X6. Add static checks and remove only proven dead code — P2 / M

- **Observed:** similar settings parsing/factory signatures and repeated lifecycle/UI code can be simplified; some apparent dead fields are future schema or test seams.
- **Ways:** A) Ruff lint/format plus targeted type checking; B) strict interfaces and small manual refactors; C) coverage-assisted dead-code investigation.
- **Recommend:** A+B incrementally, keeping tools local. Review unused imports, broad exception boundaries, object-typed signals, factory keyword compatibility and duplicated constants. Do not remove compatibility entry points, native lifetime guards, safe copies, diagnostics or tests simply to reduce lines. [Ruff](https://docs.astral.sh/ruff/)

## 16. Documentation, repository and generated assets

### H1. Resolve stale or ambiguous project information — P1 / S

- **Observed:** `PLAN.md` says current branch `feat/packaging`, while `.git/HEAD` says `develop`. It mixes implemented behavior, open validation and future work. README mentions speaker/diagram details without clickable destinations.
- **Ways:** A) correct links and remove branch names that become stale; B) separate current architecture, roadmap and test evidence; C) keep a small decision log linked from PLAN.
- **Recommend:** A+B with a short decision log. Preserve old test dates and limitations; do not relabel historical checks as current validation. Keep this file a proposal catalogue, not a second conflicting implementation status sheet.

### H2. Keep authored documentation available in a fresh clone — P1 / S–M

- **Observed:** `.gitignore` excludes all `docs/`, including the diagram source and design guide. Local availability is not repository reproducibility.
- **Ways:** A) track authored Markdown/builders/assets and ignore only generated outputs; B) publish generated SVG/DOCX as release artifacts; C) keep small generated assets tracked with a rebuild/check command.
- **Recommend:** A plus a deliberate B/C choice. Do not commit caches, model weights or private history. Add link checks and preserve official logo provenance; changing ignore rules/tracking is later implementation, not done in this review.

### H3. Use one source for design documents and diagrams — P2 / M

- **Observed:** document content lives in an ignored PowerShell generator, a Python script parses its statements, and the diagram builder executes at import time. Paths/dates/settings are repeated manually.
- **Ways:** A) one structured content source with thin Markdown/DOCX/SVG renderers; B) Markdown as canonical prose plus a separate diagram manifest; C) retain manual artifacts but add consistency checks.
- **Recommend:** B. Move maintained builders out of disposable caches, add a main guard/CLI, remove unused imports only after validation, and keep rendering tools optional. Test rebuilding from a fresh checkout without absolute `E:\...` assumptions; retain visual QA for Word/diagram layout.

### H4. Record licensing, support limits and dependency provenance — P1–P2 / M

- **Observed:** model source/hash documentation is strongest for speakers; there is no top-level project licence or unified third-party/model inventory.
- **Ways:** A) a dependency/model attribution manifest and chosen project licence; B) generated software bill of materials with periodic review; C) release-time licence verification as part of packaging.
- **Recommend:** A now, B/C later. The project owner must choose the project's licence. Verify software and weight licences separately, including Qt distribution obligations, model conversions, sample audio and logos. Document supported Windows/Python/devices and known limits; do not assume “downloadable” means unrestricted redistribution.

## 17. Larger architecture alternatives

These options can be combined selectively. Their expected benefits are engineering hypotheses until measured. A rewrite is not automatically faster, more stable or smaller.

### Option 1 — Modular Python application, same UI and models

Separate domain records, capture adapters, model adapters, session controller, repository and presentation. The UI sends commands and renders state; it does not own pipeline policy.

- **Benefits:** lowest migration risk; reuse existing tests, model artifacts and UI; easier isolated benchmarks.
- **Costs:** native libraries still share the main process; a native access violation can still terminate it.
- **Migration:** introduce job IDs and contracts, extract the controller, extract storage, then simplify views. Avoid a giant generic plugin framework.
- **Choose when:** the main problem is coordination/maintainability. **Recommended first direction.**

### Option 2 — Supervised local worker processes

Keep PySide6 in one process and move risky native audio/inference components behind local IPC. Keep a single Whisper instance; process isolation is not a request for parallel Whisper workers.

- **Ways:** one engine process for simplicity; separate capture/inference processes for stronger isolation; one process per model only if resource measurements justify it.
- **Benefits:** a crashed engine can be detected without losing the UI; worker lifetime can be managed more explicitly.
- **Costs:** extra memory/startup, message serialization, Windows spawn/import constraints and more recovery logic. Isolating only inference does not protect against capture crashing inside the UI process.
- **Contract:** versioned messages with session/job/generation IDs, bounded audio/result transfer, readiness, acknowledgements, failure outcomes and heartbeat. No Qt widgets or database connection shared with workers.
- **Safety:** terminate only isolated owned workers; discard/recreate their damaged IPC channels, never blindly reuse a queue after termination. Keep committed text and mark unfinished jobs interrupted. Start with copied small payloads; shared memory requires explicit ownership and crash cleanup. [Python multiprocessing](https://docs.python.org/3.12/library/multiprocessing.html)
- **Choose when:** native crashes/hangs remain reproducible or containment is a release requirement. Prototype one boundary before moving everything.

### Option 3 — Streaming-first captions

Change the main unit from a completed VAD chunk to an ongoing utterance with stable identity and revisions.

- **Ways:** short overlapping Whisper windows with agreement rules; a streaming sherpa-onnx recognizer; small live recognizer followed by optional final refinement.
- **Benefits:** earlier readable text, less waiting for long speakers, potential finer speaker alignment.
- **Costs:** revision/deduplication logic, different language behavior, translation stability and potentially higher CPU from repeated decoding. Two-pass recognition should not become two concurrent Whisper workers on this PC.
- **Data rules:** temporary revisions are replaceable; final original text is durable; translation starts at an agreed stable/final boundary; final corrections carry versions. Pause/Stop finalize the utterance once.
- **Choose when:** measured first-text delay is the main unresolved requirement. Test French and English support per exact model; sherpa-onnx provides streaming model families, not universal language coverage for every model. [Official model listings](https://github.com/k2-fsa/sherpa-onnx)

### Option 4 — Qt Quick/QML frontend with the Python engine

Keep the backend and SQLite; replace Widgets presentation with QML models/delegates.

- **Benefits:** flexible chat layouts, themes and reusable visible rows; good separation if the backend contracts already exist.
- **Costs:** learning/debugging a second UI layer, graphics/DPI testing, rewrite of selection/context menus/overlay interactions. It does not make Whisper inference faster.
- **Migration:** first expose a `QAbstractListModel`, then replace only the conversation pane, then other controls if justified. Keep the current UI as a fallback until parity is tested.
- **Choose when:** a substantial WhatsApp-inspired redesign is approved. Prefer this over a whole-app rewrite if Python/Qt remain acceptable. [Qt Quick ListView](https://doc.qt.io/qt-6/qml-qtquick-listview.html)

### Option 5 — Web-style UI with a strictly local backend

Use Tauri with a bundled Python/native sidecar, or a local browser UI talking to an explicitly started local engine.

- **Benefits:** familiar web layout tooling and virtualized chat components; UI/backend independent development.
- **Costs:** JS/TypeScript toolchain, IPC/security surface, packaging and desktop overlay integration. A plain browser page cannot simply inherit the current unrestricted WASAPI capture path.
- **Privacy/security:** never expose the backend to the LAN by default. Prefer constrained IPC; if loopback HTTP/WebSocket is used, add authentication, origin checks and explicit lifecycle ownership. Rendering transcript text must not execute markup/scripts.
- **Migration:** reuse the headless command/event protocol from Option 2. Prototype capture, overlay, clipboard and offline startup before a complete frontend rewrite.
- **Choose when:** web UI skills/design requirements justify the extra stack. Tauri supports sidecar binaries, including packaged Python applications. [Tauri sidecars](https://v2.tauri.app/develop/sidecar/)

### Option 6 — Native Windows shell or native processing core

Two different changes: A) C# WPF/WinUI shell with a local engine; B) C++/Rust audio/model core with either the current Qt UI or a new shell.

- **Benefits:** direct Windows audio integration, clearer native resource ownership and possible reduction in Python dependency footprint for a carefully chosen model stack.
- **Costs:** substantial rewrite, native build/distribution work, new UI tests and adapter work for every model. Python is often orchestrating already-native inference, so rewriting orchestration alone may not reduce the bottleneck.
- **Migration:** prototype only capture or the speech adapter first. Compare the same input and model quality under identical hardware settings; preserve SQLite compatibility and user-approved speaker semantics.
- **Choose when:** a narrow native prototype proves a meaningful benefit or long-term Windows integration becomes dominant. WPF is Windows-only; do not describe it as a cross-platform route. [WPF overview](https://learn.microsoft.com/en-us/dotnet/desktop/wpf/overview/), [whisper.cpp](https://github.com/ggml-org/whisper.cpp)

### Option 7 — Local job ledger and replayable text events

The current schema stores live chunk keys, translation state and capture ranges. A fuller ledger could also record interrupted stages and preserve finalized text if the GUI cannot write it.

- **Ways:** current SQLite tables plus stable job/status columns; an append-only text event table with current-state projections; a small bounded durable outbox for finalized text.
- **Benefits:** duplicate-safe delivery, late speaker/translation updates, stronger crash recovery and a UI that can reconnect/reload.
- **Costs:** migrations, update ordering, compaction and additional storage semantics. Full event sourcing is probably excessive for today's app.
- **Important limit:** without saved raw audio, a crashed unfinished recognition job cannot be replayed from audio after restart. Record its interrupted status; do not imply the ledger recreates missing sound.
- **Choose when** failure tests show a need for stronger recovery than the current message rows provide.

### Option 8 — Separate live and offline processing modes

Saved-text translation already runs locally after capture ends. A separate future mode could accept an existing media file for transcription or speaker analysis.

- **Ways:** import an existing user-selected file; process an explicitly consented recording; refine only saved text when audio is unavailable.
- **Benefits:** live mode can prioritize responsiveness while offline mode prioritizes completeness, diarization and export.
- **Costs:** file decoding, progress/cancellation, storage consent and another workflow to test. Offline refinement cannot reconstruct original audio from saved captions.
- **Choose when:** transcript completeness/import becomes a product goal. Reuse adapters and result schemas; do not quietly turn on recording or claim existing history can be retranscribed without audio.

### What I would not introduce now

- Cloud APIs, remote databases, Redis/Kafka or a network microservice deployment for a local single-user app.
- Two Whisper workers on the current PC, unlimited queues or automatically expanded RAM buffers.
- A large local language model as the default translator without quality/resource evidence.
- A vector database for a small set of remembered people.
- A complete UI/language/runtime rewrite before a small prototype demonstrates the benefit.
- Automatic raw-audio recording, automatic permanent person creation or silent profile/model migration.

## 18. Proposed target contracts

These are design proposals, not new implementation files.

| Boundary | Minimum contract | Why |
| --- | --- | --- |
| Capture → preparation | Source/generation ID, format, owned samples, sample sequence, capture time, discontinuity | Detect missing audio and reject stale capture |
| Chunk → inference | Session/job ID, exact audio range, rate, immutable audio, cancellation policy | Match results without relying only on timestamps |
| Inference → controller | Job/stage ID, success/unknown/skipped/error, timing, model identity, text or speaker result | Exactly-one stage outcome and useful diagnostics |
| Controller → persistence | Stable message/job ID, original/translation/speaker versions, capture/final/save times | Atomic, duplicate-safe updates and replay |
| Persistence → UI | Saved acknowledgement or explicit unsaved state; changed message IDs | Avoid pretending displayed means saved |
| UI → controller | Typed Start/Pause/Resume/Stop/Skip/Select/Settings commands | One lifecycle owner, testable without widgets |

Minimum invariants:

1. Every admitted job reaches exactly one terminal outcome per required stage, even after a worker fails.
2. No result from an old generation can be saved into a new session.
3. Audio, job, join, result, UI and diagnostic buffers all have documented limits and overload behavior.
4. Capture callbacks never wait on inference, database writes or GUI work.
5. Stop and Close do not declare completion before result persistence is acknowledged or failure is explicitly reported.
6. Pause/Resume retains session identity and does not wait for ASR/translation queues to empty.
7. A speaker mistake cannot silently grant permanent identity approval or contaminate profiles without the selected update policy.
8. All existing user-visible capabilities remain available unless a separate change is approved.

## 19. Step-by-step implementation order

R1–R4, R7 and R8 A+B are implemented and covered by automated tests. Slices 1 and 2 still have queue, history and live-device checks. The product stages below keep their existing numbering.

| Slice | Scope | Dependency | Exit check |
| --- | --- | --- | --- |
| 1. Safety regression tests | R1–R4, R7, R8 and Q1 covered. Add tests for Q4, D1/D3/D10, S1 and remaining X2/X3 cases. | None | Reproduce each failure with a test before changing its behavior |
| 2. Lifecycle ownership | R1–R4, R7 and R8 A+B implemented. Run full live Windows checks. | Relevant tests from slice 1 | Start, Pause, Resume, Stop and Close are safe through failures, device release and delayed work |
| 3. Reliable job/result flow | Q1 and Q6 implemented. Continue with Q2–Q5 and Q7. | Capture lifecycle in place and relevant tests for each change | Bounded stress test, missing speaker, duplicate/stale events and Skip policy pass |
| 4. Reliable history | D3 complete. Continue with D1/D2/D4/D7–D10. | Stable IDs from slice 3 | Save failures visible; atomic replay, backup/restore and second-instance tests pass |
| 5. Measurements and low-CPU tuning | O1–O5, M1, V1/V3, A4 | Stable pipeline | Repeatable current-PC baseline; chosen setting improves agreed metrics without quality loss |
| 6. Controller/adapters extraction | R5 B and R6 A implemented. C4/C5 remain. | Existing tests preserved | Capture lifecycle can be tested without a window and both audio sources share a caption pipeline |
| 7. Earlier useful text | M3 and saved translation implemented. Continue with T2, Q3 and D2. | Stable IDs/storage | Original appears independently and translation and speaker results update the same saved bubble |
| 8. Speaker quality | S1–S10, V6, X4 | Replay harness and model identity | Known/unknown, mixed/overlapping and cross-session tests meet agreed error thresholds |
| 9. History/UI scale | D5/D6, U1–U3/U5 | Controller/storage boundaries | Large histories stay responsive and refresh keeps the reading anchor |
| 10. Polish and reproducibility | U4/U6/U7, C1–C3, X5/X6, H1–H4 | Earlier slices | Fresh local setup, CI, docs and display/accessibility checks pass |
| 11. Architecture experiments | Options 2–8, one at a time | Baseline/measurement contracts | Written keep/reject decision based on evidence; old path still usable |
| 12. Deferred product work | Export/editing, full redesign, packaging, future languages/scaling | Explicit user approval and stability gates | Dedicated acceptance criteria; no surprise scope expansion |

A faster result should not require waiting for every slice: small independent documentation, validation and test improvements can accompany the relevant slice. Keep tests integrated throughout, as requested; there is no giant standalone Stage 0 benchmark blocking all progress.

### Relationship to the existing stages

| Existing stage | Improvements to prioritize |
| --- | --- |
| 0 — Foundation | R5 option B and R7 implemented. C1–C5, X5/X6 and H1–H4 remain. |
| 1 — Microphone | R2/R3, R6 A and Q6 implemented. Verify with a real microphone, then continue with R4 and A1–A6. |
| 2 — VAD | Q6 preserves timestamps and resets detection at gaps. Continue with V1–V6. |
| 3 — Recognition | M3 delivers originals immediately. Remaining work includes result bounds, chunk identity, recognition quality and latency measurement. |
| 4 — Translation | T1 supports offline completion and retry. A live translation switch, model provenance and T2–T4 remain open. T5 is deferred. |
| 5 — Computer audio | R1/R2/R3, R6 A and Q6 implemented. Verify with a real output device and investigate the historical crash. Continue with A1–A5. R6 C and A7 remain future work. |
| 6 — Controls | R7 and R8 A+B implemented. Continue with Q5, U5 and live Pause/Resume/Stop/Close checks. |
| 7 — Chat/overlay | U1–U7; full redesign remains a separate decision |
| 8 — History | Fresh schema v5 stores capture ranges, gap events, translation state and live chunk keys. Continue with write failures, safe replay and backup/restore. |
| 9 — Session speakers | S1–S4/S7/S10, real speaker reference tests |
| 10 — Remembered people | S4–S9, model identity, quality/forgetting rules |
| 11 — Packaging | C6 only after runtime/reproducibility gates and approval |

## 20. Measurement and acceptance checklist

Do not claim an improvement merely because code is shorter or CPU usage dropped. Lower CPU can also mean a slower queue. Record hardware, Windows version, model hashes, dependency lock, settings, input and cold/warm state for comparisons.

### Repeatable comparison procedure

1. Establish a baseline with the current implementation and identical approved inputs.
2. Change one meaningful variable: thread count, chunking, engine, UI rendering or storage strategy.
3. Repeat runs; include idle, normal playback, deliberate overload and a user-approved game workload.
4. Compare throughput, median/p95 delay, drops, accuracy, peak active memory and UI/game responsiveness.
5. Keep the change only when its benefit and acceptable trade-off are recorded; otherwise revert the experiment through normal development review.

Suggested initial targets below are **proposals**, not measured current performance or promises for this PC. Agree on exact limits before implementation.

| Area | Acceptance direction |
| --- | --- |
| Lifecycle | The automated suite passes the simulated failures covered so far. Live Windows tests still need to cover repeated starts, device release and failure recovery. |
| Queue memory | Accounted bounds hold under sustained overload and a stalled consumer; every loss has a visible outcome |
| UI response | Aim for normal control feedback within 100 ms; measure p95 event-loop stalls separately from actual capture/model readiness |
| Pause/Resume | Queue length does not gate Resume; preparation/device delay is visible and cancellable |
| History | Save failures are visible. Replayed results avoid duplicate messages. Incompatible history files are rejected before schema changes. |
| Latency | Measure sound-end→original and original→translation separately; choose a target from the baseline rather than inventing a universal value |
| Quality | No unacceptable regression on held-out French/English text and speaker tests; names/numbers/negation reviewed explicitly |
| Memory | Warm-session baseline returns to a stable range across repeated sessions; distinguish allocator caching from a leak |
| Gaming | User-approved frame-time/FPS budget, compared with the same scene without captioning; one Whisper worker retained |
| Privacy/offline | No unexpected network use or raw-audio files during normal captioning; diagnostic/export behavior is explicit |

### Tests still requiring real devices or human review

- At least a 30-minute live run, followed by repeated start/stop and pause/resume; check memory, lag and saved history.
- USB/Bluetooth/HDMI disconnect/reconnect, output switching, missing defaults, permissions and suspend/resume.
- Native Start computer audio crash investigation with useful traces; do not call it fixed because a few short starts succeed.
- Real English and French translation review, short utterances, long speech, code-switching and unsupported languages.
- Known versus new speakers across sessions; similar voices, noisy/quiet speakers, four-plus people, sequential turns and actual overlap.
- On real audio, exercise Stop, Close, Hide progress, Skip remaining and Translate later. Reopen the conversation, finish pending translations and verify original text, order and speaker labels.
- DPI, multiple monitors, overlay click-through, keyboard access and games; verify settings and reading-position restoration.
- Clean local install and offline run with verified model assets; packaging tests only when packaging is restarted.

## 21. File-to-work map

This map covers the maintained source/config/test/doc files so a future implementation can locate each concern quickly. Package `__init__.py` files were also read; retain only useful public exports and metadata, and avoid import-time side effects.

| Files | Main work |
| --- | --- |
| `app/main.py`, `app/__init__.py` | Startup/bootstrap, explicit resource ownership, entry-point compatibility, version metadata: R3/R8, C5, O4 |
| `app/audio/devices.py` | WASAPI input discovery and PortAudio refresh helper. Stable Unicode-safe identity and safer refresh remain (A1, A2). |
| `app/audio/loopback.py` | Recorder ownership and background preparation implemented. Format negotiation and process capture option remain: A3/A7 |
| `app/audio/microphone.py` | Microphone device ownership and capture timestamps. Further format negotiation and callback tuning remain (A3–A5). |
| `app/audio/pipeline.py` | Shared processing, model workers and capture clock. Result bounds, identity and cancellation tests remain (Q1, Q3–Q5). |
| `app/audio/processing.py` | Discontinuity-aware resampling implemented. Format negotiation, validation and metrics remain (A3–A5, O1). |
| `app/core/queues.py` | Total bounds, ownership, closure, validation: Q1/Q2/Q7 |
| `app/core/state.py` | Shared state rules for capture buttons and commands implemented in R7. Additional operation-sequence tests remain under X2. |
| `app/core/performance.py` | Measurement scope, rolling/windowed counters: O1–O3 |
| `app/core/log_setup.py` | Early crash trace, rotation/error handling, structured context: O4 |
| `app/speech/vad.py` | Boundary quality, warm reset, allocation experiments: V1–V5 |
| `app/speech/recognition.py` | Bounded ordered completion, metadata, resource/model choices: Q1/Q4/Q5, M1–M6 |
| `app/translation/translator.py` | Live keyed updates and deferral are implemented. Remaining work includes combined-result bounds, long text and model failure handling (Q1, Q4, T2). |
| `app/speakers/identification.py` | Model-failure check and admission now share a lock. Add a race test and improve matching, model compatibility and profile validation: R4, S4–S8 |
| `app/speakers/diarization.py` | True overlap semantics, turn validation, offline/live distinction: S1–S3 |
| `app/speakers/MODELS.md` | Exact artifact provenance/compatibility and test sample licensing: S6, C2, H4 |
| `app/history/database.py`, `app/history/__init__.py` | Fresh schema and compatibility checks. Atomic save, pagination, integrity and recovery/privacy remain (D1–D11). |
| `app/core/session.py` | Capture lifecycle, live result persistence and saved translation. Bounded result delivery and explicit shutdown ownership remain (Q1, Q3, R8). |
| `app/ui/main_window.py` | Qt presentation, capture configuration, history browsing and settings. Scroll anchoring and settings remain (U2, C4). |
| `app/ui/chat_view.py` | Bubbles update by message ID. Virtualized rows, scroll anchoring and accessibility remain (U1, U2, U7). |
| `app/ui/history_sidebar.py` | Paged/incremental sessions, debounced search, selection: D6, U2/U4 |
| `app/ui/caption_overlay.py` | Screen bounds, long text, focus/click-through: U6/U7 |
| `app/ui/overlay_settings.py` | Shared typed settings, persistence validation and save errors: C4, U6 |
| `app/ui/finishing_dialog.py` | Honest all-stage progress, hidden/stalled state and Skip semantics: Q5, U5 |
| `app/ui/people_dialog.py` | Clear deletion/merge semantics, worker invalidation, accessibility: S8/S9, U7 |
| `app/diagnostics/vad_evaluation.py`, `speaker_evaluation.py` | CLI/replay fixtures, actual quality metrics and large-file handling: V6, O5, X4 |
| `tests/conftest.py`, `test_startup.py` | Isolated stores, Qt lifetime cleanup, split responsibilities, failure/concurrency tests: X1/X2 |
| `tests/test_worker_failures.py` | Worker failures, background preparation, early originals, late speakers, deferred translation after restart and retry (R2, R3, Q5, M3, T1). |
| `test_audio_devices.py`, `test_audio_processing.py`, `test_loopback.py`, `test_microphone.py` | Native adapter contracts, format/gap/failure/timeout scenarios: A1–A5, R1–R4 |
| `test_queues.py`, `test_state.py`, `test_performance.py`, `test_log_setup.py` | Bound all buffers, transitions, timing scope and logging faults: Q1/Q7, R7, O1/O4 |
| `test_vad.py`, `test_vad_evaluation.py`, `test_recognition.py`, `test_translation.py` | Reference boundaries, result/cancel races, long text and language cases: V6, X2/X4 |
| `test_speaker_identification.py`, `test_speaker_diarization.py`, `test_people_dialog.py` | Known/new/mixed voices, real overlap, corruption, profile management: S1–S9 |
| `test_history_database.py`, `test_history_sidebar.py` | Fresh-schema and version checks, storage failure, multi-instance and search scale (D1–D10, X3). |
| `test_chat_view.py`, `test_caption_overlay.py`, `test_finishing_dialog.py` | Large lists, reading anchors, DPI/focus and progress behavior: U1–U7 |
| `requirements.txt`, `requirements-dev.txt`, `pytest.ini` | Locking/groups, supported versions, test markers/static checks: C1/C5, X1/X6 |
| `.github/workflows/tests.yml` | Repeatable PR checks, artifacts, caching and action pinning: X5 |
| `.gitignore`, `.gitattributes` | Authored docs vs generated/private assets, explicit UTF-8/line-ending policy: H2/H3 |
| `README.md`, `PLAN.md` | Fresh-clone setup, truthful current state, links and decisions: H1–H4 |
| `docs/diagrams/README.md`, `build_diagram.py`, SVG/PNG and official assets | Reproducible builder, retained provenance, architecture consistency: H2/H3 |
| `docs/project-design-explanation.docx` and `.cache/doc-qa` helper scripts | Canonical content source, maintainable generator location and rendering QA: H3 |
| `.venv/`, `.cache/`, `models/`, `logs/`, `data/` | Generated/private content: provenance, retention, validation and recovery—not blind deletion or source refactoring |

## 22. Suggested next change

1. **Q2.** Add the 60-second jump to the newest chunk. Defer older audio in a bounded buffer and process it when the live queue is clear.
2. **Live checks.** Use a real microphone and computer audio to measure Stop and Close with captions queued. Verify that final results are saved and capture can restart.
3. **Q3.** Carry the originating session identity through worker events and verify that stale results cannot update a new conversation.

After those changes, make failed or repeated history writes recoverable (D1–D3). Measure original and translation latency before choosing a faster model.

## 23. Short glossary

- **ASR:** automatic speech recognition—turn sound into the original text.
- **VAD:** voice activity detection—decide where speech starts and stops.
- **Embedding / voice signature:** a numeric description of a voice used for comparison, not proof of identity.
- **Diarization:** estimate who spoke when; it does not by itself separate mixed voices into clean recordings.
- **Backpressure:** stop or slow admission when later work cannot keep up; never make an audio callback wait on a model.
- **Idempotent:** receiving the same job/result again does not create another saved message.
- **Atomic transaction:** related database changes all succeed together or roll back together.
- **IPC / sidecar:** communication with a helper process running on the same computer.
- **Virtualized list:** display/render only the message rows currently needed, while keeping all history available.
- **p95 delay:** 95% of measured delays are at or below this value; it reveals slow cases that an average hides.
- **Word error rate:** compare recognized words with a reference transcript, counting missing, added and replaced words.
- **WAL / FTS5:** SQLite's write-ahead journal and full-text search features.
- **dBFS:** sound level relative to the maximum digital level; quieter audio has more negative values.
- **Model fingerprint:** a stable identity/hash for the exact model artifact, separate from the software version that runs it.
