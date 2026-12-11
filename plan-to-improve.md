# Project improvement plan

Item IDs are stable. P0 covers correctness and data loss, P1 reliability and usability, and P2 tuning and polish. S, M and L indicate relative effort. A, B and C refer to design alternatives within each item. See the [product plan](PLAN.md) for runtime decisions and [measurements](Improvement-metrics.md) for test results.

## Runtime and shutdown

### R1. Keep ownership of capture threads until they really stop — P0 / M

Implemented A+B. Loopback retains the thread handle and uses fresh stop signals for each run. Restart waits for the old recorder to exit. Open checks cover blocked reads and native release on real devices. C is a supervised capture process if the Windows crash persists.

### R2. Report fatal worker failures as state changes — P0 / M

Implemented typed failure events and worker health checks. Critical failures stop intake and mark an active session incomplete. Individual caption failures allow later chunks through. Translation retains the original, and speaker failures fall back to Unknown. A heartbeat or process-exit monitor could detect a worker that stays alive but hangs.

### R3. Make startup transactional and asynchronous — P0 / M

Start and Resume prepare required components in the background. Audio admission starts after the session is ready and history is open. Cancellation and failed startup release owned resources. Measure cold Start and Resume on real endpoints before adding cross-session model reuse (M6).

### R4. Contain callback exceptions and model-load races — P0 / M

Implemented A. Speaker admission and load failure share a lock. A failing result receiver reports an error without delivering the same outcome twice. Q3 and Q4 cover delayed callbacks. A single mailbox or worker supervisor remains an option for reconciling unfinished work.

### R5. Move session coordination out of MainWindow — P1 / L

Implemented B. A Qt-independent session service owns lifecycle, persistence and worker events. A headless test exercises Start, Pause, Resume, Stop and a saved-caption update. A Qt-specific controller (A) or separate local engine process (C) remain alternatives.

### R6. Prefer composition for audio sources — P1 / M

Implemented A. Microphone and loopback implement the same capture interface and share the caption pipeline. Keep C, a native Windows capture adapter, for device format or timing requirements the current backends cannot meet.

### R7. Reduce duplicated runtime flags — P1 / M

Implemented A+B. One set of rules guards commands and enables their buttons. Resume works with queued work. Repeated Close requests during Pause lead to one cleanup. Separate capture and processing state machines remain an option for more complex workflows.

### R8. Make ownership and application shutdown explicit — P1 / M

Implemented A+B. Shutdown keeps ownership until each worker exits. Retry Stop is available if resources remain in use. Loopback owns its COM apartment. Exercise Stop and Close with real queued captions. Consider process isolation for native calls that never return. [COM thread lifetime](https://learn.microsoft.com/en-us/windows/win32/api/combaseapi/nf-combaseapi-coinitializeex)

## Queues and data flow

### Q1. Bound all result buffers, not just work queues — P0 / M

Implemented A+C. Rejected recognition chunks can share a timed notice. Speaker and translation result buffers are bounded. Up to 64 view updates are retained, with 32 applied per batch. A blocked UI recovers saved rows from SQLite. A durable job ledger (B) remains an alternative.

### Q2. Budget by audio time, bytes and age — Implemented

Implemented. At 60 seconds of waiting, Whisper selects the newest live chunk next. It backfills retained chunks oldest first when the live queue clears. Limits are 32 deferred chunks, 120 seconds and 8 MiB. Over-limit speech gets a visible skip. Backfilled captions keep their original speech times.

### Q3. Keep late results in their originating capture — Implemented

Implemented. Each callback belongs to one capture, including across Pause/Resume. Old callbacks cannot update a new session. Under overload, skipped speaker checks do not displace a real delayed match. The regression delivered the original speaker result after 32 skips.

### Q4. Do not call external code while holding ordering locks — Implemented

Implemented. Recognition and translation deliver ordered results outside their locks. A speaker result arriving during an original’s database write waits for that original, then updates the same message. A slow receiver leaves worker admission available.

### Q5. Treat cancellation as a session policy — P1 / M

Stop drains accepted work. Translate later lets the active translation finish and retains eligible pending originals. Skip remaining cancels queued inference. Controlled tests cover repeated Skip with all three stages active. Exercise both actions on physical capture. Alternatives are a shared cancellation token, generation checks or a job ledger.

### Q6. Preserve timeline gaps when audio is dropped — P1 / M

Implemented A+B+C. Audio sequence numbers, sample counts and a monotonic clock preserve gaps across resampling and VAD. History distinguishes dropped sound from Pause. Loopback estimates timestamps from block completion. Check gap and next-caption timing on real Windows audio.

### Q7. Give queues explicit lifecycle and admission validation — Implemented A

Implemented A. Queue reads drain accepted frames before returning end-of-stream. Closing admission or stopping a consumer wakes idle workers. Resume reuses the timeline. Oversized blocks advance the drop counters without copying. Profile allocation and callback time before considering a ring buffer.

## Audio capture

### A1. Make device identity reliable — P1 / M

Outputs use endpoint IDs. Microphones restore by normalized name and host API, with Unicode and ambiguity checks. Outputs remain selectable without a Windows default. Test driver renames and profile switches. B adds stable microphone endpoint IDs. C uses one backend for both discovery and capture.

### A2. Refresh devices without global backend disruption — P1 / M

A is in place. Qt debounces device events and refresh waits while capture owns a stream. The guarded microphone reset still acts on process-wide PortAudio state and runs on the GUI thread. B queries Windows endpoints directly. C isolates discovery and capture in a helper. Test hot-plug during state changes.

### A3. Negotiate capture formats — P1 / M

Loopback requests 48 kHz stereo. Try preferred formats and ordered fallbacks (A), native shared-mode mix format (B), or an advanced override (C). Start with A and record the actual rate/channels on USB, Bluetooth and HDMI in mono, stereo and multichannel modes.

### A4. Keep callback work small and predictable — P2 / M

The level meter is throttled to 20 Hz. Measure callback time, allocation and overflow under load. Options are moving meter work to the processor, preallocating owned blocks or a native ring buffer. Preserve an owned copy of driver memory.

### A5. Validate samples and choose a downmix policy — P1–P2 / S–M

Capture rejects malformed and non-finite blocks, records a gap when duration is known, clips out-of-range values and averages channels. Test opposite-phase stereo against channel selection or a weighted mix on real media.

### A6. Add minimum input level only as an optional gate — P2 / M

Open. Speech sensitivity changes VAD confidence. A separate minimum-volume control could start with a preview (B), then an optional dBFS gate with pre-roll, hold and release (A). An adaptive noise floor is a later option (C). Compare quiet speech against false jobs from game noise.

### A7. Per-application sound capture — Future / L

Current capture covers the selected output endpoint (A). Future options are Windows process-tree loopback (B) and explicit virtual-device routing (C). Check OS support, browser child processes and app restarts. [Microsoft sample](https://learn.microsoft.com/en-us/samples/microsoft/windows-classic-samples/applicationloopbackaudio-sample/)

### A8. Compare optional noise reduction without changing the baseline — P2–Future / M

Keep unmodified audio as the baseline. Compare VAD tuning, lightweight filtering and an optional noise-reduction model on the same recordings. Measure missed words and speaker match errors as well as CPU and delay. [RNNoise project](https://github.com/xiph/rnnoise)

## Voice activity detection and chunking

### V1. Separate utterance boundaries from maximum length — P1 / M

Silence can end speech before the user’s maximum chunk length. Compare 400/700 ms silence (A), joining nearby short chunks within a delay budget (B), and sentence-aware finalization (C). Measure jobs per minute, word errors, queue age and first-caption delay.

### V2. Protect words at forced split boundaries — P1 / M

Chunking preserves the short tail of confirmed speech, including at a forced boundary. Words can still span two independent recognition jobs. Compare low-energy split points (A), short overlaps with text deduplication (B), or streaming recognition (C). Test repeated words and uninterrupted speech at the cap.

### V3. Warm VAD without carrying speech state across pauses — P1 / M

Implemented B. Resume loads a fresh detector while Whisper stays warm. Measure Resume latency and verify that the last utterance finishes once. Compare resetting a warm detector (A) with a persistent VAD worker receiving explicit reset commands (C).

### V4. Reduce repeated array assembly — Forced split implemented

Forced splits use read-only slices and copy only the leftover samples. The cap also applies at silence, gaps and Stop. A five-second split preserved all 80,100 samples, including the last 100. Profile rolling or reusable buffers before changing ownership.

### V5. Compare VAD engines and dependency cost — P2 / M

Benchmark current Silero (A), direct ONNX Runtime with equivalent streaming state (B), and alternative backends such as sherpa-onnx or WebRTC VAD (C). Compare startup, dependencies, quiet speech and false positives. Silero’s current wrapper uses PyTorch. [Silero](https://github.com/snakers4/silero-vad), [Python WebRTC VAD interface](https://github.com/wiseman/py-webrtcvad)

### V6. Make the VAD diagnostic measure quality — P1 / M

Add labelled French and English speech intervals. Combine small fixtures (A), consented device recordings (B) or a licensed corpus (C). Score false speech, missed speech, onset/end error and unnecessary Whisper jobs on noise, music and short turns.

## Speech recognition

### M1. Tune one Whisper worker for the current PC — Setting paused

The desktop app uses one Whisper worker with four CPU threads. Replay supports 1/2/4-thread comparisons. Measure caption delay, queue age, frame time and 1% low FPS in the same game scene before exposing a CPU setting.

### M2. Compare speech models without changing the app — P2 / M

Compare multilingual small (A) with multilingual base, then tiny if needed (B), on identical French and English clips. Score names, numbers, accents, delay, RAM and queue growth. Alternative engines include whisper.cpp and compatible streaming sherpa-onnx models (C). [faster-whisper](https://github.com/SYSTRAN/faster-whisper), [whisper.cpp](https://github.com/ggml-org/whisper.cpp)

### M3. Show ready original text sooner — P1 / L

Final originals appear as soon as Whisper finishes. Translation and speaker matching update the same bubble. A future streaming preview needs a stable message ID and one durable final original before translation.

### M4. Retain useful recognition metadata — P1 / M

Live messages flatten model segments. Keep available segment timings and no-speech indicators (A), benchmark optional word timestamps for alignment/export (B), or refine later offline (C). Test silence, music and uncertain speech.

### M5. Improve language detection and context carefully — P1–P2 / M

Automatic already uses session language evidence (B). Five strong matching FR/EN detections lock the language, every fifth locked chunk rechecks it, and three weak chunks or a confident switch return it to detection. Next compare against manual language on the same clip. Options include a visible confidence indicator (A) and bounded terminology prompts (C).

### M6. Reuse models across sessions under a memory policy — P2 / M

Whisper stays loaded across Pause. A new recording creates new workers. Compare lazy model reuse (A), idle unloading (B), and a long-lived inference process (C). Measure cold/warm latency, RAM and isolation of prompts, speakers and queued jobs.

## Translation

### T1. Separate display choice from processing choice — P2 / M

Original-only display still runs translation. Finish pending translate captions retries saved pending or failed originals after Stop or restart. Explicit skips stay skipped. A separate translation enable switch and model provenance remain open.

### T2. Handle long text and translation failures deliberately — P1 / M

Translation splits long token sequences at sentence or word boundaries, rejoins output in order and reports incomplete output. A failed model direction is cached for that run. Saved-caption retry starts a fresh run. Bilingual review is needed for meaning across boundaries and text without punctuation.

### T3. Strengthen language routing without duplicating existing work — P1 / S–M

Implemented A+B. Language codes are normalized, including regional variants, and the registry supports EN→FR and FR→EN. Other languages retain the original. Evaluate confidence-based routing on short or mixed-language clips.

### T4. Evaluate translation quality and terminology — P1–P2 / M

Start with bilingual review (A) of names, dates, numbers, negation and informal speech. Record recognition and translation errors separately. Compare terminology rules (B), surrounding context or another model (C) only after establishing the baseline. [EN→FR](https://huggingface.co/Helsinki-NLP/opus-mt-en-fr), [FR→EN](https://huggingface.co/Helsinki-NLP/opus-mt-fr-en)

### T5. Keep future language/model changes modular — Future / L

Future. A adds another directional pair, B uses a multilingual model, and C uses a local general-purpose language model. Prefer A when French ↔ Vietnamese is scheduled. Check coverage, conversion support, resource cost and redistribution terms before choosing weights. [Model card](https://huggingface.co/facebook/nllb-200-distilled-600M)

## Speaker detection and remembered people

### S1. Separate mixed-speaker chunks from simultaneous speech — P1 / M

Offline assignment measures each speaker’s coverage once and distinguishes sequential turns from overlapping intervals. Live matching gives at most one label per chunk. Check mixed and overlapping clips against labelled turns.

### S2. Handle speaker changes within a VAD chunk — P1–Future / L

For speaker changes within speech, compare Unknown/mixed labels (A), short sliding embedding windows (B), and diarization aligned to ASR timestamps (C). Score who said which words with two, three and four or more speakers.

### S3. Distinguish diarization from voice separation — Future / L

Diarization estimates who spoke when. For simultaneous speech, try uncertainty flags first, then separate input channels when available, or source separation plus recognition as a later offline experiment. Measure artifacts and added CPU.

### S4. Be more cautious about known versus new voices — P1 / M

A sufficiently long unmatched chunk can create a session speaker immediately. Compare a temporary candidate requiring repeat evidence, margin/quality rules for session and remembered matches, and a calibrated classifier. Track wrong matches, missed matches and duplicate people.

### S5. Prevent weak or mixed chunks from changing saved identities — P1 / M

A weak match can influence later signatures. Compare freezing approved signatures, admitting only long and clean unambiguous samples, and reviewed enrollment. Test deliberate mixed or incorrect samples before enabling automatic profile updates more broadly.

### S6. Version voice signatures by model identity — P1 / M

Signatures record a runtime version. Add model hash and preprocessing version (A), link a model manifest (B) or require explicit re-enrollment for incompatible profiles (C). Decide how existing signatures without fingerprints should be handled. Raw audio is unavailable for regenerating them.

### S7. Validate each profile independently — P1 / S–M

Malformed embedding sizes, invalid norms and incompatible dimensions are skipped per profile. Session speaker numbers remain reserved. Add a user-facing consistency report and handle fingerprint compatibility through S6.

### S8. Scale matching and make profile updates consistent — P2 / M

Benchmark 10/100/1,000 remembered profiles. Options are versioned snapshots and vectorized comparisons, cached normalized matrices, or approximate search at much larger scale. Verify that bubble actions, people management and live matching observe the same changes.

### S9. Clarify identity correction and forgetting — P1–Future / M

Forget voice removes reusable signatures and restores session labels. Conversation-specific signatures follow conversation deletion. Existing backup copies retain their data. Per-message reassignment and finer deletion scopes need product decisions.

### S10. Compare speaker embedding models, not only thresholds — P2 / M–L

Compare TitaNet with better sample selection, another sherpa-onnx embedding model, or a SpeechBrain ECAPA-TDNN adapter. Use held-out same/different-speaker clips from both languages and devices. Each model needs its own thresholds and compatible profiles. [SpeechBrain model card](https://huggingface.co/speechbrain/spkrec-ecapa-voxceleb)

## Database, history and privacy

### D1. Make a failed history write impossible to overlook — Implemented

Implemented A+C. A failed live save stops new audio, shows unsaved originals and retains up to 64 pending writes in memory. Retry saving history runs after Stop. Overflow is reported. A durable text journal (B) could protect unsaved originals across a crash.

### D2. Store one caption atomically and idempotently — Implemented

Implemented A plus stable keys from C. An original and its available speaker details commit together. Late speaker updates and their signatures also commit together. Replaying a session/chunk key preserves the existing message and translation. B is a shared transaction across repository calls.

### D3. Create and validate the current database schema — Implemented

Fresh history uses schema v5. Startup checks the version before applying compatible additions. Older or unrecognized versions are rejected. Optional completion-time and performance tables are created when opening compatible v5 files.

### D4. Define durability and integrity guarantees — P1 / M

Maintenance and copies check SQLite integrity, foreign keys, caption ownership and search consistency. WAL uses NORMAL synchronization. Forced process exit tests cover rollback of unfinished work. Compare FULL under real contention and decide whether to expose it. Power-loss behavior needs separate validation. [WAL](https://www.sqlite.org/wal.html), [SQLite pragmas](https://www.sqlite.org/pragma.html)

### D5. Move slow history work off the GUI thread — P1 / M

Paging, search, recovery, maintenance, backup and restore run in the background. Disk-backed reads use separate connections. Measure large deletes and people-management writes during capture before introducing a dedicated writer (A), expanding separate readers (B), or a cancellable repository API (C).

### D6. Page queries and debounce search — Implemented A and C

Implemented A+C. Search debounces for 250 ms. Sidebar pages hold up to 80 conversations, timeline pages up to 64 entries, with up to 12 pages cached. Stale reads cannot replace a newer selection. Transactional summary fields (B) are an option if sidebar queries become slow.

### D7. Store event time separately from processing time — P1 / M

Implemented A+C. Capture range, caption completion and translation completion are distinct. Earlier records can have empty completion fields. Chat order follows speech time across gaps, Pause and late results. Test delayed recognition on real endpoints before adding an event sequence (B).

### D8. Keep schema fields meaningful and relationships valid — P1–P2 / M

Caption writes validate ranges, confidence and session ownership. Audio gaps require a finite positive duration and keep their original timestamps on replay. Remaining choices are documenting reserved fields, populating model provenance or removing obsolete fields through an explicit compatible change.

### D9. Improve backup, restore and maintenance UX — Implemented A+B

Back up and Restore copy run in the background. Before publishing a new file, both compare required tables, columns, search triggers and unique index names with the app schema, then check data and search integrity. Compatible v5 files can lack optional tables. Existing destinations are protected. Exercise large restores, low disk space and Close during maintenance. [SQLite backup API](https://www.sqlite.org/backup.html)

### D10. Protect against a second app instance — Implemented

The history path is locked before opening or recovering it. Another process can use a separate history file. Tests cover a competing process, normal close and an owner that exits without releasing its lock.

### D11. Give voice data and transcripts an explicit privacy policy — P1–Future / M–L

Local transcripts, session signatures, reusable signatures and backup retention are documented. Remaining choices are clearer retention controls and filesystem permissions, OS-bound encryption for voice fields, or whole-database encryption with recoverable backup keys. [Microsoft DPAPI](https://learn.microsoft.com/en-us/windows/win32/api/dpapi/nf-dpapi-cryptprotectdata)

### D12. Protect pending history when the user closes the app — Implemented

Close drains capture and offers Retry, Keep open or Discard when writes remain. A failed retry keeps the app open. Crash recovery of pending in-memory writes would require a durable journal.

### D13. Let independent history retries finish — Implemented

During retry, an invalid record stays pending while independent writes continue. Speaker and translation updates wait for their own original. Lock, read-only and disk-full errors stop the retry. Session and chunk keys prevent duplicate messages across attempts.

## Chat, overlay and accessibility

### U1. Render only the message rows that are needed — P1 / L

Loaded chat pages retain their widgets. Compare a bounded widget window, Qt Widgets model/view with painted delegates (preferred), and QML ListView. Test selection, variable heights, context menus, keyboard input, RAM and p95 scrolling on 10,000 messages. [Qt model/view](https://doc.qt.io/qt-6/model-view-programming.html), [QML ListView](https://doc.qt.io/qt-6/qml-qtquick-listview.html)

### U2. Preserve the reader's position by message identity — P1 / M

Paging, refresh and display-mode changes preserve the visible row and pixel offset. Near-bottom readers follow new captions. Next test font changes and speaker renaming in long chats. Per-conversation anchors or unread markers could restore position after switching views.

### U3. Bound work per GUI update — P1 / M

Live results arrive in batches of 32. Visible rows take priority when recovering updates. Measure layout time with many loaded pages and bursts of hundreds of results. Compare a per-tick time budget, worker persistence and coalesced wake-ups.

### U4. Make the layout responsive before adding more controls — P1–P2 / M

Test clipping at laptop sizes, large fonts and 125/150/200% scaling. Keep the taller capture buttons. Compare collapsible advanced settings, a responsive drawer/toolbar and a full chat-first redesign after runtime validation.

### U5. Make processing states obvious and actionable — P1 / M

Bubbles show pending, failed and skipped translations. The history banner tracks unsaved work. Stop includes speaker-only work and preserves the Skip notice. Compare real estimates with elapsed time before adding issue badges, a task drawer or more inline actions.

### U6. Make overlay behavior robust across screens and games — P1–P2 / M

Overlay geometry is clamped to an available screen and Reset position works during click-through. Test monitor removal, mixed DPI, game focus and exclusive fullscreen. Adaptive text limits or a native overlay remain options.

### U7. Add accessibility and consistent visual rules — P2 / M

Add keyboard access to speaker actions, accessible names, focus order and shortcuts. Compare shared Qt styling, system high-contrast palettes and a future declarative UI. Test screen readers, text zoom, RTL text and keyboard-only use.

### U8. Add correction/export features with clear data semantics — Future / M–L

Future. Start with text/Markdown export. Version original text, speaker edits and retranslation decisions before adding manual correction. Use capture ranges and gaps for SRT/VTT export.

### U9. Reload only the changed caption ranges — Implemented A, B and C

Implemented A+B+C. Recovery groups up to 128 distinct changed message IDs. The overlay and visible rows refresh first, with offscreen updates applied as rows enter view. Overflow keeps the affected range and recovers new captions in batches of 32. Tests include sparse updates in 10,000 captions.

## Setup and dependencies

### C1. Make a fresh environment reproducible — P1 / M

Direct packages are pinned. Choose hashed transitive requirements or a uv lock, with a project-local Conda environment only if necessary. Prove a clean Windows/Python 3.12 install in a separate environment. [uv locking](https://docs.astral.sh/uv/concepts/projects/sync/)

### C2. Centralize model manifests and validation — P1 / M

Shared manifests check local model files and JSON metadata. Whisper requires its tokenizer, and preflight can verify recorded speaker hashes. Still needed are revisions, hashes and redistribution terms for speech/translation weights. A registry or signed bundles are later options.

### C3. Provide useful preflight and first-run guidance — P1 / M

The read-only preflight identifies missing required and optional assets. Complete manual acquisition/conversion instructions from verified revisions, then compare a first-run readiness screen and a resumable verified downloader on a clean Windows install.

### C4. Save validated settings before a crash loses them — P1 / M

Settings save after a 250 ms debounce and report QSettings errors. Invalid appearance fields fall back independently. A typed, versioned settings service or atomic JSON/TOML file could make upgrades clearer. Test abrupt exit after save.

### C5. Centralize paths and reduce unnecessary dependency coupling — P2 / M

Paths and optional imports span several modules. Compare a central path configuration, lazy loading of optional features and separately installable dependency groups. Preserve direct-file startup, environment overrides and offline behavior.

### C6. Packaging and upgrades remain a separate future stage — Future / L

Keep project-local setup until packaging resumes. Compare a one-folder Windows build with an installer or portable bundle. Test clean and offline launch, model distribution rights, upgrades, rollback and preservation of settings/history.

## Performance and diagnostics

### O1. Measure delay from speech to chat updates — Implemented

Live summaries report median, p95 and count for speech end → visible original, original → visible translation, wait before Whisper, save/read-back and save → chat. Samples are bounded. Offline replay measures pipeline delivery. Obtain real-device baselines.

### O2. Make CPU/RAM statistics easy to interpret — Implemented

Detailed metrics show machine-normalized CPU, working-set RAM, waiting jobs, sampled queue age and phase durations. Simple stats use core-equivalent CPU. Saved summaries include overload skips, cancellations, engine errors, unsupported translations and Unknown results. Measure 30-minute RAM and game frame time.

### O3. Prioritize captions when CPU work backs up — Implemented

At four live Whisper chunks waiting, the app sheds new speaker checks and defers eligible new translations. Accepted work can finish and a real late match still reaches its caption after skipped checks. Pause and Stop turn off live shedding. Measure FPS before considering hardware-aware scheduling.

### O4. Strengthen logs without storing private content — Startup and correlation implemented

Logging and native crash tracing start before Qt/model imports. Session, chunk, message and thread IDs connect events. Console logging survives an unavailable log path. Four files share about 8 MiB. Consider a queued writer or opt-in diagnostic bundle only if needed.

### O5. Make diagnostic tools portable and trustworthy — Replay and scoring implemented

Local file replay reports fixture hash, settings, delivery delays, backlog, drops and resources. A verified transcript enables word error scoring. VAD and speaker diagnostics share a bounded clip reader. Open work is a licensed bilingual reference set and repeatable comparisons.

## Tests and CI

### X1. Separate fast logic tests from native/model tests — P1 / M

Keep pull-request tests offline with isolated history and settings. Add unit/UI/native/model markers and adapter contract suites. O5 provides headless replay. Split the larger startup tests by responsibility and run model/hardware checks separately.

### X2. Make lifecycle and concurrency tests deterministic — P0–P1 / M

Event-controlled tests cover shutdown with a final audio frame, delayed speaker matches during writes and overload, stale callbacks and repeated Skip. Replace remaining timing-dependent polls with barriers, fake clocks or seeded state transitions as those paths change.

### X3. Test storage failures, schema checks and recovery — P1 / M

Temporary databases cover interrupted transactions, read-only/full writes, retries, duplicate replay, malformed restore schemas and damaged search data. Tests reopen a compatible v5 restore and preserve the source on failure. Physical power loss and low-disk restore remain open.

### X4. Build an accuracy and performance test set — P1 / M

Build a small licensed French/English reference set, supplemented by consented device samples or a larger public corpus. Separate tuning and evaluation clips. Score word errors, translation meaning, speaker false matches, diarization error, delay and memory.

### X5. Make CI repeatable and useful for merges — P1 / M

Windows/Python 3.12 CI runs on pull requests and manual dispatch with read-only permissions and a 30-minute timeout. Next options include caching and JUnit reports, separate fast/native jobs and opt-in model benchmarks. Required merge checks are repository settings. [GitHub security guidance](https://docs.github.com/en/actions/reference/security/secure-use)

### X6. Add static checks and remove only proven dead code — P2 / M

Use targeted linting, typing and coverage to confirm dead code. Start with local Ruff and adapter interfaces. Verify lifecycle guards, buffer ownership and compatibility entry points before removal. [Ruff](https://docs.astral.sh/ruff/)

## Documentation and release materials

### H1. Resolve stale or ambiguous project information — P1 / S

Keep setup in README, current behavior in PLAN, engineering options here and measured evidence in the metrics guide. Use the dated local diagram as a snapshot. A published diagram destination is still open.

### H2. Keep authored documentation available in a fresh clone — P1 / S–M

Git ignores the docs directory, including authored diagram sources and the Word guide. Choose tracked source plus release exports, or track compact generated assets with a rebuild check. Retain logo attribution and keep private history and model weights outside Git.

### H3. Use one source for design documents and diagrams — P2 / M

Use canonical Markdown and a diagram manifest, or a structured source with thin renderers. Move maintained generators out of caches, make rebuilding portable, add a main guard and visually check generated artifacts.

### H4. Record licensing, support limits and dependency provenance — P1–P2 / M

Choose a project licence and record software, model, conversion, sample and logo provenance separately. Compare a maintained attribution manifest, generated software bill of materials and release-time licence review before redistribution.

## Larger architecture alternatives

### Option 1 — Modular Python application, same UI and models

Keep PySide6 Widgets, the shared capture pipeline, local models and SQLite. Continue extracting controller, repository and presentation responsibilities where tests show a benefit. This is the lowest-cost path. Native crashes can still terminate the app.

### Option 2 — Supervised local worker processes

Move capture or inference behind versioned local IPC while retaining one Whisper worker. The UI can survive a worker crash. Start with one reproducible failure and one process boundary. Budget for Windows spawn, extra memory, bounded transfers, readiness and acknowledgement. Recreate an interrupted channel before restarting its worker. [Python multiprocessing](https://docs.python.org/3.12/library/multiprocessing.html)

### Option 3 — Streaming-first captions

Compare overlapping Whisper windows, a streaming bilingual recognizer and a small live model with final refinement. Use stable utterance IDs and replaceable previews. Persist and translate final text once. Benchmark first-text delay, duplicates, revisions, bilingual accuracy and CPU. [Official model listings](https://github.com/k2-fsa/sherpa-onnx)

### Option 4 — Qt Quick/QML frontend with the Python engine

Keep Python and SQLite. Prototype the conversation pane with QAbstractListModel and reusable QML delegates. Retest selection, context menus, overlays and mixed DPI before replacing other Widgets views. [Qt Quick ListView](https://doc.qt.io/qt-6/qml-qtquick-listview.html)

### Option 5 — Web-style UI with a strictly local backend

Prototype Tauri plus a local sidecar or a browser frontend with an explicitly started local engine. Prefer constrained IPC. For a loopback service, authenticate requests and restrict origins. Test WASAPI capture, offline startup, clipboard, overlay focus and packaging before adopting a second UI toolchain. [Tauri sidecars](https://v2.tauri.app/develop/sidecar/)

### Option 6 — Native Windows shell or native processing core

Compare a C# WPF/WinUI shell with a narrow C++/Rust capture or model adapter. Prototype one component first. Require a measurable improvement on the same input and preserve history compatibility and speaker approvals. [WPF overview](https://learn.microsoft.com/en-us/dotnet/desktop/wpf/overview/), [whisper.cpp](https://github.com/ggml-org/whisper.cpp)

### Option 7 — Local job ledger and replayable text events

Consider SQLite stage/status columns, a replayable event table, or a bounded durable outbox for finalized text. These can recover updates after a crash. Unfinished speech recognition requires source audio, which live history does not retain. Full event sourcing adds schema and compaction work.

### Option 8 — Separate live and offline processing modes

Saved-text translation already works offline. A future file-import mode could prioritize complete transcripts and diarization, with progress and cancellation. Reuse capture-independent adapters. Recording original audio requires explicit consent.

## Contracts for future architecture changes

| Boundary | Information to preserve |
| --- | --- |
| Capture → processing | Source and run identity, format, owned samples, sequence, capture time and gaps |
| Speech chunk → model | Session/job identity, immutable audio range and cancellation policy |
| Model → session service | One outcome per required stage, model identity, timing and result or failure |
| Session service → SQLite | Stable message and chunk IDs, capture and completion times, atomic original and updates |
| Storage → UI | Saved acknowledgement or visible unsaved state, changed message IDs and reader position |
| UI → controller | Typed lifecycle commands, a single owner and readiness/shutdown acknowledgements |

Capture callbacks must stay independent of model, database and UI delays. Keep buffers bounded, reject stale results, preserve one conversation through Pause/Resume and require explicit approval for cross-session voice matching.

## Remaining release checks

| Area | Acceptance check |
| --- | --- |
| Windows capture | Run each physical source for 30 minutes. Test USB, Bluetooth and HDMI, unplug/reconnect, output switching, denied permissions and sleep/resume. Capture a native trace if computer-audio Start crashes again. |
| Lifecycle | Test Pause/Resume, Stop, Close, Hide progress, Skip remaining and Translate later under backlog. Reopen the session and verify original text, order, late labels and pending translations. |
| Quality and gaming | Use labelled bilingual clips for automatic-language switching, translation, short turns and overlapping speakers. Compare game frame times with capture off and on. |
| History and UI | Verify low-disk restore, large-history reads/writes, scroll anchors, keyboard access, mixed DPI, overlay click-through and full-screen games. The proposed p95 control-feedback target is 100 ms. |
| Release | Verify clean installation and offline startup on Windows. Complete runtime validation before the chat redesign and packaging. |
