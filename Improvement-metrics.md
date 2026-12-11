# Live caption measurements

## Reliability checks · 10 December 2026

These checks used temporary databases and simulated audio in the project’s Windows environment. The full automated suite passed **269 tests**. The outcomes below measure what happened to the data.

| Scenario | Observed result |
| --- | --- |
| Pause/Stop as the final frame arrives | In the shutdown regression, the 1,024-sample input was consumed. The processing worker counted one frame, the VAD worker processed two windows in its separate case, and each input queue ended empty. |
| Continuous speech ending just after the five-second cap | All **80,100 samples** survived in order as chunks of 80,000 and 100. No speech event was filtered. |
| A late speaker result during Whisper backlog | **1** submitted speaker job still updated its original caption after **32** later speaker checks were skipped. |
| Damaged SQLite backup | Restore rejected all **5** tested schema defects before publication: missing table, required column, optional-table column, search trigger and unique index. A compatible v5 backup missing both optional tables reopened successfully. |

## Comparing runs

Use the same clip, language, device, model, chunk limit and cold/warm starting state. Change one setting per comparison. Record the app version or commit, hardware, sample count, median and p95. Measure microphone and computer audio separately. A p95 of 9 s means 95% of observed delays were 9 s or less.

Replay a local file at playback speed from the project root. Substitute your own file if the example clip is unavailable.

```powershell
.\.venv\Scripts\python.exe -m app.diagnostics.replay .cache/test-audio/silero-en.wav --seconds 20 --language en --chunk-seconds 5
```

Use `--output` with a new JSON filename. Use `--reference` with a verified UTF-8 transcript of the selected excerpt for word error rate (substitutions + deletions + insertions, divided by reference words). Optional `--source-label` and `--license` record fixture provenance. Replay measures when the pipeline delivers results. The live performance window measures when the app updates the chat bubble. Neither measures the instant pixels reach a physical display.

## Caption and translation baselines

| Run | Input and conditions | Result |
| --- | --- | --- |
| 30 Oct · computer audio | 67 chunks | 65 EN→FR translations, 1 overload skip, 1 user skip, zero translation failures and zero audio-queue drops. Speaker worker returned 63 labels and 4 Unknown. Average core-equivalent CPU ≈331%, final memory 372 MiB, process peak ≈1.50 GiB. Speaker accuracy was unscored. |
| 1 Dec · computer audio | 115 s of audio, 10 s chunk cap | Whisper took 113.182 s across 17 originals (**6.7 s each**). Translation took 3.893 s across 13 live translations (**0.30 s each**). Both audio queues dropped 0.000 s. These are model processing times. |
| 9 Dec · Automatic | 573.7 s processed | Both audio queues dropped 0.000 s. Pause and Resume succeeded. Stop from Pause took 11.30 s. |
| 10 Dec · offscreen UI | App 0.1.0, first 20 s of `silero-en.wav`, English, 5 s chunks, speakers off, diagnostic windows closed | 6 originals and 6 translations. Speech end → original bubble **7.49 s median / 9.46 s p95**. Original → translation update **0.07 s / 2.80 s**. With six samples, p95 is the slowest observation. |
| Same offscreen run | One Start and Stop | Start → listening **4.05 s**. Stop → ready **9.77 s**. Peak 2 waiting chunks, oldest sampled wait 6.09 s, zero audio drops, average machine-normalized CPU 27.86%, peak sampled RAM 862.6 MiB. |
| 10 Dec · command-line replay | Two separate 12 s English smoke runs, 5 s chunks, four Whisper threads | Each delivered 3 originals and 3 translations with zero audio drops. Median speech end → original was **7.69 s** and **11.72 s**. Original → translation was **0.20 s** and **0.33 s**. Single runs without reference text cannot establish a speed or accuracy change. |

## CPU and UI comparisons

Each thread setting ran once on the same first 20 s of English audio, in order from one to four threads. Each produced six captions with zero dropped audio. CPU is the app’s share of total logical-CPU capacity, including startup and drain. The desktop app uses one Whisper worker with **four threads**.

| Whisper threads | Average app CPU | Caption delay median / p95 | Peak waiting | Stop → ready |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 8.89% | 27.75 s / 53.98 s | 4 | 54.27 s |
| 2 | 17.07% | 19.70 s / 36.48 s | 3 | 36.78 s |
| 4 | 31.17% | 13.82 s / 25.17 s | 3 | 25.42 s |

In a separate offscreen comparison, closed diagnostic windows gave **27.11% CPU / 5.75 s median caption delay**. With both windows open, the result was **26.02% / 4.77 s**. Each condition ran once, closed first, with six captions and zero drops. Game FPS was unmeasured.

## Storage, audio and diagnostic measurements

| Check | Result and conditions |
| --- | --- |
| Deferred translation | After reopening a temporary SQLite database, **3/3** saved translations finished across both directions in **1.48 s**, with zero duplicate bubbles or missing originals. |
| Device refresh | Microphone median **46 ms**, computer output **15 ms**. Selection held on **3/3** attempts per source. A separate headphone disconnect stopped capture and allowed restart after reconnect. |
| Timeline gap | An injected **2.000 s** gap had **0 ms** duration error and **0 ms** error at the next caption start. |
| Filtered search | In-memory SQLite, 300 conversations × 10 captions, median of 31 repetitions. Fetching only filtered results reduced one-match time from **3.49 to 1.00 ms** and no-match time from **2.13 to 0.18 ms**. Excludes Qt rendering and disk access. |
| SQLite synchronization | Five alternating trials per mode, 200 original/translation commit pairs each, temporary WAL databases while the offscreen suite ran. Windows 11 build 26300, Python 3.12.13, SQLite 3.51.2. NORMAL **0.193 ms median / 0.404 ms p95**. FULL **1.128 / 2.063 ms**. The app uses NORMAL. |
| Metrics refresh | Median **132.68 → 11.12 µs** when timing samples were unchanged. Five batches of 1,000 updates with 512 observations in each of five categories. |
| Transcript scoring | Median **97.67 → 26.90 ms** for identical seeded 300-word sequences, five batches of three calls. |
| VAD allocation | Peak traced allocation **5.61 → 3.79 MiB** during a 30 s forced split. One synthetic run per version with prequeued input and stubbed model inference. |

## Measurements still needed

- **Latency and accuracy.** On the same labelled French and English clips, record speech end → visible original, original → visible translation, word error rate, translation meaning errors, and speaker false accepts/rejects. Compare French and Automatic on identical French audio.
- **Sustained capture.** Run each physical source for 30 minutes. Record oldest queued audio, backfill time, drops per 10 minutes, timeline gap error, RAM growth and Start/Resume/Stop times. Repeat disconnect/reconnect and output switching.
- **Game impact.** Compare capture off and on in the same scene. Record frame times and 1% low FPS alongside caption delay and backlog.
- **Recovery and scale.** Reopen a larger pending translation backlog, inject a retryable failure, and verify message IDs and order. Measure high-volume history browsing, backup and restore, including low disk space.
