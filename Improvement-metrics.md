# Live caption improvement metrics

Use the same French and English clips, device, model, and chunk settings for each before-and-after comparison. Run microphone and computer-audio trials separately. For a model comparison, change only the model. Record the app version or commit, the clip, the source, the settings, and whether the app was freshly launched or already running.

## Repeat a local replay

Run the existing local models against an audio file at playback speed. Use the same input and settings for each comparison. The report measures delivery from the pipeline. The app’s performance window separately measures when each live chat bubble is updated.

```powershell
.\.venv\Scripts\python.exe -m app.diagnostics.replay .cache/test-audio/silero-en.wav --seconds 20 --language en --chunk-seconds 5
```

Add `--output` with a new JSON filename to retain the result. Add `--reference` with a verified UTF-8 transcript of the exact selected audio to score word errors. Supply `--source-label` and `--license` when known. The replay runner does not open a history database or write transcript text to its report.

A 12-second smoke replay in English mode with 5-second chunks and four Whisper threads produced 3 originals and 3 translations with zero dropped audio. Median pipeline delivery was **7.69 s** from chunk end to original and **0.20 s** from original to translation. This was one run without a reference transcript.

| Metric | Evidence available | Remaining comparison |
| --- | --- | --- |
| Time to visible original | The 20-second offscreen UI run measured speech end to chat update. The 12-second command-line run measured delivery to the callback. | Repeat on physical microphone and computer audio with French and English clips. Record median, p95 and sample count. |
| Time to visible translation | The offscreen UI run measured the interval between bubble updates. The command-line run measured the interval between callbacks. | Repeat on both physical sources, including when a translation waits in the queue. |
| Recognition backlog | The short replay measured peak waiting chunks, oldest waiting age and time to finish Stop. | Repeat under sustained overload and measure how long older deferred chunks take to finish. |
| Dropped audio | The 9 December Automatic run processed 573.7 seconds with **0.000 s** dropped by either audio queue. | Compare each queue separately per 10 minutes, including under overload. |
| Timeline accuracy | A controlled 2-second gap test stores the correct duration and starts the next caption at the gap end. | Induce a dropped block during real capture and measure gap error, next-caption timestamp error and any captions that cross the gap. |
| Deferred translation recovery | Reopened an isolated on-disk database and finished **3 of 3** translations with the real models in **1.48 s**. Original messages and bubble IDs were preserved. | Repeat with a larger saved backlog and a forced failure followed by retry. |
| Capture controls | Replay Start and Stop were timed. The 9 December Automatic run paused, resumed, and later stopped cleanly from Pause in **11.30 s**. | Time Start, Resume and Stop across repeated physical device trials. Record failures that require restarting the app. |
| Device refresh | Three refreshes per source retained the selection every time. A real headphone disconnect ended capture and restarting worked after reconnect. | Time unplug detection and test a change of default device while recording. |
| Resource use | Short offscreen replays measured normalized app CPU and peak sampled RAM. | Measure RAM growth over 30 minutes and compare 1% low FPS in the same game scene with capture off and on. |
| Caption accuracy | Existing recordings establish throughput and failure counts. | Use verified French and English transcripts. Count substitutions, deletions and insertions, then divide by the reference word count for word error rate. |

The median is the middle result. The p95 is the time within which 95% of results finish. Record the sample count alongside both values.

## Recorded baseline

The 1 December 2026 computer-audio run used a 10-second chunk limit. It processed 115 seconds of audio.

| Measurement | Recorded value |
| --- | --- |
| Whisper processing time | 113.182 s across 17 original captions, averaging **6.7 s** each |
| Translation processing time | 3.893 s across 13 live translations, averaging **0.30 s** each |
| Capture queue audio dropped | **0.000 s** |
| Processed queue audio dropped | **0.000 s** |

These historical timings measure model processing. The 20-second offscreen run below measured chat updates.

The 30 October computer-audio run processed 67 chunks. It produced 65 English-to-French translations, one overload skip and one user skip, with zero translation failures or audio-queue drops. The speaker worker returned 63 labels and four Unknown results. Average process CPU was about 331%, final memory was 372 MiB and process peak was about 1.50 GiB. Speaker accuracy requires reference labels.

## 10 December controlled measurements

App version 0.1.0 replayed the first 20 seconds of `silero-en.wav` through the live pipeline at playback speed. It used Whisper small, English mode, a 5-second chunk limit and speaker detection off. The diagnostic windows were closed and chat updates were observed offscreen. With six samples, the reported p95 is the slowest observed result.

| Measurement | Result |
| --- | --- |
| Chunk end to original in chat | **7.49 s median**, **9.46 s p95**, 6 captions |
| Original in chat to its translation | **0.07 s median**, **2.80 s p95**, 6 translations |
| Recognition backlog | Peak **2 waiting**, oldest waiting chunk age **6.09 s** |
| Start to listening / Stop to ready | **4.05 s / 9.77 s**, one attempt |
| Dropped audio | **0.000 s** at capture and **0.000 s** after audio processing |
| Resource use | **27.86%** average app CPU across logical CPUs, **862.6 MiB** peak sampled RAM |

| Separate check | Result |
| --- | --- |
| Saved translation after reopening SQLite | **3/3** completed across English ↔ French in **1.48 s**, 0 duplicate bubbles, 0 missing originals |
| Stable microphone refresh | **46 ms** median, selection kept **3/3** times |
| Stable computer-output refresh | **15 ms** median, selection kept **3/3** times |
| Controlled timeline gap | Saved a 2.000-second gap and placed the next caption at its end, with **0 ms** error for both values in the injected test |

## Filtered history search

This local comparison used an in-memory SQLite database with 300 conversations and 10 captions each. The median of 31 repetitions covers the database calls and Python result objects. Qt rendering and disk access are outside the measurement.

| Search | Load all summaries plus filtered results | Load filtered results and check availability when empty |
| --- | ---: | ---: |
| One matching conversation | 3.49 ms | 1.00 ms |
| No matching conversation | 2.13 ms | 0.18 ms |

## Diagnostic windows

The same 20-second English test clip was fed into the live pipeline offscreen with 5-second chunks and speaker detection disabled. Each condition ran once, with the windows closed first. App CPU is normalized across logical CPUs. Delay measures the median from chunk end to caption in the chat.

| Diagnostic windows | Average app CPU | Median caption delay | Captions | Audio dropped |
| --- | ---: | ---: | ---: | ---: |
| Closed | 27.11% | 5.75 s | 6 | 0.000 s |
| Both open | 26.02% | 4.77 s | 6 | 0.000 s |

## Whisper CPU settings

The first 20 seconds of `silero-en.wav` were replayed once per setting, in order from 1 to 4 threads. Each run used one Whisper small worker, English mode, a 5-second chunk limit, speaker detection off, and diagnostic windows closed. App CPU is normalized across logical CPUs and includes startup and queue drain. Each run produced six captions with zero dropped audio.

| Whisper CPU threads | Average app CPU | Caption delay median / p95 | Peak waiting chunks | Stop to ready |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 8.89% | 27.75 s / 53.98 s | 4 | 54.27 s |
| 2 | 17.07% | 19.70 s / 36.48 s | 3 | 36.78 s |
| 4 | 31.17% | 13.82 s / 25.17 s | 3 | 25.42 s |

The app currently uses four threads while the setting is paused. These short tests measure caption delay and CPU cost. FPS and frame-time effects still need a comparison in the same game scene.

## Code review measurements, 10 December 2026

These local measurements isolate individual operations. End-to-end caption delay and gaming FPS require separate runs.

| Operation | Before | After | Measurement |
| --- | ---: | ---: | --- |
| Refresh metrics with no new timing samples | 132.68 µs | 11.12 µs | Median of five batches of 1,000 updates with 512 observations in each of five timing categories |
| Compare a 300-word transcript with a 300-word reference | 97.67 ms | 26.90 ms | Median of five batches of three calls on identical seeded word sequences |
| Split continuous speech at the 30-second cap | 5.61 MiB | 3.79 MiB | Peak traced allocation during one synthetic VAD run per version, with the input already queued and model inference stubbed |

The 12-second English model replay after the cleanup delivered three originals and three translations, with zero dropped audio and zero failed jobs. Median delivery was 11.72 s for the original and another 0.33 s for the translation. The earlier smoke run was faster (7.69 s and 0.20 s). One run per version is insufficient to attribute that difference to the changes.
