# Live caption improvement metrics

Use the same French and English clips, device, model, and chunk settings for each before-and-after comparison. Run microphone and computer-audio trials separately. For a model comparison, change only the model. Record the app version or commit, the clip, the source, the settings, and whether the app was freshly launched or already running.

## What to measure

| Metric | What to record | Before | After |
| --- | --- | --- | --- |
| Time to visible original | Seconds from the end of a spoken phrase to its original caption appearing. Record the median and p95. | | |
| Time to visible translation | Seconds from the original appearing to the translation filling in under it. Record the median and p95. | | |
| Recognition backlog | Peak number of chunks waiting, age of the oldest queued chunk in seconds, and seconds to clear the queue after Stop. | | |
| Dropped audio | Seconds dropped from each audio queue per 10 minutes of capture. Record the capture queue and processed queue separately. | | |
| Timeline accuracy | Force a known gap, such as 2 seconds. Record the error in the saved gap duration and the error in the next caption’s start time in milliseconds. Count captions that combine speech across the gap. | | |
| Deferred translation recovery | After restart, record completed translations divided by eligible pending translations at the start of the run. Record total completion time, duplicate bubbles, and missing originals. | | |
| Capture controls | Seconds from clicking Start or Resume to listening, and from clicking Stop until capture is ready to start again. Record attempts and how many required restarting the app. | | |
| Device refresh | Seconds to refresh and seconds from unplugging to detection. Record correct selections kept out of refreshes where the selected device stayed connected. Count wrong-device selections. | | |
| Resource use | Average app CPU, peak RAM in MiB, and RAM growth over 30 minutes. For games, compare 1% low FPS with capture off and on. Use the same CPU readout and game scene for each run. | | |
| Caption accuracy | Count substitutions, missing words, and extra words against a reference transcript. Divide the total by the number of reference words for word error rate. Record French and English separately when comparing Whisper `small` and `base`. | | |

The median is the middle result. The p95 is the time within which 95% of results finish. Record the sample count alongside both values.

## Recorded baseline

The 1 December 2026 computer-audio run used a 10-second chunk limit. It processed 115 seconds of audio.

| Measurement | Recorded value |
| --- | --- |
| Whisper processing time | 113.182 s across 17 original captions, averaging **6.7 s** each |
| Translation processing time | 3.893 s across 13 live translations, averaging **0.30 s** each |
| Capture queue audio dropped | **0.000 s** |
| Processed queue audio dropped | **0.000 s** |

The timing summaries measure model processing. The first end-to-end baseline to collect is the time from the end of a spoken phrase to the visible original. [Application log](logs/application.log)

The 30 October computer-audio run processed 67 chunks. It produced 65 English-to-French translations, one overload skip and one user skip, with zero translation failures or audio-queue drops. The speaker worker returned 63 labels and four Unknown results. Average process CPU was about 331%, final memory was 372 MiB and process peak was about 1.50 GiB. Speaker accuracy requires reference labels.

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
