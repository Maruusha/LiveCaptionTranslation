# Local speaker models

Live speaker labels are optional. The app runs **TitaNet small** through sherpa-onnx on one CPU thread and compares one voice embedding per speech chunk. Short or unclear speech can remain Unknown. When Whisper has four live chunks waiting, the app can skip new speaker checks. A previously submitted check can still update its original caption.

The separate offline diagnostic uses **pyannote segmentation and TitaNet** to estimate who spoke when. It defaults to two CPU threads and accepts local clips up to 30 minutes. Use the evaluation sample below or pass an audio path.

```powershell
.\.venv\Scripts\python.exe -m app.diagnostics.speaker_evaluation
```

## Files under `models/speakers/`

| File | Used for | SHA-256 |
| --- | --- | --- |
| [nemo_en_titanet_small.onnx](https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models/nemo_en_titanet_small.onnx) | Live and offline embeddings | `ad4a1802485d8b34c722d2a9d04249662f2ece5d28a7a039063ca22f515a789e` |
| [sherpa-onnx-pyannote-segmentation-3-0/model.int8.onnx](https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-segmentation-models/sherpa-onnx-pyannote-segmentation-3-0.tar.bz2) | Offline segmentation, extracted from the linked archive | `d582f4b4c6b48205de7e0643c57df0df5615a3c176189be3fc461e9d18827b5d` |
| `evaluation/1-two-speakers-en.wav` | Default sherpa-onnx diagnostic sample | `f1c877dc01595e28be7147bf2fe38e5268147a868bf3fdb5c37b97f5940e21f3` |

From the project root, run `.\.venv\Scripts\python.exe -m app.diagnostics.preflight --verify-checksums` to check the two model files. The sample hash applies to the WAV itself. [Model manifest](../core/model_assets.py)
