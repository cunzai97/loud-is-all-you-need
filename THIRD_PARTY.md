# Runtime dependencies and model weights
This source distribution contains the desktop dictation application. It does **not** redistribute model weights, training recordings, binary GPU runtimes, pretrained adapters, shell environments, a vendored SDK, production configurations or a prebuilt application.

Runtime components are installed separately: GTK 3 / PyGObject, Cairo / pycairo, X11 and XTest, PulseAudio utilities (or PipeWire's PulseAudio compatibility), WebRTC VAD via webrtcvad-wheels, NumPy, python-soundfile/libsndfile, PyTorch, Transformers, Accelerate, FastAPI and Uvicorn. Their own licenses apply; consult each distribution's license when redistributing binaries.

Supported model family: [Qwen3-ASR](https://github.com/QwenLM/Qwen3-ASR). Users supply their own compatible Hugging Face format weights and tokenizer; no model download runs at startup. This project's source license does not relicense weights, dependency code, personal speech or generated transcripts. Read the model card/license for the exact checkpoint you obtain.

Tips and prompts are part of this project's code. There are no bundled voice samples, media clips, SDK libraries or third-party notification sounds.

Optional tests use pytest, HTTPX, virtual X11 or GTK Broadway, and a synthetic FFmpeg/libflite phrase. The optional offline candidate tool expects a separately obtained, user-managed native llama-server and its own locally supplied model. None of these binaries or model assets are bundled.
