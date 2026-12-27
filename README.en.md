# Loud Is All You Need

[中文](README.md) | English

**A universal local voice-input layer for AI coding.**

When coding with AI, voice input should make expressing requirements more natural rather than forcing you to constantly fix transcription mistakes. Built-in dictation varies wildly across coding agents, especially for mixed-language technical terms, API names, identifiers, and CLI flags—and switching agents means relearning another input workflow.

Loud separates speech recognition from the coding agent itself, serving as a **cross-agent input layer** on Linux/X11: share the same push-to-talk hotkey, vocabulary, and polish pipeline across terminals, IDEs, and browsers without any agent SDK, plugin, or API integration.

## Highlights

- **Built-in AI coding polish prompt (customizable in GUI).** Ships with an LLM polish prompt tailored for spoken AI coding requests: removes filler words, stutters, and fragmented pauses; disambiguates technical terms and self-corrections using surrounding context; strictly preserves filenames, paths, commands, ports, numbers, and negation constraints; and **keeps your original sentence order and structure** for easy verification. You can switch between built-in templates (`light` / `prompt`) or customize your own prompt directly in **Settings → AI Polish** (with a one-click button to load the built-in template as a starting point).
- **Preview before pasting.** Choose preview delivery in batch mode to paste once after polishing. While the Return hint is visible, press and release Return to insert the entire local draft without submitting it. Late model output is ignored. The next Return goes to the application. Esc cancels. This mode replaces both clipboard selections.
- **Instant paste-first with automatic late replacement.** In `batch` mode with `paste` delivery, Loud immediately inserts the local ASR transcript when you stop speaking and turns the floating bubble purple (*polishing…*). When polishing finishes, Loud replaces only the exact unchanged span reported by the original field via AT-SPI. It never sends Undo. If a paste is rejected, the span cannot be verified, or you change focus, type, or select other text, Loud copies the polished version for manual use.
- **Custom hotwords & continuous learning.** Manage project terms under **Settings → Personal Dictionary**. Local continuous learning (compatible with `attempted` records from `batch` mode) surfaces candidate terms for manual review. Optional audio collection and experimental LoRA training tools are also included.
- **Local-first by default.** Runs Qwen3-ASR `0.6B` / `1.7B` completely offline. New installs store neither audio nor long-term transcript history. External LLM polish is disabled by default and only sends text to an OpenAI-compatible endpoint you explicitly configure.
- **No agent lock-in.** Press `Ctrl+Alt` to start, press again to stop, or press `Esc` to cancel. Missing or failed audio segments are surfaced in the bubble/right-click retry menu rather than injecting placeholders into your input box.

## Quick Start

1. Install the GUI and ASR environments and prepare a local Qwen3-ASR HF-format model. See [docs/INSTALL.md](docs/INSTALL.md).
2. Run diagnostics (does not open the microphone, download weights, or allocate VRAM):
   ```bash
   ./dictation.sh --doctor --model "/path/to/Qwen3-ASR-1.7B"
   ```
3. Launch `./dictation.sh`, then right-click the floating bubble → **Settings → ASR Model** to select your local model directory and save.
4. Focus your target window and press `Ctrl+Alt` to start or stop dictation. You can also use voice commands if enabled. Click the pet to make it jump, click again for a wave and hearts, or drag to move it. Clicking the pet or bubble leaves recording unchanged.
5. **Right-click → Settings**:
   - **AI Polish**: pick the built-in AI coding polish template, task-prompt template, or **Custom Prompt** (edit directly in the GUI or load the built-in template to tweak).
   - **Shortcuts**: customize the record hotkey and 4 history-copy hotkeys.
   - **Personal Dictionary**: add project hotwords and literal correction rules.

Within 2 minutes after stopping, you can right-click the bubble to **re-transcribe the last full recording locally** (kept in RAM only, up to ~1 hour of post-key audio).

## Scope & Privacy

- **Platform**: Linux/X11 only (no Wayland/macOS/Windows input method). No TTS, voice cloning, or public cloud ASR service.
- **Privacy**: See [docs/PRIVACY.md](docs/PRIVACY.md) for pre-roll audio, optional remote polish, and clipboard handling details.
- **Hardware & Testing**: See [docs/TESTING.md](docs/TESTING.md) for CPU/CUDA/ROCm verification boundaries.

## Optional: Offline Review & Personal ASR Experiments

- **Offline pre-labeling**: New corpus samples store raw audio and raw ASR drafts (never live-polished text as ground truth). See [docs/INSTALL.md](docs/INSTALL.md) for optional local offline review tooling.
- **Experimental trainer**: [experimental/trainer](experimental/trainer/README.md) is a standalone Linux/CPU LoRA tool for training on explicitly consented, human-verified transcripts.

## License

Original application code is licensed under [MIT + No Capture 1.1](LICENSE) (`LicenseRef-MITNC-1.1`), a source-available license. Model weights and third-party dependencies carry their own licenses; see [THIRD_PARTY.md](THIRD_PARTY.md).
