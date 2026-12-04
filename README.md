# PromptToVideo

One text prompt in, one finished video out: **script → images → voiceover → music → subtitles**, rendered with FFmpeg.

Built for low-spec machines: **< 16 GB RAM, a 4 GB GTX GPU, or CPU-only**.
No Docker, no Electron, no MoviePy, no build step. One sequential pipeline, one heavy model in memory at a time.

```
prompt + duration  ->  LLM script (JSON)  ->  image per scene  ->  TTS per scene
                   ->  mood-matched music ->  FFmpeg clips + crossfades + burned subs -> final.mp4
```

---

## 1. Quick start

### Windows

```bat
run.bat
```

### Linux / macOS

```bash
chmod +x run.sh
./run.sh
```

The script creates `.venv`, installs the small base requirements, copies `.env.example` to `.env`, and starts the server at <http://127.0.0.1:8000>.

**FFmpeg is required for rendering.** The app detects it on startup and shows the install command if it is missing.

| OS | Install FFmpeg |
|----|----------------|
| Windows | `winget install Gyan.FFmpeg` (reopen the terminal) |
| Ubuntu/Debian | `sudo apt install ffmpeg` |
| Fedora | `sudo dnf install ffmpeg` |
| macOS | `brew install ffmpeg` |

Portable builds also work: drop `ffmpeg.exe` / `ffprobe.exe` (or the Linux/macOS binaries) into a `bin/` folder next to `run.py` and they are picked up automatically without touching your PATH. That is why `bin/` is git-ignored.

### Manual install

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate      Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
python run.py
```

Base install is deliberately small: `fastapi`, `uvicorn`, `psutil`, `pillow`, `edge-tts`. No torch.

---

## 2. Get a free Gemini key (recommended)

1. Open <https://aistudio.google.com/app/apikey> and create a free API key.
2. Either paste it in **Settings → API keys → Gemini API key**, or put it in `.env`:

```
GEMINI_API_KEY=your_key_here
```

Gemini handles the script and (by default) the scene images. Without it the app falls back to Ollama/stock/placeholder, so a video still completes.

You can also make videos **entirely offline**:

- **Script:** Ollama (local, free)
- **Images:** stock APIs (needs a free key) or local Stable Diffusion or placeholder cards
- **Voice:** Piper
- **Music:** a local `music/` folder

---

## 3. Ollama (local LLM fallback)

```bash
# install: https://ollama.com
ollama pull llama3.2:3b      # LOW profile default (~2 GB download)
```

Small models only on LOW: `llama3.2:3b`, `qwen2.5:3b`, `gemma2:2b`, `phi3.5-mini` (Q4).
A 7B Q4 model is only suggested for the MEDIUM profile and carries a warning.

Set the URL/model in **Settings → Providers**. The app sends `keep_alive: 0`, so Ollama unloads the model immediately after the call.

> GPU note: Ollama will try to use the GPU. With 4 GB VRAM keep a 3B model loaded only during the script stage - the pipeline never holds it together with an image model.

---

## 4. Optional: local image generation (torch + diffusers)

Skip this if Gemini or stock images are enough. Base install stays tiny.

```bash
# 1) CUDA-enabled PyTorch (NVIDIA). For CPU-only, use the /whl/cpu index instead.
pip install torch --index-url https://download.pytorch.org/whl/cu121

# 2) The local-model extra
pip install -r requirements-local.txt
```

Then in **Settings → Images**:

- `sd_model`: `sd-turbo` (default, 1-4 steps) or `sd15`
- `image_priority`: include `local_sd`

Low-VRAM behaviour (automatic):

- SD-Turbo or SD 1.5 fp16, **never SDXL**
- 512x288 (16:9), 288x512 (9:16), 512x512 (1:1)
- attention slicing, VAE tiling/slicing, xformers when importable
- sequential/model CPU offload when VRAM < 4 GB
- final 720p upscale happens in FFmpeg (Lanczos), not in the diffusion model
- **GTX 16xx black-image bug:** output is checked for near-black pixels; on failure it retries in fp32, then falls through to the next provider
- model is deleted + `gc.collect()` + `torch.cuda.empty_cache()` after every image

Alternative lowest-memory backend: run `stable-diffusion.cpp` (GGUF) behind its HTTP server and set **Images → ComfyUI / A1111 URL**. `sd_local` is a Python adapter; you are not forced to use it.

If you already run **Automatic1111** (`--api`) or **ComfyUI**, point Settings at it and add `http_api` to the image priority. The app never starts or installs those.

---

## 5. Hardware profiles

Detected at startup (`psutil` for RAM, `nvidia-smi`/`pynvml` for GPU and free VRAM):

| Profile | Condition | Behaviour |
|---------|-----------|-----------|
| **LOW** | no GPU, or ≤ 5.5 GB VRAM | 3B LLM, SD-Turbo 512px, CPU offload, placeholder-friendly, 3-scene batches |
| **MEDIUM** | > 5.5 GB VRAM | 5-scene batches, optional MusicGen |

Override any time in **Settings → Hardware → Profile override**.
Live RAM/VRAM meters are in the header (polled from `/api/system`).

---

## 6. Pipeline (strictly sequential)

1. **Script** - LLM writes an outline, then scenes in small batches (3 on LOW, 5 on MEDIUM) to keep JSON valid. Strict schema:

   ```json
   {
     "title": "…", "mood": "…", "music_style": "…", "keywords": ["…"],
     "scenes": [
       { "id": 1, "narration": "…", "image_prompt": "…", "keywords": ["…"], "duration_sec": 4.2 }
     ]
   }
   ```

   Scene count scales with duration: 10 s ≈ 3, 30 s ≈ 7, 1 min ≈ 12, longer ≈ one scene per 5.5 s. Total duration must land within ±10% or it is scaled automatically and the repair is logged.
2. **Keywords** - global + per-scene (tags, SEO, stock search, music matching).
3. **Images** - one per scene, written to disk immediately, cropped to the target aspect.
4. **Voiceover** - per scene, real audio length measured with `ffprobe`; scene durations grow to fit the narration.
5. **Music** - mood-matched local track, looped/trimmed to the exact timeline, ducked under the voice with `sidechaincompress`.
6. **Assembly** - per-scene Ken Burns clip → xfade chain (or concat demuxer for very long videos) → audio mix → burned subtitles.
7. **Output** - `final.mp4` plus `script.json`, `keywords.txt`, `subtitles.srt`, `metadata.json` and the images folder.

Everything is resumable: script, images, audio and clips are reused if they already exist. Restart the app after a crash and press **Resume**.

### Provider order (all editable in Settings)

| Stage | Default order |
|-------|---------------|
| LLM | `gemini` → `ollama` → `huggingface` → `local` (transformers) |
| Images | `gemini_image` → `stock` (Pexels/Pixabay) → `local_sd` → `http_api` → `placeholder` → *(optional `browser_session`)* |
| TTS | `edge` (default) → `piper` (offline) → silence |
| Music | local `/music` folder → optional MusicGen (off) → none |

Any quota/429/network failure falls through to the next provider with a UI toast ("Switched to Ollama") and a log line. Provider calls use exponential backoff for transient errors; auth/quota errors move on immediately.

---

## 7. Music folder

Drop royalty-free tracks into `music/` with descriptive names (`calm-piano-ambient.mp3`) or add `music/index.json`. See [`music/README.md`](music/README.md).

Zero GPU cost, looped with `-stream_loop` and faded. MusicGen-small is optional, off by default, and only runs on MEDIUM with enough free VRAM.

---

## 8. Rendering

- Detects `h264_nvenc` **and** verifies it actually works with a one-frame test; otherwise `libx264` with `-preset veryfast -crf 20`.
- 720p (1280x720) @ 24 fps by default, 1080p optional, 16:9 / 9:16 / 1:1.
- Each scene renders to its own clip on disk → RAM stays flat even for 5+ minute videos.
- Crossfades via `xfade`; above 40 clips it falls back to the concat demuxer to avoid a giant filter graph.
- Subtitles are generated from the real (post-TTS) timings as SRT and burned in via libass. If libass is unavailable or burning fails, the SRT is kept next to the MP4 and the render still succeeds.

---

## 9. UI

- **Create** - prompt, duration chips (10 s / 30 s / 1 min / custom up to 15 min), aspect, language, voice, style, music on/off, profile, auto-run.
- **Review** (toggle with auto-run) - editable narration, image prompt, duration; per-scene image regeneration; reorder; delete; then render.
- **Progress** - stage indicators, live provider, RAM/VRAM meters, streaming log via SSE, cancel.
- **Result** - inline player, MP4 download, `script.json`, SRT, all-assets ZIP, copy keywords, stock-photo attributions.
- **History** - thumbnail, status, re-render, duplicate, delete.
- **Settings** - priority lists, API keys, models, Ollama URL, HF token, SD settings, TTS, resolution/FPS/transition, profile override, connection tests.

Keys live in `data/prompttovideo.db` (local SQLite). They are masked in the API responses and never written to logs.

---

## 10. Project layout

```
projects/{id}/
  state.json       # resumable job state
  script.json      # final script (durations updated to match the voice)
  keywords.txt
  subtitles.srt
  metadata.json    # providers, render settings, image/stock attributions
  images/01.png …  # + 01.json sidecars
  audio/01.mp3 …   # + duration sidecars
  clips/01.mp4 …
  voice.m4a
  music.wav
  final_audio.m4a
  final.mp4
```

---

## 11. Project structure

```
app/
  main.py             FastAPI routes, SSE, file/range serving
  pipeline.py         job queue, single worker, stages, resume, events
  planning.py         duration planning, timeline, SRT (pure, tested)
  scriptgen.py        outline + batched scene generation, JSON repair
  llm.py              Gemini, Ollama, HF router, local transformers
  images.py           Gemini image, stock, placeholder, chain
  sd_local.py         low-VRAM SD-Turbo / SD 1.5, fp32 black-image fallback
  http_image.py       Automatic1111 / ComfyUI adapters
  browser_provider.py EXPERIMENTAL logged-in browser provider (off)
  browser_selectors.py  all fragile selectors in one file
  tts.py              edge-tts, Piper, silence fallback
  music.py            local mood matching, looping, optional MusicGen
  render.py           FFmpeg clips, xfade, audio mix, subtitle burn
  hardware.py         RAM/GPU/VRAM detection, profiles, memory release
  providers.py        testable fallback chain with backoff
  config.py           paths, defaults, SQLite settings
  utils.py            .env, JSON repair, FFmpeg probe, black-image check
  static/             index.html, styles.css, app.js
tests/                planning, fallback chain, black-image detection, script
```

---

## 12. Tests

```bash
.venv/Scripts/python -m pytest -q      # Windows
.venv/bin/python -m pytest -q          # Linux/macOS
```

Covers duration planning/repair, crossfade timeline math, SRT output, the provider fallback chain (retries, switching, total failure) and black-image detection.

---

## 13. Experimental browser-session provider

**Off by default and not in the default priority list.**

A Playwright persistent profile lets you log in to an image site manually once; the provider then types the prompt, waits for the result and saves the image. Fragile, selectors change, and automated use may violate the service's terms - check them yourself. No passwords are stored.

To try it: `pip install playwright && playwright install chromium`, fill in `app/browser_selectors.py`, then enable **Settings → Images → experimental browser provider** and add `browser_session` to the image priority list.

---

## 14. Known limitations

- Voiceover requires internet (edge-tts) unless Piper is configured; if neither works, silent audio is used and the log says so.
- With no Gemini key, no stock key and no local models, images are gradient placeholder cards (the video still completes).
- Narration length wins over the requested duration; the final length is reported in the log when the difference exceeds 10%.
- Subtitle burning needs an FFmpeg build with libass (the standard Windows/macOS builds and distro packages include it).
- MusicGen-small is experimental and slow on CPU.
