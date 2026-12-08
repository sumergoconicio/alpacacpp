# Clairvoyance-2b Decisions (`extensionalities/src/clairvoyance-2b-decisions/`)

Native C++17 readout library, CLI/JSON runner, and decisions-only HTTP server for the `clairvoyance-2b` detachable `A1` `r=4` `Q8_0` LoRA decision adapter over `sumergoconicio/Clairvoyance-2b` (or `LiquidAI/LFM3-VL-2B`).

All code, CMake targets, scripts, and tests stay inside `extensionalities/` with zero upstream `llama.cpp` edits.

## Architecture and Model Lineage

`clairvoyance-2b` uses **`A1` Pure-Slot LoRA** (`r = 4`, `lora_alpha = 8`, `use_rslora = False`, `effective_scale = 2.0`, `153` text-decoder linear projections, `4.12M` trainable parameters). Embeddings (`embed_tokens`), language head (`lm_head`), norms, vision tower (`vision_tower` + `multi_modal_projector`), and the grafted `LFM3-Omni-2B` audio encoder (`audio_encoder` + `mm.a.mlp`) remain frozen.

| Artifact | Identity / Revision | Spec |
| --- | --- | --- |
| Base language + vision backbone | `LiquidAI/LFM3-VL-2B` (`2c4698d322e04fd09df81e41d9a21dbe88b438ea`) | Bit-identical inside `sumergoconicio/Clairvoyance-2b` (`51bd1d6b`) |
| Serving GGUF + unified `mmproj` | `Clairvoyance-2b-Q8_0.gguf` + `mmproj-Clairvoyance-2b-q8_0.gguf` (or `LFM3-VL-2B-Q8_0.gguf` + `mmproj-LFM3-VL-2B-Q8_0.gguf`) | Vision (`lfm3vl`), video (`MTMD_VIDEO`), and 16 kHz audio (`lfm3a`) via `libmtmd` |
| Detachable decision LoRA | `adapter_q8_0.gguf` (`6,574,496` bytes, SHA-256 `a3eb5a47...cee44`) | `306` tensors: `153 Q8_0` (`lora_a`) + `153 F16` (`lora_b`), `general.architecture = lfm3` |
| Training release | `curated/typed-decisions-20k/v1` | `16,801` pass train rows, `360` pass validation rows (`val_pass_360`), Soft-CE loss, Brier checkpoint selection |

### Why `A1` `r=4` Won Preflight

During Phase 2 preflight (`12` GPU fits), `A1` Pure-Slot LoRA outperformed fixed-head `B1-fixed (K=52)` and `B1-dynamic` (`val20` Soft-CE `1.570 -> 0.829`, Brier `0.713 -> 0.436`, accuracy `45% -> 60%`). Singular-value rank analysis selected `r = 4` (`E(4) = 82.0%` weighted, `83.9%` median, stable rank `2.10`).

### Verified Metrics and Zero-Shot Multimodal Transfer

| Benchmark Cohort | Stock Base (`scale = 0.0`) | Adapted (`scale = 1.0`) | Default Calibration `T` |
| --- | --- | --- | --- |
| Text `val_pass_360` (`360` items) | `45.83%` acc, `0.7571` raw Brier (`0.5246` @ `T=5.1`) | **`72.22%` acc, `0.3063` raw Brier (`0.2968` @ `T=1.4`)** | `T_text = 1.4` |
| Vision & multi-frame zero-shot (`233` items) | `42.1%` acc, `0.910` raw Brier, `0.389` ECE | **`56.2%` acc (`+14.2 pp`), `0.569` raw Brier (`0.539` @ `T=1.76`), `0.095` ECE**, `153.5 ms` median | `T_vision = 1.75` |
| Audio zero-shot (`280` English + control decisions) | `48.9%` acc, `0.608` Brier, `0.178` ECE | **`63.6%` acc (`+14.6 pp`), `0.454` Brier (`0.450` @ `T=0.825`), `0.036` ECE @ `T=1.0`**, `104.3 ms` median | `T_audio = 1.0` |
| Stock restoration (`scale = 0.0` vs unloaded) | Baseline | **`0.0` max abs logit drift** | Exact restoration |

### Modality Scope and Known Limits (`v1`)

- **Strong zero-shot vision domains:** Science diagrams (`ai2d`: `86.7% -> 96.7%`), map yes/no (`mapqa`: `64.0% -> 92.0%`), 2-frame visual comparison (`50.0% -> 100.0%`, Brier `0.749 -> 0.066`), and `superclevr`.
- **Weak vision domains (defer to multimodal v2):** Fine spatial coordinate grounding (`rico-widget/grid7`, `mind2web/element`, `doclaynet/region`).
- **Audio projector limit (English-only):** `mmproj-lfm3-vl-2b-audioin-v1` / `mmproj-Clairvoyance-2b-q8_0.gguf` was aligned exclusively on English speech (`voxpopuli-en-speech-asr`). It transfers to English spoken-content and accent decisions (`3.0x` L2 accent separation on `has_accent`), but maps non-English speech onto the English manifold. Do not use `v1` for language identification.

## Readout Contract (`alpacacpp.clairvoyance-2b/v1`)

1. **Option slots:** `52` hard ceiling (`A-Z`, `a-z`; verified single-token IDs `41..66` and `73..98` on `LFM3-VL-2B` / `Clairvoyance-2b`). Requests with `< 2` or `> 52` options fail closed. Requests with `33..52` options succeed and set `advised_limit_exceeded: true` with a structured warning (`32` advised operating limit).
2. **Canonical prompt (`lfm3-vl-a1-v1`, thinking disabled):**
   - System: `You are a calibrated decision classifier. Read State, Question, and Options carefully. Select the single best option letter.`
   - User: `State:\n<media markers if any>{state}\n\nQuestion:\n{question}\n\nOptions:\nA) {opt_0}\nB) {opt_1}\n...\n\nReply with the single option letter.`
   - Assistant prefix: `<|im_start|>assistant\n<think></think>`
   - `noul` defaults to `A) yes` and `B) no` (`noul_p_true = p[0]`).
3. **Single-pass readout:** One forward prefill (`llama_process` for text, `mtmd_helper_eval_chunks` for image/audio/video), zero generated tokens, `double`-precision `softmax(z_i / T)` over the `K` option token IDs from `llama_get_logits_ith(ctx, -1)`.
4. **Modality-aware temperature selection:** Unless overridden per request, `clairvoyance-2b-decisions` selects `T_text = 1.4` for text, `T_vision = 1.75` for image/video/mixed media, and `T_audio = 1.0` for audio-only requests.

## Building

### CPU (both `upstream` and `bonsai` flavors)

```bash
cmake -S extensionalities -B extensionalities/build-smoke -G Ninja \
  -DALPACA_FLAVOR=upstream \
  -DCMAKE_BUILD_TYPE=Release \
  -DGGML_CUDA=OFF \
  -DBUILD_SHARED_LIBS=OFF

cmake --build extensionalities/build-smoke \
  --target clairvoyance-2b-decisions-test clairvoyance-2b-decisions \
  -j "$(nproc)"

./extensionalities/build-smoke/bin/clairvoyance-2b-decisions-test
```

### NVIDIA GB10 / CUDA (`sm_121a`)

```bash
cmake -S extensionalities -B extensionalities/build-clairvoyance-cuda -G Ninja \
  -DALPACA_FLAVOR=upstream \
  -DCMAKE_BUILD_TYPE=Release \
  -DGGML_CUDA=ON \
  -DGGML_CUDA_NO_VMM=ON \
  -DCMAKE_CUDA_ARCHITECTURES=121a \
  -DBUILD_SHARED_LIBS=OFF

cmake --build extensionalities/build-clairvoyance-cuda \
  --target clairvoyance-2b-decisions-test clairvoyance-2b-decisions \
  -j 12
```

## CLI, Verification, and HTTP Server Usage

### 1. Audit `52/52` option token IDs (zero GPU memory)

```bash
./extensionalities/build-clairvoyance-cuda/bin/clairvoyance-2b-decisions \
  -m /path/to/Clairvoyance-2b-Q8_0.gguf \
  --vocab-only-check
```

### 2. Single-shot text, image, audio, or video decision

```bash
./extensionalities/build-clairvoyance-cuda/bin/clairvoyance-2b-decisions \
  -m /path/to/Clairvoyance-2b-Q8_0.gguf \
  --mmproj /path/to/mmproj-Clairvoyance-2b-q8_0.gguf \
  --adapter /path/to/adapter_q8_0.gguf \
  --image /path/to/chart.png \
  --state "Inspect the chart." \
  --question "Is the trend increasing?" \
  --kind noul
```

Pass `--audio /path/to/clip.wav` for 16 kHz (auto-resampled) English audio decisions, or `--video /path/to/clip.mp4 --video-ffmpeg-dir /path/to/ffmpeg/bin` for video decisions.

### 3. Verify `scale = 0.0` stock restoration and hybrid `lfm3` prefix cache

```bash
./extensionalities/build-clairvoyance-cuda/bin/clairvoyance-2b-decisions \
  -m /path/to/Clairvoyance-2b-Q8_0.gguf \
  --adapter /path/to/adapter_q8_0.gguf \
  --state "Quarterly revenue grew 18%." \
  --question "Did revenue grow?" \
  --kind noul \
  --verify-restoration
```

Use `--verify-prefix-cache --input multi_question.json` to check whether hybrid `lfm3` ShortConv prefix caching matches fresh decoding (`<= 1e-4`; fresh per-question decode is the safe default, and `--prefix-cache` is opt-in).

### 4. Decisions-only HTTP server (`--serve`)

```bash
./extensionalities/build-clairvoyance-cuda/bin/clairvoyance-2b-decisions \
  -m /path/to/Clairvoyance-2b-Q8_0.gguf \
  --mmproj /path/to/mmproj-Clairvoyance-2b-q8_0.gguf \
  --adapter /path/to/adapter_q8_0.gguf \
  --cache-type-k q8_0 --cache-type-v q8_0 --flash-attn on \
  --ctx-size 32768 \
  --serve 127.0.0.1:4691
```

Exposed endpoints:
- `GET /health` and `GET /healthz`: reports adapter scale, modality capabilities (`vision`, `audio`, `video`, `audio_sample_rate`), calibrated temperatures, and `52/52` vocab check status.
- `GET /v1/models`: OpenAI-compatible model discovery entry.
- `POST /v1/decisions` and `POST /v1/systemone`: requires `Content-Type: application/json` (optional Bearer auth via `--api-key` or `CLAIRVOYANCE_API_KEY`); accepts native single-decision JSON or SemIf SystemOne multi-question payloads (`choice`, `noul`, `score`, up to `64` questions, `8` media attachments, and `48 MiB` decoded media; images `<= 8192px` / `16 MP`, audio `<= 180s`, videos `<= 2048px` / `4 MP`, `<= 120s`, explicit `nb_frames` in `1..7200`, sampled `1..64` frames) with inline `data:image/...;base64,...`, `data:audio/...;base64,...`, `data:video/...;base64,...`, or OpenAI `image_url` / `input_audio` / `video_url` content parts. Local filesystem paths are blocked in HTTP mode unless confined to `--allow-local-media-dir <dir>` (which also enforces the `48 MiB` file-size limit).

## Packaging and Auditing the GGUF Adapter

`--audit-only` runs with Python standard library only (no PyTorch). Full PEFT-to-GGUF conversion delegates to upstream `convert_lora_to_gguf.py` (which uses its upstream Python dependencies).

Convert a PEFT adapter and generate `clairvoyance_config.json` + `clairvoyance_manifest.json`:

```bash
python3 -B extensionalities/scripts/export_clairvoyance_2b_gguf.py \
  --adapter-dir /path/to/best_brier/peft \
  --base-dir /path/to/LiquidAI/LFM3-VL-2B \
  --base-gguf /path/to/Clairvoyance-2b-Q8_0.gguf \
  --output-dir /path/to/export
```

Or audit an already-exported `adapter_q8_0.gguf`:

```bash
python3 -B extensionalities/scripts/export_clairvoyance_2b_gguf.py \
  --audit-only \
  --adapter-gguf /path/to/adapter_q8_0.gguf \
  --output-dir /path/to/export
```
