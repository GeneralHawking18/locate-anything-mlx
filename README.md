# LocateAnything-3B MLX UI

A full-stack web app that runs the **LocateAnything-3B** vision-language grounding model natively on Apple Silicon with [MLX](https://github.com/ml-explore/mlx). Give it an image and a text prompt, and it draws bounding boxes around the objects you asked for.

- **Backend:** FastAPI + [`mlx-vlm`](https://github.com/Blaizzy/mlx-vlm), running on the Mac's Metal GPU (unified memory)
- **Frontend:** React + Vite single-page UI (dark, glassmorphism style)

## Features

- **Open-vocabulary localization.** Ask for any object in plain text, including several at once (`find: cat, hippo, dog`).
- **Runs on-device.** Inference runs locally on the Mac GPU through MLX. No cloud API or CUDA needed.
- **Two image sources.** Paste an image URL, or upload a local file (sent to the backend as base64).
- **Annotated output.** The backend parses the model's `<ref>…</ref><box>…</box>` tokens, draws labelled boxes with OpenCV, and returns the annotated image plus structured detections.

## Architecture

```
┌────────────────────────┐   POST /api/locate   ┌──────────────────────────────────┐
│  frontend/ (React+Vite) │ ───────────────────▶ │  backend/app.py (FastAPI, :8001) │
│  localhost:5173         │ ◀─────────────────── │  mlx-vlm → LocateAnything-3B     │
└────────────────────────┘  boxes + JPEG (b64)  │  weights in backend/local_model/ │
                                                └──────────────────────────────────┘
```

| Path | Contents |
|---|---|
| `backend/app.py` | FastAPI server: loads the model at startup, runs inference, parses `<ref>/<box>` output, draws boxes |
| `backend/download_fast.sh` | Downloads the MLX weights (~7 GB) into `backend/local_model/` (safetensors via `aria2c`, config/tokenizer via `hf`) |
| `backend/test_mlx.py` | Standalone smoke test: loads the model and runs a single inference on a COCO image |
| `frontend/src/App.jsx` | The whole UI (prompt, image URL/upload, result preview) |
| `docs/` | Development plan notes for the MLX migration |

## Requirements

- A Mac with Apple Silicon (M1, M2, M3 or M4). MLX needs Metal, so the app has to run natively on macOS.
- Memory: at least 8 GB of unified memory. Peak use is about 7.8 GB (about 4.3 GB resident), so an 8 GB machine will swap. 16 GB or more is recommended.
- About 7 GB of free disk space for the weights.
- Tools: [`uv`](https://docs.astral.sh/uv/), Node.js with npm, and `aria2`:

  ```bash
  brew install uv node aria2
  ```

## Quick start

### 1. Install the backend and download the weights (one time)

```bash
cd backend
uv sync                  # creates backend/.venv (Python 3.12) and installs the mlx-vlm fork
bash download_fast.sh    # ~7 GB into backend/local_model/
```

Run `uv sync` first. The download script uses `.venv/bin/hf` to fetch the config and tokenizer files.

Optional smoke test (loads the model and runs one prediction):

```bash
uv run python test_mlx.py
```

### 2. Start the backend

```bash
cd backend
uv run uvicorn app:app --host 0.0.0.0 --port 8001
```

Wait for `Model loaded.` in the log. Use port **8001**, because the frontend calls `http://localhost:8001/api/locate`. That URL is hard-coded in `frontend/src/App.jsx`.

### 3. Start the frontend

```bash
cd frontend
npm install
npm run dev
```

Open <http://localhost:5173/>.

### 4. Use it

1. Paste an image URL, or click the upload area to choose a local image.
2. In **Target Object Prompt**, type `find: <object>` or `find: <object 1>, <object 2>, …`, for example `find: cat, hippo, dog`.
3. Click **Locate Object**. The preview is replaced by the annotated image.

## API

`POST /api/locate`

```json
{ "prompt": "find: cat", "image_url": "https://…" }
```

Send `image_base64` (a data URL or raw base64) instead of `image_url` to upload an image.

On success it returns:

```json
{
  "success": true,
  "raw_output": "<ref>cat</ref><box>…</box>",
  "objects": [{ "label": "cat", "confidence": null, "xmin": 0, "ymin": 0, "xmax": 0, "ymax": 0 }],
  "result_image_base64": "data:image/jpeg;base64,…"
}
```

- Box coordinates are on the model's normalized 0–1000 grid.
- `confidence` is always `null`, because the model doesn't output scores.
- If nothing is found, the response is `{"success": false, "error": "No detections found", "raw_output": "…"}`.
- If no image is given, it returns HTTP 400.

## Configuration

There are no environment variables. The few settings are constants in the code:

| Setting | Where | Default |
|---|---|---|
| Model directory | `MODEL_PATH` in `backend/app.py` | `./local_model` (relative to `backend/`) |
| Max generated tokens / temperature | `_infer()` in `backend/app.py` | `512` / `0.0` |
| Backend URL used by the UI | `frontend/src/App.jsx` | `http://localhost:8001/api/locate` |
| Model repo to download | `backend/download_fast.sh` | `andai-labs/LocateAnything-3B-MLX` |

## Notes and limitations

- **Docker is not supported yet.** `docker-compose.yml` is a leftover: `backend/` has no Dockerfile, and inside Docker MLX could only use the CPU anyway. Run natively as described above.
- CORS is open (`allow_origins=["*"]`), which is meant for local use only.

## Credits

- **LocateAnything-3B:** the original vision-language grounding model by NVIDIA.
- **MLX weights:** [`andai-labs/LocateAnything-3B-MLX`](https://huggingface.co/andai-labs/LocateAnything-3B-MLX) on Hugging Face.
- **MLX-VLM:** [Blaizzy/mlx-vlm](https://github.com/Blaizzy/mlx-vlm). This app uses the community fork [`beshkenadze/mlx-vlm@feat/locateanything-3b`](https://github.com/beshkenadze/mlx-vlm/tree/feat/locateanything-3b), which adds support for the LocateAnything architecture.
- **MLX:** Apple's [MLX](https://github.com/ml-explore/mlx) framework.

Model weights are subject to their original license. Check the model cards before redistributing or using them commercially.
