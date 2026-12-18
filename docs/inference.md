# Inference

Install the CPU dependencies in the [quickstart](../README.md#run-one-checkpoint). To select a different checkpoint, pass `--model base`. To reuse downloaded files, pass `--local /path/to/artifacts` with `tokenizer.json` and `checkpoints/<id>.safetensors` in that directory. The CLI rejects a size or integrity mismatch and checks the context length before generation.

The [native inference package](../lifelm_v02_week_3/inference/) preserves cache, sampling, prompt handling and experiment code from final verification. Its historical `.pt` loader is separate from the public Safetensors entry point.

## Browser

[Open the live LifeLM Playground](https://lifelm.vercel.app/playground).

From the repository root, with Node 22, npm and Python 3.12:

```bash
npm ci --prefix playground/browser_lab
npm ci --prefix playground/web
python tools/stage_ort.py
npm --prefix playground/web test
VITE_BROWSER_APP=true VITE_PRIVATE_BROWSER=false npm --prefix playground/web run build
```

The built frontend is in `playground/web/dist`. Its default catalog is empty. The reviewed catalog, browser manifests and published research payload are staged through [the browser release process](../release/README_BROWSER.md). The public site uses a static Vercel deployment and obtains weights directly from Hugging Face. Each tab uses its device for compute. Large variants and compare runs require enough available memory for weights, runtime state and the KV cache.

The [hosted Playground screenshot](assets/playground-hosted.png) shows a completed generation from the real Final INT4 checkpoint.
