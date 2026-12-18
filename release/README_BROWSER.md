# LifeLM static browser deployment

The public [LifeLM Playground](https://lifelm.vercel.app/playground) runs the verified static build.

The verified release target is the Vite static build plus a catalog, compact model manifests and published research aggregates. The application downloads the selected graph, external weight tensor data and tokenizer directly from Hugging Face. Vercel receives the static frontend, metadata and pinned ONNX Runtime Web files.

## Build and stage

Run the pinned install and production build from [the browser inference guide](../docs/inference.md). The public build emits `build-info.json` with browser mode enabled and private mode disabled. Use `tools.stage_public_browser.require_public_build` to scan the generated files and record their SHA-256 inventory.

Prepare the approval record locally using [the template](browser-approval.template.json). It binds the exact reviewed build, public dataset, 68 browser catalog entries and independent parity evidence for the corresponding artifacts. The evidence JSON files remain private. Use `python tools/stage_public_browser.py --catalog release/browser-catalog.json --research release/research-dashboard.json --approvals /private/path/approval.json --output /new/static-dir` from the repository root. The stage command verifies variants, artifact identities and approvals. It stages the Vercel security headers and explicit direct-route rewrites.

Deploy the isolated static directory. The repository-root Vercel config refers to the older guarded server path. The static release has its own config, operates without an API server, requires no browser credentials, and uses one WASM thread. After deployment, verify direct routes, same-origin manifests, Hugging Face CDN delivery, generation and Compare. Use a representative variant matrix and record the results.
