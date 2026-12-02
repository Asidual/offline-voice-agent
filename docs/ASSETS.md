# Assets — models, binaries, datasets, tools

_Every downloaded or external asset is listed here, in the same commit that adds it to `models/manifest.yaml`. Licences are verified on the primary source._

| Name | Kind | Source URL | Version / tag | sha256 | Licence | Size | Local path | Verified | Used for |
|---|---|---|---|---|---|---|---|---|---|
| llama-cpp-vulkan-win | binary (llama-server) | https://github.com/ggml-org/llama.cpp/releases/download/b12924/llama-b12924-bin-win-vulkan-x64.zip | b12924 (commit c7a9208f7; `llama-server --version`: 1.1.0-dev, build 12924) | 8fee8fd13bd7dea81a6a813c2dd99672fd8a92321fa07826dca0b67004cca945 | MIT (https://github.com/ggml-org/llama.cpp/blob/master/LICENSE) | 38.1 MB zip | `bin/llama.cpp/` | 2026-12-02 | LLM inference server (Vulkan build: runs on the iGPU) |
| qwen3-1.7b-q4_k_m | model (GGUF, Q4_K_M) | https://huggingface.co/unsloth/Qwen3-1.7B-GGUF/resolve/d7f544eead698dbd1f15126ef60b45a1e1933222/Qwen3-1.7B-Q4_K_M.gguf | repo commit d7f544ee (unsloth/Qwen3-1.7B-GGUF); base model Qwen/Qwen3-1.7B | b139949c5bd74937ad8ed8c8cf3d9ffb1e99c866c823204dc42c0d91fa181897 | Apache-2.0 (base model card https://huggingface.co/Qwen/Qwen3-1.7B and the GGUF repo card, both `license: apache-2.0`) | 1107409472 B (1.03 GiB) | `models/llm/qwen3-1.7b-q4_k_m.gguf` | 2026-12-02 | Agent LLM (spec section 4 front-runner) |

Notes:

- llama.cpp: pinned to build `b12924`, the newest build with Windows assets on 2026-12-02. The repository's "latest" release (`v1.1.0`) carries no binaries; the `bNNNN` releases are the downloadable builds. The zip's sha256 equals the digest GitHub publishes for the asset.
- Qwen3-1.7B: the official `Qwen/Qwen3-1.7B-GGUF` repo only offers Q8_0 (no Q4_K_M), so the Q4_K_M file comes from the `unsloth/Qwen3-1.7B-GGUF` quantizer repo, pinned to a commit. The file's sha256 equals the LFS hash Hugging Face lists for it.
- Fetch: `uv run python scripts/fetch_models.py` (reads `models/manifest.yaml`, verifies sha256). `bin/` and the contents of `models/` are git-ignored; only `models/manifest.yaml` is committed.
