# Mistral 5 Nano Preview (NemoChonk 95B-A7B) in MXFP4

| | Upstream master | This branch |
|---|---:|---:|
| Prompt, 17k tokens, t/s | 570-710 | 6400 |
| Prompt, 125k tokens, t/s | | 7260 |
| Generation, t/s | 57 | 100-125 with MTP, 71-112 on long contexts |

The experts of the original weights are in MXFP4, so a Q8_0 file is larger but not more precise.

## Files

- [ggml-org/NemoChonk-Nano-95B-A7B-Preview-GGUF](https://huggingface.co/ggml-org/NemoChonk-Nano-95B-A7B-Preview-GGUF): MXFP4,
  53.4 GB, and an `mmproj`
- The MTP head from [unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF](https://huggingface.co/unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF).
  Its output matrix is identical to the one of the model. A copy without it saves 855 MB of video memory:

      scripts/gfx906/gguf-drop-tensors.py mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf mtp-noout.gguf output.weight

## Server

    export GGML_CUDA_REPACK_Q8_0=1 GGML_CUDA_CUBLAS_COMPUTE_TYPE=f32 LLAMA_UBATCH_FIXED_COST=80

    llama-server -m NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf \
        --mmproj mmproj-Q8_0.gguf --mmproj-offload -mmdev ROCm0 \
        -c 131072 -np 1 --cache-ram 8192 -b 8192 -ub 1024 -fit off \
        -ngl 999 -fa on -ts 10/10/10/11 --jinja \
        --spec-type draft-mtp -md mtp-noout.gguf -ngld 999 -devd ROCm3 --spec-draft-n-max 1

- Each card has 16.8 of 17.16 GB in use. There is no room for a larger context or `-ub`.
- The MTP head reads only the last 512 tokens of a prompt (`LLAMA_MTP_TAIL`, 0 for all). Reading everything made
  prompts a third slower and ran out of memory at 60k tokens.
- `GGML_CUDA_VM` is not used here. The layers between two attention blocks run as one launch of up to four tokens,
  so drafts of the MTP head are checked in the same launch.
- The model always reasons. A small `max_tokens` gives an empty answer.

Without `--spec-type` and the options after it prompts reach 6870-7170 t/s and generation 61 t/s.

## Accuracy

KL divergence from upstream master is about 0.0022, which is the noise of the measurement.
