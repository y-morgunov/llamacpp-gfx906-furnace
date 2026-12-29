# DeepSeek V4.1 Flash 1214 in UD-IQ2_XXS

**Experimental.** The code has not seen the real weights yet. It was checked on a synthetic model with 8 of
the 40 layers and the same shapes and formats.

| 8 synthetic layers | Graph of llama.cpp | This branch |
|---|---:|---:|
| Prompt, t/s | about 3000 | about 7900 |
| One token, some experts in host memory, ms | 15.1 | 7.35 |

## How it works

The file has 165 GB of weights and a table of 135 GB (Engram).

- All four cards work on the same layer. Each has a quarter of the dimensions, 16 of the 64 attention heads and a
  part of the experts.
- The most used experts stay on the cards, the others are in host memory next to the cards that read them. For
  prompts all missing experts are uploaded over four links. For a single token the cards and the CPU share them.
- Prompts and single tokens run without a ggml graph. Images and batches with several sequences still use the
  graph.
- Engram rows are read from the file with `O_DIRECT` and io_uring, 48 random rows per token. A hard disk gives
  200-2000 reads per second, which limits prompts to 50-100 t/s. The table belongs on an SSD.

## Requirements

- four cards, peer access between the cards of a socket ([README](README.md#system-settings))
- about 116 GB of host memory for the experts that are not on the cards
- `scripts/gfx906/quiet-memory.sh`

## Server

    export HSA_FORCE_FINE_GRAIN_PCIE=1 GGML_CUDA_REPACK_Q8_0=1 GGML_CUDA_REGISTER_HOST=1
    export GGML_CUDA_CUBLAS_COMPUTE_TYPE=f32
    export LLAMA_STEP=1 LLAMA_HEADS=1 LLAMA_STEP_GRAPH=32 LLAMA_SINGLE_TOKEN_PASSES=12
    export LLAMA_MOE_CACHE_PIPELINE=1 LLAMA_MOE_TIER=9000 LLAMA_MOE_TIER_COUNTS=counts.txt

    llama-server -m DeepSeek-V4.1-Flash-1214-UD-IQ2_XXS-00001-of-00006.gguf \
        -c 65536 -np 1 -b 12288 -ub 12288 -t 20 \
        -ngl 999 -fa on -fit off -ot ".*=CPU" --no-op-offload

- `LLAMA_MOE_TIER` is the memory for experts in MiB, one number for all cards or one per card. 9000 is an estimate for
  40 layers.
- `-ot ".*=CPU"` keeps the weights of the graph in host memory, the engine has its own copies on the cards.
- `counts.txt` tells which experts are used most: `scripts/gfx906/expert-counts.py imatrix.gguf > counts.txt` with
  the imatrix of the repository. Without it the choice does not follow the use.
- `LLAMA_MOE_TIER_STORE=<file on tmpfs>` keeps the packed experts between restarts.

## Checks on the synthetic model

Batches of 2 to 12288 tokens, contexts up to 40000 tokens, checkpoints, saving and loading of the state, and
`llama-server` with repeated, continued and changed prompts. Differences from token-by-token evaluation were as
large as those of the regular graph.
