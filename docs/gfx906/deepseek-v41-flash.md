# DeepSeek V4.1 Flash 1214 in UD-IQ2_XXS

The file has 165 GB of weights and a table of 135 GB (Engram). The weights are used as they are in the GGUF. The
code is in the branch `gfx906-deepseek41`, which is `gfx906-engine` with the changes that the real model needed.

| Prompt | Tokens | t/s |
|---|---:|---:|
| Text | 24,500 | 1623-1643 |
| | 58,000 | 1533 |
| | 117,000 | 1500 |
| | 239,000 | 1407 |

| Short prompt, tokens | 64 | 512 | 1100 | 4096 |
|---|---:|---:|---:|---:|
| Time to the first token, s | 0.9 | 2.0 | 2.6 | 3.9 |

Generation is 23-33 t/s: code is faster than prose, answers about images were at 24-28. The context is 245,760 tokens.
All rows but the first were measured before the projector took 102 experts from the cards, which did not change the
speed at 24,500 tokens. One request at a time, 30 December 2026, machine as in the [README](README.md#machine).

| Image prompt, with the encoder | This branch, s | Images through the graph, s |
|---|---:|---:|
| 1015 tokens | 4.4 | 46.3 |
| 334 tokens | 2.2 | 20.5 |

## How it works

- All four cards work on the same layer. Each has a quarter of the dimensions, 16 of the 64 attention heads and a
  part of the experts.
- The most used experts stay on the cards: 3973 of 15,360, 36 GiB, 58 % of the uses. The other 110 GiB are in host
  memory. For long prompts all of them are uploaded over four links. For a single token the cards and the CPU share the
  missing ones.
- Prompts run in batches of 12,288 tokens, four overlapping parts of 3072. Prompts, images and single tokens go without
  a ggml graph. Batches with several sequences still use the graph.
- Engram needs 48 random rows per token. They come from the file, or over the network from another machine with an SSD.
- The working buffers of the image encoder are in the memory of the prompt batches, which is idle at that time.

Long prompts are limited by the expert kernel, the cards are busy more than 90 % of the time. Prompts below 2048
tokens are limited by the upload of experts.

## Requirements

- four cards, peer access between the cards of a socket ([README](README.md#system-settings))
- 128 GB of host memory. About 2-3.5 GB stay available while the model runs, so nothing else fits: a build with 16
  threads used up the rest. A start with too little memory made our server unreachable for five minutes. Run a watchdog that
  kills the server process when `MemAvailable` falls below 1.5 GB.
- an SSD for the Engram table. A hard disk gives 200-2000 reads per second, which limits prompts to 50-100 t/s and adds
  25-33 ms to every token.

## Preparation

1. `counts.txt` tells which experts are used most. Without it the choice does not follow the use.

       scripts/gfx906/expert-counts.py imatrix.gguf > counts.txt

   The imatrix is in the repository of the model.

2. Memory for the experts that are not on the cards:

       mkdir -p /run/ds-store
       mount -t tmpfs -o size=118g,mode=700,huge=always,noswap tmpfs /run/ds-store

3. System settings. The last two differ from the other models, without them the store does not get large pages:

       scripts/gfx906/quiet-memory.sh
       sysctl -w vm.compact_unevictable_allowed=1
       echo madvise > /sys/kernel/mm/transparent_hugepage/defrag

4. Drop the model files from the page cache with `posix_fadvise(POSIX_FADV_DONTNEED)` before a start. If a NUMA node has
   no free memory, HIP puts pinned buffers on the other one without a message, and prompts get slower. Do not use
   `drop_caches` while the store is filled: twice the engine did not recognize its store afterwards and read everything again.

## Engram on another machine

`rows-server` has no encryption and no authentication, keep it on localhost and use a tunnel.

On the machine with the SSD and the sixth file:

    g++ -O2 -std=c++17 -pthread -o rows-server scripts/gfx906/rows-server.cpp
    ./rows-server DeepSeek-V4.1-Flash-1214-UD-IQ2_XXS-00006-of-00006.gguf 10810
    ssh -N -R 127.0.0.1:10810:127.0.0.1:10810 user@server

On the server, `LLAMA_ROWS_HOST=127.0.0.1:10810`. The loader still opens the sixth file. A sparse file is enough, with the
first 4096 bytes of the real one and its size:

    head -c 4096 real.gguf > DeepSeek-V4.1-Flash-1214-UD-IQ2_XXS-00006-of-00006.gguf
    truncate -s 135172021792 DeepSeek-V4.1-Flash-1214-UD-IQ2_XXS-00006-of-00006.gguf

With the sparse file and without `LLAMA_ROWS_HOST` the engine reads zeros and the answers are garbage.

From an NVMe SSD over the network a single token waits about 1 ms for its rows, a token of a prompt 0.11 ms.

## Server

    export HSA_FORCE_FINE_GRAIN_PCIE=1 GGML_CUDA_REPACK_Q8_0=1 GGML_CUDA_REGISTER_HOST=1
    export GGML_CUDA_CUBLAS_COMPUTE_TYPE=f32 MALLOC_ARENA_MAX=4
    export LLAMA_STEP=1 LLAMA_HEADS=1 LLAMA_STEP_GRAPH=32 LLAMA_SINGLE_TOKEN_PASSES=12
    export LLAMA_MOE_TIER=10383.94140625,10323.94140625,11283.94140625,11283.94140625
    export LLAMA_MOE_TIER_RING=1200 LLAMA_MOE_TIER_COUNTS=counts.txt
    export LLAMA_MOE_TIER_STORE=/run/ds-store/real.store LLAMA_MOE_TIER_DISK=cards.pack
    export LLAMA_ROWS_MIB=256 LLAMA_ROWS_HOST=127.0.0.1:10810

    llama-server -m DeepSeek-V4.1-Flash-1214-UD-IQ2_XXS-00001-of-00006.gguf \
        -c 245760 -np 1 -b 49152 -ub 12288 -t 20 \
        -ngl 999 -fa on -fit off -ot ".*=CPU" --no-op-offload \
        --jinja --no-warmup --cache-ram 512 \
        -mm mmproj-F16.gguf -mmdev ROCm1

- The first start takes about 14 minutes from hard disks, later ones about 105 s. `LLAMA_MOE_TIER_STORE` keeps the experts of the
  host between starts, `LLAMA_MOE_TIER_DISK` has those of the cards one after another (39 GB).
- Another value of `LLAMA_MOE_TIER` changes the choice of experts, everything is read again. To try memory settings
  change `-c`. The fractions keep the choice we had with smaller batches.
- This setup leaves 90-130 MB on every card. The first card also runs a small speech model. Without images drop the last line and
  set the second value to 11283.94140625, as with the last two cards.
- `-ot ".*=CPU"` keeps the weights of the graph in host memory, the engine has its own copies on the cards.
- `--cache-ram 512` is small because host memory is short. A long chat that is not in the cache is read again.
- A context of a million tokens would need about 18 GB more video memory.

Delete the store and unmount it before another model starts, it holds 110 GiB.

## Checks

On the real weights:

- arithmetic, code and questions in Russian
- three codes hidden in texts of 58,000, 117,000 and 239,000 tokens were all found, follow-up questions from the cache too
- images: shapes with a code, a table in small print, a newspaper page, two images in one question, a code in an image
  after 34,000 tokens of text
- the first 24 tokens of the answers with images on the fast path and on the graph: equal for the shapes and the newspaper, for the table
  the first 11. With an image after 16,000 tokens of text the first token differed, the two candidates had nearly the same probability
  (0.33-0.41). The complete answer of the fast path to that question was right.
- image encoder against the CPU: 0.3-0.5 % relative difference. Before `fattn-tile-f32.cu` it was 4-9 %, see
  [development.md](development.md#gfx906)

On a synthetic model with 8 layers: batches of 2 to 12,288 tokens, checkpoints, saving and loading of the state, repeated, continued and
changed prompts.

Not checked: images near the end of the context, video, several requests at once on the real weights.
