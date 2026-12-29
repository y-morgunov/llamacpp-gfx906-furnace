# Qwen3.8-Flash-Next 177B in UD-Q4_K_XL

The model has 512 experts per layer, 77 GB in total. The cards hold the most used ones, the rest stays in host
memory. Missing experts are uploaded for prompts and computed by the CPU during generation.

| Prompt, tokens | t/s | Time, s |
|---:|---:|---:|
| 500 | 386 | 1.5 |
| 2000 | 757 | 2.8 |
| 8000 | 1160 | 7.1 |
| 30000 | 2370 | 12.9 |
| 60000 | 2840 | 21 |
| 101000 | 3020 | 33 |

Chats of 300 tokens at temperature 0.6 are generated at 94-123 t/s with the MTP head, 108 on average, and at 81-113
t/s right after a start. In a continued chat the first token comes after 160-280 ms.

## Memory

- 16.6-16.9 GB of the 17.18 GB of each card
- 69 GB of host memory for the repacked experts
- 28 GB of host memory for the n-gram table, locked

A machine with 128 GB has little left for anything else.

## Files

- [unsloth/Qwen3.8-Flash-Next-GGUF](https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF): `UD-Q4_K_XL`, four files, and
  `mmproj-F16.gguf`
- The MTP head, made from `MTP/mtp-Qwen3.8-Flash-Next-Q8_0.gguf` of the same repository:

      scripts/gfx906/flash-next-mtp-head.py mtp-Qwen3.8-Flash-Next-Q8_0.gguf mtp-q4.gguf

  The script sets the compression ratio of the MTP block, which is 0 in the file, and keeps the output rows of
  56000 frequent tokens. We added `--also '[ÐÑ]'` for Cyrillic.

## Store of the experts

    scripts/gfx906/quiet-memory.sh
    scripts/gfx906/expert-store.sh up /run/moe-store 68760375296 35179724800

The second number is the part on NUMA node 0: 22 layers of 1599078400 bytes for the first two cards. The
server fills the file at the first start and only checks it later. A cold start takes about 5 minutes, a
restart 1.5 minutes. `expert-store.sh down /run/moe-store` gives the memory back.

Without huge pages or with a store on the wrong node the uploads are slower: a card reads 11.3 GB/s from its own
node and 8.1 GB/s from the other one.

## Server

    export GPU_MAX_HW_QUEUES=8 HSA_KERNARG_POOL_SIZE=67108864 ROC_AQL_QUEUE_SIZE=65536
    export GGML_CUDA_VM=4 LLAMA_SINGLE_TOKEN_PASSES=160
    export GGML_CUDA_REPACK_Q5_1=1 GGML_CUDA_REPACK_Q8_0=1 GGML_CUDA_REGISTER_HOST=1
    export LLAMA_LAZY_PIN=1 LLAMA_LAZY_PREFETCH=0 LLAMA_MMAP_NO_PREFETCH=1
    export LLAMA_MOE_CACHE_REPACK=1 LLAMA_MOE_CACHE_STORE=/run/moe-store/store
    export LLAMA_MOE_CACHE_EXTRA=900 LLAMA_MOE_CACHE_BLIND=1300 LLAMA_MOE_CACHE_LEND=620
    export LLAMA_MOE_CACHE_PIPELINE=1 LLAMA_MOE_CACHE_SPLIT=5200,7300,9000,6200
    export LLAMA_MOE_PART=4096 LLAMA_UBATCH_TARGET=6144 LLAMA_MOE_SPREAD=3500
    export LLAMA_LOOKAHEAD=3 LLAMA_LOOKAHEAD_MATCH=3
    export LLAMA_MTP=mtp-q4.gguf LLAMA_MTP_DEVICE=1 LLAMA_MTP_P=0.25

    llama-server -m Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf \
        --mmproj mmproj-F16.gguf --mmproj-offload -mmdev ROCm0 \
        -c 131072 -np 1 --cache-ram 4096 -b 131072 -ub 6144 -t 18 --poll 0 \
        -ngl 999 -fa on -dev ROCm1,ROCm0,ROCm2,ROCm3 -ts 8/14/13/14 \
        --moe-cache-mib 27700 --moe-cache-cpu-share 0 \
        -ot "blk\.(0|1|3|[5-9]|1[0-9]|2[0-9]|3[1-9]|4[0-5])\.ffn_(up|gate|down)_exps\.weight=CPU"

- Layers 2, 4, 30, 46 and 47 have experts in other formats and stay on the cards.
- `LLAMA_MOE_CACHE_SPLIT` has the shares of the cards in the order of `-dev`. Card 0 has less because another
  program uses it too.
- `--poll 0` matters: spinning ggml threads take the cores that compute experts.
- The first prompt longer than all before it makes HIP allocate its buffers again, which costs 5-6 s. Send one of
  18436 tokens after the start.
- `-np 2` does not fit.

At temperature 0 the model sometimes repeats itself while reasoning. We compared the tokens with the model's own
choice, the engine is not the cause. It did not happen at 0.6.

## Accuracy

KL divergence from the CPU results: 0.0116 for single tokens, 0.007-0.008 for batches.
