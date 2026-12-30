# Qwen4-35B-A3B in Q8_0

| Prompt, tokens | t/s |
|---:|---:|
| 500 | 2830 |
| 2000 | 5470 |
| 8000 | 8070 |
| 32000 | 9750 |
| 64000 | 10020 |

Generation runs at 183 t/s, with the DFlash2 drafter at 215-315.

The speed with the drafter depends on how predictable the text is. Guesses do not change the output: a token
that was guessed wrong is computed again.

## Files

- [Qwen4-35B-A3B](https://huggingface.co/lmstudio-community/Qwen4-35B-A3B-GGUF) in Q8_0, two files, 60 GB. The token
  kernel accepts only Q8_0 weights. If a GGUF has some matrices in BF16, as one fine-tune we tried, generation
  stays at 40-50 t/s.
- `mmproj` from the same repository for images.
- A drafter, optional: the weights of [incoai/Qwen4-35B-A3B-DFlash2](https://huggingface.co/incoai/Qwen4-35B-A3B-DFlash2)
  in the format of [foobarbif/Qwen4-35B-A3B-DFlash2-GGUF](https://huggingface.co/foobarbif/Qwen4-35B-A3B-DFlash2-GGUF):

      scripts/gfx906/dflash2-from-safetensors.py dflash2-attn-Q8_0.gguf model.safetensors drafter.gguf

  It takes 430 MB of the first card.

## Server

    export GGML_CUDA_VM=4 HSA_FORCE_FINE_GRAIN_PCIE=1 GGML_CUDA_REPACK_Q8_0=1
    export LLAMA_LAZY_PIN=1 LLAMA_LAZY_PREFETCH=0
    export LLAMA_SINGLE_TOKEN_PASSES=40 LLAMA_UBATCH_FIXED_COST=85
    export LLAMA_LOOKAHEAD=3 LLAMA_DRAFTER=drafter.gguf

    llama-server -m Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf --mmproj mmproj-Qwen4-35B-A3B-BF16.gguf \
        -c 393216 -np 2 --kv-unified --cache-ram 49152 -b 8192 -ub 512 \
        -ngl 999 -fa on -sm layer -ts 9,10,10,12

- Do not pass `-ot`, any override turns off the pipeline of the cards. The n-gram table (21.8 GB) stays in host
  memory by itself.
- `LLAMA_LAZY_PIN=1` locks the n-gram table in memory. When its rows come from a hard disk, prompts drop to
  500 t/s and generation to 40 t/s.
- `-ts` in layers. The last card also has the output, but the slowest card sets the speed of the pipeline, so its share
  is chosen by time, not by memory. The first card has room left for the images and the drafter.
- `LLAMA_UBATCH_FIXED_COST=85` cuts a short prompt into parts that keep all cards busy.

## Accuracy

The asynchronous copies between the cards do not change the results: perplexity is 2.1108 with and without them.

The new kernels round differently, and the sparse attention turns small differences into other choices:

| Compared | KL divergence | Same best token |
|---|---:|---:|
| Prompt kernels, micro-batch 512, with those of commit afadfdc78, micro-batch 1024 | mean 0.0145, median 0.0009 | 96.3 % |
| Prompt kernels with the regular ones, 32k context | median 0.0045 | 94.6 % |
| Single tokens with batches of this branch | mean 0.026 | 94.4 % |

[QWEN4.md](../../QWEN4.md) gives 0.016 for upstream against itself with another micro-batch size. A fact placed in a
prompt of 117k tokens was found.
