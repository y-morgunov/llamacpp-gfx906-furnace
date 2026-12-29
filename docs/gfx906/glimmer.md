# Muse Glimmer 1.5 30B in UD-Q4_K_XL

A dense model with images and video.

| | t/s |
|---|---:|
| Prompt, 8k tokens | 1184 |
| Prompt, 30k tokens | 1263 |
| Prompt, 100k tokens | 950 |
| Generation, short chat | 115-128 |
| Generation after 30k tokens | 94 |
| Generation after 100k tokens | 67 |

## Files

[unsloth/Muse-Glimmer-1.5-30B-GGUF](https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF): `UD-Q4_K_XL` (15.7 GB)
and an `mmproj`. All matrices of this file are in Q4_K, the token kernel needs that.

## Server

    export GGML_CUDA_VM=4 HSA_FORCE_FINE_GRAIN_PCIE=1 GGML_CUDA_REPACK_Q8_0=1
    export LLAMA_SINGLE_TOKEN_PASSES=2

    llama-server -m Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf \
        --mmproj mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf --mmproj-device ROCm3 \
        -c 393216 -np 2 --kv-unified --cache-ram 49152 -b 8192 -ub 256 \
        -ngl 999 -fa on -sm layer

This takes about 30 of the 64 GB of video memory.

Prompts load all four cards at once. We limit the clock to 1683 MHz to keep the junction below 111 °C:

    for d in 0 1 2 3; do rocm-smi -d $d --setperflevel manual; rocm-smi -d $d --setsclk 0 1 2 3 4 5; done

## Images and video

An image takes 1.7-2.4 s to encode, 7.6 s in 1080p. Video is read at 2 frames per second, up to 600 frames.
Two minutes in 360p took 88 s, two minutes in 720p about 6 minutes. Other requests wait while a video is
being encoded.

## Accuracy

Perplexity was 1.9887 with the prompt kernel and 1.9905 without it, with an error of 0.036.
