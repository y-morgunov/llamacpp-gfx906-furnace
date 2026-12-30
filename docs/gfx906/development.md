# Notes for developers

## Source files

`ggml/src/ggml-cuda`:

| Files | Content |
|---|---|
| `gcn-vm.cu`, `gcn-vm.cuh` | recognizes a single-token graph and runs it as one launch per card, tokens in flight |
| `gcn-vm2-*` | token kernel of Glimmer |
| `gcn-vm4-*` | token kernel of Qwen4-35B-A3B |
| `gcn-vm5-*` | token kernel of Flash-Next |
| `gcn-df*` | DFlash2 drafter of Qwen4 |
| `gcn-gemm.*`, `gcn-q8.cuh` | dense Q8_0 products of prompts |
| `gcn-moe.*`, `gcn-moe4*`, `gcn-mx.*` | experts of prompts in Q8_0, in Q4_K with Q5_1, in MXFP4 |
| `gcn-qsa.*`, `gcn-tka.*`, `gcn-attn.*` | choice of keys for Qwen4 and for Mistral, attention to them |
| `gcn-gdp*`, `gcn-prefill.*` | gated delta net, n-gram convolution |
| `gcn-n6.*` | Mistral: up to four tokens through the layers between two attention blocks |
| `gcn-spread.*` | missing experts of Flash-Next on the cards of a socket |
| `gcn-iq*` | low-bit experts of DeepSeek on the cards and on the CPU |
| `gcn-tier.*`, `gcn-heads.*`, `gcn-da.*` | DeepSeek: experts and attention heads on four cards, attention kernels |
| `gcn-ds1*`, `gcn-db*` | DeepSeek without a graph: single tokens, prompts |
| `gcn-cards.cuh` | exchange of several cards through pinned host memory |
| `gcn-loan.h` | idle memory of the prompt batches for the working buffers of an image encoder |
| `fattn-tile-f32.cu` | attention of image encoders with fp32 sums |

`src`: `llama-moe-cache.cpp` and `llama-moe-host.cpp` (experts of Flash-Next), `llama-moe-tier.cpp`, `llama-heads.cpp`,
`llama-step.cpp` (DeepSeek), `llama-rows.cpp` (reader of the Engram table).

## Checks

- `GGML_CUDA_VM_CHECK=n` compares the first n token launches with the regular kernels, `GGML_CUDA_VM_CUT` compares
  inside a layer.
- `GGML_CUDA_HASH=1` with `GGML_CUDA_DISABLE_GRAPHS=1` prints a checksum after every kernel. Two runs of one prompt
  show the first operation that is not repeatable.
- Perplexity covers prompts only. Compare greedy text after every change as well, and run one prompt several times.
- After a change of the row layout, the scheduler or the context, start every model: speed at 8k and 30k tokens and
  a few answers. A stride that fitted Mistral broke Flash-Next, a rule for input copies halved the prompt speed of
  Glimmer.
- `llama-perplexity` with `-ub 2` or `-ub 4` still goes token by token if `LLAMA_SINGLE_TOKEN_PASSES` is set.

There are no automated tests for the kernels of this branch in the repository.

## A wrong kernel can hang the host

A kernel with inline assembly wrote to the registers of its stack descriptor and took the whole server down, only
a power cycle helped. Since then every kernel is checked before its first run:

- `private_segment_fixed_size` is 0, `vgpr_spill_count` is 0
- the assembly does not write registers that the compiler reserves (here `s[96:99]`)
- every scalar load is waited for before the inline assembly ends

## gfx906

- Weight-bound kernels need contiguous reads. Strides that are multiples of 4096 bytes hit one memory channel.
- Repacked rows of 768, 1536, 3072 and 12288 values share few channels, so they have a spare sub-block of 32
  values, see `gcn-nsp.cuh`. Rows of 6144 values have none, the token kernel of Flash-Next has a fixed stride for them.
- Launches of 2020 waves and more sometimes end 37 us late. Stay at 2000 or below.
- `v_dot2_f32_f16` is exact and twice as fast as `fma`.
- The tile kernel of flash attention adds up in fp16 under HIP. Over thousands of patches the embeddings of an image were off by
  4-9 % against the CPU. `fattn-tile-f32.cu` keeps the sums of 64 keys in fp16 and adds those in fp32: 0.3-0.5 %, same speed. It is used
  for heads of 64 values without a mask. The image encoders of the other models have not been compared.
- `s_not_b64` changes SCC, inline assembly has to list it as clobbered.
- A persistent kernel larger than the instruction cache loses its code from L2. Reading the next stages as data
  beforehand helps.
- Two compute units of a shader that reads host memory fill a PCIe 3.0 x16 link (12.7 GB/s). With 16 units they slow
  the other kernels by 20 %.

## HIP 7.1 and amdgpu

- Every `hipMemcpyAsync` from host memory loses one signal of about 500 bytes for good, and synchronizing the
  stream does not free it. Use a kernel for many small copies.
- If a NUMA node has no free memory, HIP puts pinned memory on the other node without a message. The exchange between the cards
  then crosses the sockets, prompts of DeepSeek ran at 754 t/s instead of 924.
- A 32-bit offset in units of 64 bytes reaches 128 GiB here. Buffers of one process can be farther apart, `DA_UNIT` is 256.
- amdgpu stops all queues of a process when Linux moves or evicts a page that a card can access.
- The command processor has four pipes, and the driver deals the queues to them in turn. While a queue waits for a
  flag, the queues 4 and 8 places away in the order of creation stand still.
- Copies from host memory to a card go through one SDMA queue in order. Queue urgent uploads first.
- Before a DMA copy reads memory that a running kernel has written, its caches have to be written back:
  `ggml_cuda_vm_settle()`.
- `AMD_DIRECT_DISPATCH=0` looks faster, but recorded graphs then start before their data is there. Perplexity does
  not show it, generated text does.
- ggml records a repeated graph and launches it again. Values that differ between launches have to come from memory,
  not from kernel arguments.
- The number of parts of a graph should stay the same. Another number makes the scheduler allocate again, which
  drains the pipeline of the cards.
