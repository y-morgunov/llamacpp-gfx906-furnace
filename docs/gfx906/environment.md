# Environment variables

Variables of this branch, and two of the parent fork that matter here (marked *). The pages of the models have
complete sets, start from those.

## Generation

| Variable | Meaning |
|---|---|
| `GGML_CUDA_VM=4` | one launch per token on four cards: Qwen4, Flash-Next, Glimmer |
| `HSA_FORCE_FINE_GRAIN_PCIE=1` | variable of the ROCm runtime, needed for Qwen4, Glimmer and DeepSeek |
| `LLAMA_SINGLE_TOKEN_PASSES=n` | batches of up to n tokens are evaluated token by token, so that they take the fast path |
| `LLAMA_LOOKAHEAD=n` | up to n guessed tokens are launched ahead. Guesses come from repetitions in the text, and from a drafter or an MTP head if there is one |
| `LLAMA_LOOKAHEAD_MATCH=n` | matching tokens before a repetition is used, default 2 |
| `LLAMA_LOOKAHEAD_TRUST=n` | with n matching tokens the drafter is not asked, default 8 |
| `LLAMA_DRAFTER=file` | DFlash2 drafter for Qwen4 |
| `LLAMA_MTP=file`, `LLAMA_MTP_DEVICE=n` | MTP head for Flash-Next and its card |
| `LLAMA_MTP_P=p` | least probability of a guess, default 0.25 |
| `LLAMA_MTP_TAIL=n` | tokens of a prompt that the MTP head of Mistral reads, default 512, 0: all |

## Prompts

| Variable | Meaning |
|---|---|
| `LLAMA_UBATCH_TARGET=n` | a prompt is cut into equal parts of about n tokens |
| `LLAMA_UBATCH_FIXED_COST=n` | the size of the parts follows from the cost of a batch apart from its tokens, given in tokens |
| `LLAMA_MOE_PART=n` | attention and experts of a large batch are computed in parts of n tokens |
| `LLAMA_ASYNC_INPUT_MIN_TOKENS=n` | batches from this size on copy their inputs asynchronously, default 64 |

## Experts in host memory: Flash-Next

These extend the [MoE cache](../moe-cache.md) (`--moe-cache-mib`).

| Variable | Meaning |
|---|---|
| `LLAMA_MOE_CACHE_REPACK=1` | cache and host memory hold experts in the layout of the kernels |
| `LLAMA_MOE_CACHE_STORE=file` | file on tmpfs for the repacked experts |
| `LLAMA_MOE_CACHE_SPLIT=a,b,c,d` | shares of the cards in the cache, in the order of `-dev` |
| `LLAMA_MOE_CACHE_EXTRA=n` | slots for uploads per card, default 160 |
| `LLAMA_MOE_CACHE_LEND=n` | further slots in the compute buffer while it is idle |
| `LLAMA_MOE_CACHE_BLIND=n` | batches from n tokens on upload the missing experts before it is known which are needed |
| `LLAMA_MOE_CACHE_PIPELINE=1` | the cards work as a pipeline although tensors are overridden |
| `LLAMA_MOE_CACHE_PIN_GIB=x` | limit for pinned host memory |
| `LLAMA_MOE_SPREAD=n` | for prompts up to n tokens the cards of a socket share the missing experts |
| `LLAMA_MOE_HOST_THREADS=n` | threads per NUMA node that compute experts, default 9 |
| `LLAMA_LAZY_PIN=1` * | locks the n-gram table in memory |
| `LLAMA_LAZY_PREFETCH=0` * | the n-gram table is not read ahead, useless when it is locked |
| `LLAMA_MMAP_NO_PREFETCH=1` | the model file is not read ahead |
| `GGML_CUDA_REGISTER_HOST=1` | allows pinning of memory that ggml did not allocate |

## DeepSeek V4.1 Flash

| Variable | Meaning |
|---|---|
| `LLAMA_STEP=1` | single tokens and prompts without a graph, needs the next two |
| `LLAMA_HEADS=1` | attention heads on all cards |
| `LLAMA_MOE_TIER=MiB[,MiB...]` | experts on all cards, memory per card |
| `LLAMA_MOE_TIER_COUNTS=file` | use of the experts, a line per layer: its number and a count for each expert |
| `LLAMA_MOE_TIER_STORE=file` | file on tmpfs for the packed experts of the host |
| `LLAMA_MOE_TIER_DISK=file` | file on disk with the packed experts of the cards, written at the first start, makes later starts faster |
| `LLAMA_MOE_TIER_RING=MiB` | part of that memory for uploads, default 1600 |
| `LLAMA_MOE_TIER_BLIND=n` | batches from n tokens on upload all missing experts, default 1024 |
| `LLAMA_STEP_BLIND=n` | the same for prompts without a graph, default 2048 |
| `LLAMA_STEP_BATCH=0` | prompts go through the graph |
| `LLAMA_STEP_IMAGES=0` | images go through the graph |
| `LLAMA_STEP_LANES=n` | parts of a batch that overlap, default 1 to 4 by the size of `-ub` |
| `LLAMA_STEP_GRAPH=n` | tokens of a batch for the graph that is left, default 512 |
| `LLAMA_ROWS_MIB`, `LLAMA_ROWS_DEPTH` | cache and queue depth of the Engram reader, default 1024 and 256 |
| `LLAMA_ROWS_HOST=host:port` | the Engram table is read from `rows-server` on another machine |
| `DS1_CPU=x` | part of the missing experts of a single token that the CPU computes, default 0.3 |
| `DB_PROF=n` | times of the stages in batch n of a prompt, written to `/tmp/db.prof` |
| `GGML_CUDA_TIER_LOG=1` | logs when the experts travel |

## Turning parts off

To find out which kernel causes a difference. Any value works unless noted.

| Variable | Regular kernels instead of |
|---|---|
| `GGML_CUDA_NO_GEMM_SGPR` | dense Q4_K and Q8_0 prompt kernels |
| `GGML_CUDA_NO_GQ_GEMM` | dense Q8_0 prompt kernel with equal work for all units |
| `GGML_CUDA_NO_GQ_SHEXP`, `GGML_CUDA_NO_GQ_NORM_GATE` | shared expert, output of the gated delta net |
| `GGML_CUDA_NO_MOE_FFN`, `GGML_CUDA_NO_MOE4_FFN` | expert kernels for Q8_0, for Q4_K and Q5_1 |
| `GGML_CUDA_NO_GCN_F32` | F32 products of prompt batches: expert router, gates |
| `LLAMA_QWEN4_PLAIN_GDN` | gated delta net of prompt batches of Qwen4, back to the graph of regular operations |
| `GGML_CUDA_NO_QSA_BATCH` | sparse attention of Qwen4 and Flash-Next |
| `GGML_CUDA_NO_TKA` | sparse attention of Mistral |
| `GGML_CUDA_NO_PLE_CONV`, `GGML_CUDA_NO_GDN_REG` | n-gram convolution, gated delta net |
| `GGML_CUDA_NO_GQ_HC`, `GGML_CUDA_NO_MIX` | hyper-connections, stream mixing |
| `LLAMA_NEMOCHONK_NO_TOKENS=1` | one launch for the layers between two attention blocks of Mistral |
| `LLAMA_NEMOCHONK_PLAIN=1` | all fused operations of Mistral |
| `LLAMA_NO_ASYNC_CHECKPOINTS` | asynchronous context checkpoints |
