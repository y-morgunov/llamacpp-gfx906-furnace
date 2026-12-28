#pragma once

#include "common.cuh"

#include "ggml-cuda.h"

#include <functional>

// prints the nodes of the first graphs to $GGML_CUDA_VM_DUMP
void ggml_cuda_vm_dump(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph);

using vm_run = std::function<void(ggml_cgraph *)>; // evaluates a graph with the regular kernels

// runs a supported single-token graph as one persistent kernel, GGML_CUDA_VM = number of cards that share the matvecs
bool ggml_cuda_vm_graph_compute(ggml_backend_cuda_context & ctx, ggml_cgraph * cgraph, const vm_run & run);

// GGML_CUDA_VM_CHECK=n: compares the first n runs with the regular kernels
void ggml_cuda_vm_check(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph);

// GGML_CUDA_VM_CUT=<10*layer + stage>,...: compares inside a layer; run() evaluates cgraph with the regular kernels
void ggml_cuda_vm_cuts(ggml_backend_cuda_context & ctx, ggml_cgraph * cgraph, const std::function<void()> & run);

// drops weight copies made from [base, base + size)
// the next launch on the card waits for the event
void ggml_cuda_vm_wait(int device, void * event);
void ggml_cuda_vm_free_range(const void * base, size_t size);

// The splits of a token are collected and launched as one program after the last one. Until then the backend functions report
// what happens between the splits.
// launches the waiting splits if ctx is among them, nullptr: in any case, and waits for the results of a whole token
// ahead: also of tokens that nobody has asked for yet
void ggml_cuda_vm_flush(const ggml_backend_cuda_context * ctx, bool ahead = true);
void ggml_cuda_vm_drain(); // every queue of every card, with the launches that were cancelled
// before copies by the DMA engines: the caches of the cards have to be written back
void ggml_cuda_vm_settle();
// true: dst gets the logits before the next flush of ctx, the tensor itself is not written
bool ggml_cuda_vm_get(const ggml_backend_cuda_context & ctx, const ggml_tensor * t, void * dst, size_t offset, size_t size);
// true: dst belongs to the next split of the program, no copy needed; copy() is called if the splits run separately after all
bool ggml_cuda_vm_link(const ggml_tensor * src, const ggml_tensor * dst, const std::function<void()> & copy);
// true: the next launch reads src itself, dst is not written; copy() is called if the regular kernels run instead
bool ggml_cuda_vm_defer(const ggml_backend_cuda_context & ctx, const ggml_tensor * src, const ggml_tensor * dst, const std::function<void()> & copy);
// Tokens in flight: a token is launched behind those that still run, the cards then work on different tokens.
// logits: the next token needs them, more: another token follows at once, ahead: it may turn out to be the wrong one
// seq, pos: place of the token, for the drafter, state: host memory for the residual behind the last layer or null
void ggml_cuda_vm_token_hint(bool logits, bool more, bool ahead, int32_t seq, int32_t pos, void * state);
// A token ahead keeps the states before it. Number of its launch, 0: not launched, only whole tokens can be taken back
uint64_t ggml_cuda_vm_token_ahead();
// it was the right one; false: its states are lost, somebody has read or written the memory of the cards since
bool ggml_cuda_vm_token_adopt(uint64_t id);
// takes it back with all later tokens of its sequence
void ggml_cuda_vm_token_cancel(uint64_t id);
// graphs and copies that have nothing to do with the tokens in flight: these go on
void ggml_cuda_vm_aside(bool on);
// false: a token that somebody waits for is still under way
bool ggml_cuda_vm_token_done();
// launches a collected token; true: the cards read none of the inputs of its graph any more
bool ggml_cuda_vm_token_submit();
// ggml_cuda_vm_link() before the scheduler waits for the destination, nothing is copied
bool ggml_cuda_vm_token_link(ggml_backend_t backend_src, ggml_backend_t backend_dst, const ggml_tensor * src, ggml_tensor * dst);
// true: the event will be recorded after the launch
bool ggml_cuda_vm_event_record(ggml_backend_cuda_context & ctx, void * event);
void ggml_cuda_vm_event_use(const void * event);
// experts that are not on the card, see ggml_cuda_moe_iface
void ggml_cuda_vm_moe_set(const ggml_cuda_moe_iface * iface);
bool ggml_cuda_vm_moe_lookup(ggml_backend_cuda_context & ctx, ggml_tensor * dst); // true: dst is such a lookup
// stream of the programs of a card, null: not supported
cudaStream_t ggml_cuda_vm_stream(int device);
