#pragma once

#include "common.cuh"

// DFlash2 drafter of qwen4exp 35B-A3B: guesses the next 3 tokens. It runs on the card of the first layers between the tokens of gcn-vm.cu,
// which leave the inputs of the attention of some layers in host memory

// path: GGUF, first: a weight of the first layer, ids: words that can be guessed, layers: those whose attention inputs it takes, at least 8
// returns their number, 0: not supported
int  ggml_cuda_draft_load(const char * path, int n_seq, const ggml_tensor * first, const ggml_tensor * output, const ggml_tensor * embd,
                          const int32_t * ids, size_t n_ids, int32_t * layers);
// features of a prompt: memory for n rows with the values of all these layers, then their positions
float * ggml_cuda_draft_rows(int n);
void ggml_cuda_draft_feed(int seq, const int32_t * pos, int n);
// starts a draft behind a token, p0: the first place (1..3) that is wanted
bool ggml_cuda_draft_launch(int seq, int32_t pos, int32_t token, int p0);
// waits for the last draft; given: words of the places before p0; returns the number of guesses, prob: of each one after those before it
int  ggml_cuda_draft_result(const int32_t * given, int32_t * out, float * prob);
// the sequence has another text
void ggml_cuda_draft_clear(int seq);

// for gcn-vm.cu: layers with features, their memory for a launch, null: no drafter; the token of the launch turned out to be right
const std::vector<int> & ggml_cuda_draft_layers();
uint8_t * ggml_cuda_draft_row(uint64_t launch);
void ggml_cuda_draft_note(int seq, int32_t pos, uint64_t launch);
