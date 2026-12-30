#pragma once
#include <cstddef>

// lets an image encoder have its working buffers there, wait(): until the memory is idle; nullptr: ends that
void ggml_cuda_loan_offer(int device, void * base, size_t size, void (*wait)());
