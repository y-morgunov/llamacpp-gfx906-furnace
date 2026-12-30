// The tile kernel with fp32 sums, for image encoders: fp16 is off by several percent over thousands of patches
#include "common.cuh"
#define FATTN_SUM_F32
#define ggml_cuda_flash_attn_ext_tile_case ggml_cuda_flash_attn_ext_tile_f32_case
#include "fattn-tile.cuh"

template void ggml_cuda_flash_attn_ext_tile_f32_case<64, 64, GGML_TYPE_F16, GGML_TYPE_F16>(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

bool ggml_cuda_flash_attn_ext_tile_f32(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * K = dst->src[1], * V = dst->src[2];
    if (dst->src[3] != nullptr || K->ne[0] != 64 || V->ne[0] != 64 || K->type != GGML_TYPE_F16 || V->type != GGML_TYPE_F16) {
        return false;
    }
    ggml_cuda_flash_attn_ext_tile_f32_case<64, 64, GGML_TYPE_F16, GGML_TYPE_F16>(ctx, dst);
    return true;
}
