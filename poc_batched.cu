// Standalone PoC: Batched embedding + GEMM for N=2 conversations
// Demonstrates that existing kernels support [N, K] x [K, M] batching
// Compile with: hipcc -o poc_batched poc_batched.cu
// Not built into maya-nemochonk and not used by serving.
// FIXME: rb is in bytes but is used as a float offset; this is not a correctness reference.

#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>

// ===== Batched embedding kernel (adapted from nc_gpu_backend.cu) =====
__global__ void embed_tokens_f32_kernel(const float * __restrict__ table, uint64_t rb,
                                         const int32_t * __restrict__ tokens, float * __restrict__ output,
                                         int n_in) {
    const int t = (int) blockIdx.y;
    const float * row = table + (size_t) tokens[t] * rb;
    float * dst = output + (size_t) t * n_in;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n_in;
         i += gridDim.x * blockDim.x) {
        dst[i] = row[i];
    }
}

// ===== Batched GEMM kernel (simplified, one warp per output row) =====
// Computes [T, K] x [K, M] -> [T, M]
// T = number of rows (conversations), K = input dim, M = output dim

__global__ void gemm_f32_tile_kernel(const float * __restrict__ W, const float * __restrict__ x,
                                      float * __restrict__ y, int n_out, int n_in, int T) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row  = blockIdx.x * (blockDim.x >> 5) + warp;
    const int t    = (int) blockIdx.y;  // which conversation
    if (row >= n_out || t >= T) { return; }
    const float * r  = W + (size_t) row * (size_t) n_in;
    const float * xb = x + (size_t) t * (size_t) n_in;
    float acc = 0.0f;
    for (int i = lane; i < n_in; i += 32) {
        acc += r[i] * xb[i];
    }
    // Warp reduction
    for (int offset = 16; offset > 0; offset >>= 1) {
        acc += __shfl_down_sync(0xffffffffULL, acc, offset);
    }
    if (lane == 0) {
        y[(size_t) t * n_out + row] = acc;
    }
}

// ===== CPU reference implementations =====
void embed_reference(const float * table, const int32_t * tokens, float * output, int n_tokens, int n_in, int rb) {
    for (int t = 0; t < n_tokens; ++t) {
        const float * row = table + (size_t) tokens[t] * rb;
        memcpy(output + (size_t) t * n_in, row, n_in * sizeof(float));
    }
}

void gemm_reference(const float * W, const float * x, float * y, int n_out, int n_in, int T) {
    for (int t = 0; t < T; ++t) {
        for (int m = 0; m < n_out; ++m) {
            float sum = 0.0f;
            for (int k = 0; k < n_in; ++k) {
                sum += W[(size_t) m * n_in + k] * x[(size_t) t * n_in + k];
            }
            y[(size_t) t * n_out + m] = sum;
        }
    }
}

// ===== Test =====
int main() {
    const int E = 1024;   // embedding dim
    const int M = 2048;   // output dim
    const int T = 2;      // number of conversations
    const int rb = E * sizeof(float);

    printf("=== Batched Embedding + GEMM PoC ===\n");
    printf("E=%d, M=%d, T=%d (conversations)\n\n", E, M, T);

    // Allocate host memory
    float * h_table = (float *) malloc((size_t) 1000 * E * sizeof(float));
    float * h_W     = (float *) malloc((size_t) M * E * sizeof(float));
    int32_t * h_tokens = (int32_t *) malloc(T * sizeof(int32_t));
    float * h_embd_gpu = (float *) malloc((size_t) T * E * sizeof(float));
    float * h_embd_ref = (float *) malloc((size_t) T * E * sizeof(float));
    float * h_out_gpu  = (float *) malloc((size_t) T * M * sizeof(float));
    float * h_out_ref  = (float *) malloc((size_t) T * M * sizeof(float));

    // Initialize
    srand(42);
    for (int i = 0; i < 1000 * E; ++i) h_table[i] = (float) rand() / RAND_MAX;
    for (int i = 0; i < M * E; ++i) h_W[i] = (float) rand() / RAND_MAX;
    h_tokens[0] = 10;
    h_tokens[1] = 20;

    // ===== Allocate GPU memory =====
    float * d_table, * d_W, * d_embd, * d_out;
    int32_t * d_tokens;
    hipMalloc(&d_table, (size_t) 1000 * E * sizeof(float));
    hipMalloc(&d_W, (size_t) M * E * sizeof(float));
    hipMalloc(&d_tokens, T * sizeof(int32_t));
    hipMalloc(&d_embd, (size_t) T * E * sizeof(float));
    hipMalloc(&d_out, (size_t) T * M * sizeof(float));

    // Copy to GPU
    hipMemcpy(d_table, h_table, (size_t) 1000 * E * sizeof(float), hipMemcpyHostToDevice);
    hipMemcpy(d_W, h_W, (size_t) M * E * sizeof(float), hipMemcpyHostToDevice);
    hipMemcpy(d_tokens, h_tokens, T * sizeof(int32_t), hipMemcpyHostToDevice);

    // ===== GPU: Batched embedding =====
    dim3 embd_grid((E + 255) / 256, T, 1);
    embed_tokens_f32_kernel<<<embd_grid, 256>>>(d_table, rb, d_tokens, d_embd, E);
    hipDeviceSynchronize();

    // ===== CPU reference: embedding =====
    embed_reference(h_table, h_tokens, h_embd_ref, T, E, rb);

    // Copy GPU embedding to host for comparison
    hipMemcpy(h_embd_gpu, d_embd, (size_t) T * E * sizeof(float), hipMemcpyDeviceToHost);

    // Compare embeddings
    float max_diff_embd = 0.0f;
    for (int i = 0; i < T * E; ++i) {
        float diff = fabsf(h_embd_gpu[i] - h_embd_ref[i]);
        if (diff > max_diff_embd) max_diff_embd = diff;
    }
    printf("Embedding max diff: %e\n", max_diff_embd);

    // ===== GPU: Batched GEMM =====
    // Each block has 256 threads = 8 warps, each warp handles 1 output row
    // So we need (M + 7) / 8 blocks in x dimension
    dim3 gemm_grid((M + 7) / 8, T, 1);
    gemm_f32_tile_kernel<<<gemm_grid, 256>>>(d_W, d_embd, d_out, M, E, T);
    hipDeviceSynchronize();

    // ===== CPU reference: GEMM =====
    gemm_reference(h_W, h_embd_ref, h_out_ref, M, E, T);

    // Copy GPU output to host for comparison
    hipMemcpy(h_out_gpu, d_out, (size_t) T * M * sizeof(float), hipMemcpyDeviceToHost);

    // Compare outputs
    float max_diff_out = 0.0f;
    int max_idx = 0;
    for (int i = 0; i < T * M; ++i) {
        float diff = fabsf(h_out_gpu[i] - h_out_ref[i]);
        if (diff > max_diff_out) { max_diff_out = diff; max_idx = i; }
    }
    printf("GEMM max diff: %e at index %d (t=%d, m=%d)\n", max_diff_out, max_idx, max_idx / M, max_idx % M);
    printf("  GPU: %f, Ref: %f\n", h_out_gpu[max_idx], h_out_ref[max_idx]);
    // Print first few values
    printf("  First 5 GPU: ");
    for (int i = 0; i < 5; ++i) printf("%f ", h_out_gpu[i]);
    printf("\n  First 5 Ref: ");
    for (int i = 0; i < 5; ++i) printf("%f ", h_out_ref[i]);
    printf("\n");

    // ===== Cleanup =====
    hipFree(d_table);
    hipFree(d_W);
    hipFree(d_tokens);
    hipFree(d_embd);
    hipFree(d_out);
    free(h_table);
    free(h_W);
    free(h_tokens);
    free(h_embd_gpu);
    free(h_embd_ref);
    free(h_out_gpu);
    free(h_out_ref);

    if (max_diff_embd < 1e-5 && max_diff_out < 1e-3) {
        printf("\nPASS: Batched embedding and GEMM work correctly!\n");
        return 0;
    } else {
        printf("\nFAIL: Results differ from reference\n");
        return 1;
    }
}
