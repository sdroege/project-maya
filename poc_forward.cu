// Standalone PoC: batched vs sequential forward pass through a simplified model
// Model: embedding -> RMSNorm -> GEMM -> GEMM -> residual -> output projection
// Compile: hipcc -o poc_forward poc_forward.cu --offload-arch=gfx1201
// Not built into maya-nemochonk and not used by serving.
// FIXME: rb is in bytes but is used as a float offset; this is not a correctness reference.

#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>

#define HIP_CHECK(expr) do { \
    hipError_t err = (expr); \
    if (err != hipSuccess) { \
        std::fprintf(stderr, "HIP error %s at %s:%d\n", hipGetErrorString(err), __FILE__, __LINE__); \
        std::exit(1); \
    } \
} while (0)

static void *dalloc(size_t bytes) {
    void *p = nullptr;
    HIP_CHECK(hipMalloc(&p, bytes));
    return p;
}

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

__global__ void rmsnorm_kernel(const float * x, const float * __restrict__ w, float * y,
                                int n, float eps) {
    const int t = blockIdx.x;
    const float * xr = x + (size_t) t * n;
    float * yr = y + (size_t) t * n;
    __shared__ float partial[256];
    __shared__ float scale_s;
    float sum = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const float v = xr[i];
        sum += v * v;
    }
    partial[threadIdx.x] = sum;
    __syncthreads();
    if (threadIdx.x == 0) {
        float total = 0.0f;
        for (int i = 0; i < blockDim.x; ++i) { total += partial[i]; }
        scale_s = rsqrtf(total / (float) n + eps);
    }
    __syncthreads();
    const float scale = scale_s;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        yr[i] = xr[i] * scale * w[i];
    }
}

__global__ void gemm_kernel(const float * __restrict__ W, const float * __restrict__ x,
                             float * __restrict__ y, int n_out, int n_in, int T) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row  = blockIdx.x * (blockDim.x >> 5) + warp;
    const int t    = (int) blockIdx.y;
    if (row >= n_out || t >= T) { return; }
    const float * r  = W + (size_t) row * (size_t) n_in;
    const float * xb = x + (size_t) t * (size_t) n_in;
    float acc = 0.0f;
    for (int i = lane; i < n_in; i += 32) {
        acc += r[i] * xb[i];
    }
    for (int offset = 16; offset > 0; offset >>= 1) {
        acc += __shfl_down_sync(0xffffffffULL, acc, offset);
    }
    if (lane == 0) {
        y[(size_t) t * n_out + row] = acc;
    }
}

__global__ void add_kernel(float * __restrict__ dst, const float * __restrict__ src, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) { dst[i] += src[i]; }
}

struct DevWeights {
    float *embd_table;
    float *rmsnorm_w;
    float *W1;
    float *W2;
    float *out_W;
};

struct DevWorkspace {
    float *x;
    float *norm;
    float *h1;
    float *h2;
    float *logits;
};

void forward_gpu(const DevWeights &w, uint64_t rb, const int32_t *tokens, DevWorkspace &ws,
                 int T, int E, int H, int V, float eps) {
    dim3 embd_grid((E + 255) / 256, T, 1);
    embed_tokens_f32_kernel<<<embd_grid, 256>>>(w.embd_table, rb, tokens, ws.x, E);
    rmsnorm_kernel<<<T, 256>>>(ws.x, w.rmsnorm_w, ws.norm, E, eps);
    dim3 gemm1_grid((H + 7) / 8, T, 1);
    gemm_kernel<<<gemm1_grid, 256>>>(w.W1, ws.norm, ws.h1, H, E, T);
    dim3 gemm2_grid((E + 7) / 8, T, 1);
    gemm_kernel<<<gemm2_grid, 256>>>(w.W2, ws.h1, ws.h2, E, H, T);
    add_kernel<<<(T * E + 255) / 256, 256>>>(ws.x, ws.h2, T * E);
    dim3 out_grid((V + 7) / 8, T, 1);
    gemm_kernel<<<out_grid, 256>>>(w.out_W, ws.x, ws.logits, V, E, T);
    HIP_CHECK(hipDeviceSynchronize());
}

int main() {
    const int E = 256, H = 512, V = 1024, T = 2;
    const uint64_t rb = (uint64_t) E * sizeof(float);
    const float eps = 1e-5f;

    std::vector<float> h_embd_table((size_t) 1000 * E);
    std::vector<float> h_rmsnorm_w(E), h_W1((size_t) H * E), h_W2((size_t) E * H), h_out_W((size_t) V * E);
    for (size_t i = 0; i < h_embd_table.size(); ++i) h_embd_table[i] = (float) (i % 1000) / 1000.0f;
    for (size_t i = 0; i < h_rmsnorm_w.size(); ++i) h_rmsnorm_w[i] = 1.0f + (float) (i % 10) * 0.1f;
    for (size_t i = 0; i < h_W1.size(); ++i) h_W1[i] = (float) (i % 100) / 1000.0f;
    for (size_t i = 0; i < h_W2.size(); ++i) h_W2[i] = (float) (i % 100) / 1000.0f;
    for (size_t i = 0; i < h_out_W.size(); ++i) h_out_W[i] = (float) (i % 100) / 1000.0f;
    std::vector<int32_t> h_tokens = {10, 20};

    DevWeights w;
    w.embd_table = (float *) dalloc(h_embd_table.size() * sizeof(float));
    w.rmsnorm_w = (float *) dalloc(h_rmsnorm_w.size() * sizeof(float));
    w.W1 = (float *) dalloc(h_W1.size() * sizeof(float));
    w.W2 = (float *) dalloc(h_W2.size() * sizeof(float));
    w.out_W = (float *) dalloc(h_out_W.size() * sizeof(float));
    int32_t *d_tokens = (int32_t *) dalloc(h_tokens.size() * sizeof(int32_t));

    DevWorkspace ws;
    ws.x = (float *) dalloc((size_t) T * E * sizeof(float));
    ws.norm = (float *) dalloc((size_t) T * E * sizeof(float));
    ws.h1 = (float *) dalloc((size_t) T * H * sizeof(float));
    ws.h2 = (float *) dalloc((size_t) T * E * sizeof(float));
    ws.logits = (float *) dalloc((size_t) T * V * sizeof(float));

    HIP_CHECK(hipMemcpy(w.embd_table, h_embd_table.data(), h_embd_table.size() * sizeof(float), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(w.rmsnorm_w, h_rmsnorm_w.data(), h_rmsnorm_w.size() * sizeof(float), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(w.W1, h_W1.data(), h_W1.size() * sizeof(float), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(w.W2, h_W2.data(), h_W2.size() * sizeof(float), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(w.out_W, h_out_W.data(), h_out_W.size() * sizeof(float), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_tokens, h_tokens.data(), h_tokens.size() * sizeof(int32_t), hipMemcpyHostToDevice));

    forward_gpu(w, rb, d_tokens, ws, T, E, H, V, eps);
    std::vector<float> h_logits_batch((size_t) T * V);
    HIP_CHECK(hipMemcpy(h_logits_batch.data(), ws.logits, h_logits_batch.size() * sizeof(float), hipMemcpyDeviceToHost));

    float max_diff = 0.0f;
    for (int t = 0; t < T; ++t) {
        forward_gpu(w, rb, d_tokens + t, ws, 1, E, H, V, eps);
        std::vector<float> h_logits_seq(V);
        HIP_CHECK(hipMemcpy(h_logits_seq.data(), ws.logits, h_logits_seq.size() * sizeof(float), hipMemcpyDeviceToHost));
        float row_diff = 0.0f;
        for (int i = 0; i < V; ++i) {
            row_diff = fmaxf(row_diff, fabsf(h_logits_batch[(size_t) t * V + i] - h_logits_seq[i]));
        }
        std::printf("conversation %d max diff: %e\n", t, row_diff);
        max_diff = fmaxf(max_diff, row_diff);
    }

    std::printf("Batched vs sequential logits max diff: %e\n", max_diff);

    hipFree(w.embd_table); hipFree(w.rmsnorm_w); hipFree(w.W1); hipFree(w.W2); hipFree(w.out_W);
    hipFree(d_tokens);
    hipFree(ws.x); hipFree(ws.norm); hipFree(ws.h1); hipFree(ws.h2); hipFree(ws.logits);

    if (max_diff < 1e-6f) {
        std::printf("PASS: batched forward pass matches sequential forwards\n");
        return 0;
    }
    std::printf("FAIL: batched and sequential results differ\n");
    return 1;
}
