// Fixed kit-model-2 mean rollout. One CUDA graph per session, no per-step allocation.
// PyTorch GRU gate order: reset, update, new. FP32 throughout (no --use_fast_math).
#include <cuda_runtime.h>
#include <cstddef>
#include <cstring>
#include <new>
#include <utility>

namespace {
constexpr int H = 256, F = 128, C = 2, M = 3, B = M*C, W = 16, K = 8;
template<int I> struct Layer {
    float wi[3][H][I], wh[3][H][H], bi[3][H], bh[3][H];
};
struct Head {
    float w1[F][H], b1[F], w2[6][F], b2[6];
};
struct Model {
    Layer<9> low;
    Layer<H> high;
    Head heads[M];
};
struct Input {
    float states[C][W][6], actions[C][W][3], future[C][K][3];
};
struct Output {
    float member[B][K][6];
};
struct Work {
    float h0[2][B][H], h1[2][B][H], mlp[B][F];
};
__device__ __forceinline__ float sumWarp(float x) {
    #pragma unroll
    for (int i = 16; i; i >>= 1) x += __shfl_down_sync(0xffffffff, x, i);
    return x;
}
__device__ __forceinline__ float sigmoid(float x) { return 1.0f/(1.0f + expf(-x)); }

// Each warp computes one unit for all N sequences. Reuse the three gate rows
// across candidates. The first 16 steps are shared by the three ensemble members.
template<int I, int N>
__global__ void gru(const Layer<I> *layer, const Input *in, const Output *out,
                    const float (*low)[H], const float (*prev)[H], float (*next)[H],
                    int step) {
    const int j = (blockIdx.x*blockDim.x+threadIdx.x)/32;
    const int lane = threadIdx.x & 31;
    float sum[N][4] = {}; // reset, update, new-input, new-recurrent
    #pragma unroll 2
    for (int k = lane; k < H; k += 32) {
        const float r = layer->wh[0][j][k], z = layer->wh[1][j][k], n = layer->wh[2][j][k];
        #pragma unroll
        for (int b=0; b<N; ++b) {
            const float h = prev[step==W ? b%C : b][k];
            sum[b][0] += r*h;
            sum[b][1] += z*h;
            sum[b][3] += n*h;
        }
    }
    for (int k = lane; k < I; k += 32) {
        const float r = layer->wi[0][j][k], z = layer->wi[1][j][k], n = layer->wi[2][j][k];
        #pragma unroll
        for (int b=0; b<N; ++b) {
            float x;
            if constexpr (I == H) x = low[b][k];
            else if (k < 6) x = step<W ? in->states[b%C][step][k] : out->member[b][step-W][k];
            else x = step<W-1 ? in->actions[b%C][step][k-6] : in->future[b%C][step-W+1][k-6];
            sum[b][0] += r*x;
            sum[b][1] += z*x;
            sum[b][2] += n*x;
        }
    }
    #pragma unroll
    for (int b=0; b<N; ++b) {
        float r = sumWarp(sum[b][0]), z = sumWarp(sum[b][1]);
        float x = sumWarp(sum[b][2]), h = sumWarp(sum[b][3]);
        if (!lane) {
            r = sigmoid(r + layer->bi[0][j] + layer->bh[0][j]);
            z = sigmoid(z + layer->bi[1][j] + layer->bh[1][j]);
            float n = tanhf(x + layer->bi[2][j] + r*(h + layer->bh[2][j]));
            next[b][j] = n + z*(prev[step==W ? b%C : b][j] - n);
        }
    }
}
__global__ void relu(const Model *model, const float (*hidden)[H], float (*mlp)[F], int step) {
    const int b = blockIdx.y, j = (blockIdx.x*blockDim.x+threadIdx.x)/32, lane = threadIdx.x & 31;
    const auto &head = model->heads[b/C];
    float dot=0;
    #pragma unroll
    for (int k=lane; k<H; k+=32) dot += head.w1[j][k]*hidden[step ? b : b%C][k];
    dot = sumWarp(dot);
    if (!lane) mlp[b][j] = fmaxf(0.f,dot+head.b1[j]);
}
__global__ void predict(const Model *model, const Input *in, const float (*mlp)[F], Output *out, int step) {
    const int b = blockIdx.x, j = threadIdx.x/32, lane = threadIdx.x & 31;
    const auto &head = model->heads[b/C];
    float dot=0;
    #pragma unroll
    for (int k=lane; k<F; k+=32) dot += head.w2[j][k]*mlp[b][k];
    dot = sumWarp(dot);
    if (!lane) {
        float x = step ? out->member[b][step-1][j] : in->states[b%C][W-1][j];
        out->member[b][step][j] = x + (dot+head.b2[j]);
    }
}

struct Session {
    cudaStream_t stream{};
    cudaGraph_t graph{};
    cudaGraphExec_t exec{};
    Model *model{};
    Input *host{}, *in{};
    Output *result{}, *out{};
    Work *work{};
    ~Session() {
        if (stream) cudaStreamSynchronize(stream);
        if (exec) cudaGraphExecDestroy(exec);
        if (graph) cudaGraphDestroy(graph);
        if (stream) cudaStreamDestroy(stream);
        cudaFree(model); cudaFree(in); cudaFree(out); cudaFree(work);
        cudaFreeHost(host); cudaFreeHost(result);
    }
    template<int N> void advance(int step) {
        int p=step&1, q=1-p;
        gru<9,N><<<H/4,128,0,stream>>>(&model->low,in,out,nullptr,work->h0[p],work->h0[q],step);
        gru<H,N><<<H/4,128,0,stream>>>(&model->high,in,out,work->h0[q],work->h1[p],work->h1[q],step);
    }
    cudaError_t capture() {
        auto status = cudaMemcpyAsync(in,host,sizeof(Input),cudaMemcpyHostToDevice,stream);
        if (status!=cudaSuccess) return status;
        if ((status=cudaMemsetAsync(work,0,sizeof(Work),stream))!=cudaSuccess) return status;
        for (int i=0; i<W; ++i) advance<C>(i);
        for (int t=0; t<K; ++t) {
            if (t) advance<B>(W-1+t);
            relu<<<dim3(F/4,B),128,0,stream>>>(model,work->h1[(W+t)&1],work->mlp,t);
            predict<<<B,6*32,0,stream>>>(model,in,work->mlp,out,t);
        }
        if ((status=cudaGetLastError())!=cudaSuccess) return status;
        return cudaMemcpyAsync(result,out,sizeof(Output),cudaMemcpyDeviceToHost,stream);
    }
    cudaError_t init(const void *data) {
        cudaError_t e;
        if ((e=cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking)) ||
            (e=cudaMallocHost(&host,sizeof(Input))) || (e=cudaMallocHost(&result,sizeof(Output))) ||
            (e=cudaMalloc(&model,sizeof(Model))) || (e=cudaMalloc(&work,sizeof(Work))) ||
            (e=cudaMalloc(&in,sizeof(Input))) || (e=cudaMalloc(&out,sizeof(Output))) ||
            (e=cudaMemcpy(model,data,sizeof(Model),cudaMemcpyHostToDevice)) ||
            (e=cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal))) return e;
        e = capture();
        auto end=cudaStreamEndCapture(stream,&graph);
        if (e||end) return e ? e : end;
        return cudaGraphInstantiate(&exec,graph,0);
    }
};
} // namespace

extern "C" const char *forecast_open(void **handle, const void *data, size_t bytes) {
    if (!handle || !data || bytes!=sizeof(Model)) return "Unexpected FP32 model layout";
    auto *session = new(std::nothrow) Session;
    if (!session) return "Cannot allocate session";
    auto e = session->init(data);
    if (e) { delete session; return cudaGetErrorString(e); }
    *handle=session;
    return nullptr;
}
extern "C" const char *forecast_step(void *handle, const void *input, size_t bytes, void *output, size_t capacity) {
    if (!handle || !input || !output || bytes!=sizeof(Input) || capacity!=sizeof(Output)) return "Invalid buffers";
    auto *s=static_cast<Session*>(handle);
    std::memcpy(s->host,input,bytes);
    auto e=cudaGraphLaunch(s->exec,s->stream);
    if (!e) e=cudaStreamSynchronize(s->stream);
    if (e) return cudaGetErrorString(e);
    std::memcpy(output,s->result,capacity);
    return nullptr;
}
extern "C" void forecast_close(void *handle) { delete static_cast<Session*>(handle); }
