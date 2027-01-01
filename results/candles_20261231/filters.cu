// Laboratory-only batched CNN encoder. One CTA per bot/episode/filter.
#include <cuda_runtime.h>
#include <cmath>

__global__ void encode(const double* samples, const double* w, const double* normalizers,
                       double* features, int length, int steps, int stride, int exact) {
    extern __shared__ double dots[];
    const int bot=blockIdx.x, episode=blockIdx.y, f=blockIdx.z;
    const int n=steps+length-1;
    const double* bars=samples+episode*n*4;
    const double* filter=w+bot*stride+16*f;
    const double origin=bars[3];
    double sum=0;
    for(int k=0;k<16;k++) sum+=filter[k];
    if(!exact) {
        for(int t=threadIdx.x;t<n-3;t+=blockDim.x) {
            double dot=0;
            for(int k=0;k<16;k++) dot+=filter[k]*(bars[4*t+k]-origin);
            dots[t]=dot;
        }
    }
    __syncthreads();
    for(int t=threadIdx.x;t<steps;t+=blockDim.x) {
        const double close=bars[(t+length)*4-1];
        const double scale=normalizers[episode*steps+t];
        const double shift=(close-origin)*sum;
        double total=0, last=0;
        for(int j=t;j<t+length-3;j++) {
            double acc=0;
            if(exact) {
                for(int k=0;k<16;k++) acc+=filter[k]*(bars[4*j+k]-close);
            } else {
                acc=dots[j]-shift;
            }
            last=fmax(0., acc*scale);
            total+=last;
        }
        double* out=features+((bot*gridDim.y+episode)*steps+t)*8+f*2;
        out[0]=total/(length-3);
        out[1]=last;
    }
}

#define CHECK(call) do { auto status = call; if(status!=cudaSuccess) return status; } while(0)
struct Buffer {
    double* ptr=nullptr;
    ~Buffer() { if(ptr) cudaFree(ptr); }
    cudaError_t upload(const double* data, size_t count) {
        CHECK(cudaMalloc(&ptr, count*sizeof(double)));
        return cudaMemcpy(ptr,data,count*sizeof(double),cudaMemcpyHostToDevice);
    }
};
extern "C" int batch(const double* samples, const double* weights, const double* scales,
                     double* output, int bots, int episodes, int length, int steps,
                     int stride, int exact) {
    Buffer x,w,s,y;
    CHECK(x.upload(samples,episodes*(length+steps-1)*4));
    CHECK(w.upload(weights,bots*stride));
    CHECK(s.upload(scales,episodes*steps));
    const size_t bytes=size_t(bots)*episodes*steps*8*sizeof(double);
    CHECK(cudaMalloc(&y.ptr,bytes));
    encode<<<dim3(bots,episodes,4),128,(length+steps)*sizeof(double)>>>(
        x.ptr,w.ptr,s.ptr,y.ptr,length,steps,stride,exact);
    CHECK(cudaGetLastError());
    CHECK(cudaMemcpy(output,y.ptr,bytes,cudaMemcpyDeviceToHost));
    return cudaSuccess;
}
