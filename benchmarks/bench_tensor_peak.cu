// Sustained dense tensor-core throughput (TOPS = 2 * MACs / s) on one GPU: 8 independent
// accumulator chains per warp, 82*4 blocks of 8 warps, warmed up before timing.
//   nvcc -O3 -arch=sm_86 benchmarks/bench_tensor_peak.cu -o /tmp/tp && /tmp/tp
#include <cstdio>
#include <cuda_runtime.h>
template<int NA> __global__ void s8(int* out, int iters){ unsigned a=threadIdx.x*2654435761u, b=a^0x5bd1e995u; int c[NA][4]={0};
 for(int i=0;i<iters;++i){
  #pragma unroll
  for(int j=0;j<NA;++j) asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};":"+r"(c[j][0]),"+r"(c[j][1]),"+r"(c[j][2]),"+r"(c[j][3]):"r"(a),"r"(b),"r"(a),"r"(b),"r"(a),"r"(b));}
 int s=0; for(int j=0;j<NA;++j) for(int k=0;k<4;++k) s+=c[j][k]; out[blockIdx.x*blockDim.x+threadIdx.x]=s;}
template<int NA> __global__ void s4(int* out, int iters){ unsigned a=threadIdx.x*2654435761u, b=a^0x5bd1e995u; int c[NA][4]={0};
 for(int i=0;i<iters;++i){
  #pragma unroll
  for(int j=0;j<NA;++j) asm volatile("mma.sync.aligned.m16n8k64.row.col.s32.s4.s4.s32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};":"+r"(c[j][0]),"+r"(c[j][1]),"+r"(c[j][2]),"+r"(c[j][3]):"r"(a),"r"(b),"r"(a),"r"(b),"r"(a),"r"(b));}
 int s=0; for(int j=0;j<NA;++j) for(int k=0;k<4;++k) s+=c[j][k]; out[blockIdx.x*blockDim.x+threadIdx.x]=s;}
template<int NA> __global__ void b1(int* out, int iters){ unsigned a=threadIdx.x*2654435761u, b=a^0x5bd1e995u; int c[NA][4]={0};
 for(int i=0;i<iters;++i){
  #pragma unroll
  for(int j=0;j<NA;++j) asm volatile("mma.sync.aligned.m16n8k256.row.col.s32.b1.b1.s32.and.popc {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};":"+r"(c[j][0]),"+r"(c[j][1]),"+r"(c[j][2]),"+r"(c[j][3]):"r"(a),"r"(b),"r"(a),"r"(b),"r"(a),"r"(b));}
 int s=0; for(int j=0;j<NA;++j) for(int k=0;k<4;++k) s+=c[j][k]; out[blockIdx.x*blockDim.x+threadIdx.x]=s;}
template<class F> double run(F k, double ops_per_mma, int na, int blocks, int thr){ int *o; cudaMalloc(&o,blocks*thr*4); cudaEvent_t x,y; cudaEventCreate(&x); cudaEventCreate(&y);
 int it=4000; k<<<blocks,thr>>>(o,10); cudaEventRecord(x); k<<<blocks,thr>>>(o,it); cudaEventRecord(y); cudaEventSynchronize(y); float ms; cudaEventElapsedTime(&ms,x,y); cudaFree(o);
 return ops_per_mma*na*(double)it*blocks*(thr/32)/ms/1e9; }
int main(){ int B=82*4, T=256; for(int w=0;w<3;++w) run(b1<8>, 1, 8, B, T);
 printf("s8  m16n8k32  : %.0f TOPS\n", run(s8<8>, 2.0*16*8*32, 8, B, T));
 printf("s4  m16n8k64  : %.0f TOPS\n", run(s4<8>, 2.0*16*8*64, 8, B, T));
 printf("b1  m16n8k256 : %.0f TOPS\n", run(b1<8>, 2.0*16*8*256, 8, B, T));
  printf("s8 again      : %.0f TOPS\n", run(s8<8>, 2.0*16*8*32, 8, B, T));
 return 0;}
