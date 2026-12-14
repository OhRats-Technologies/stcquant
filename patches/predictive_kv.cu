// Qwen3 GQA, 128 coordinates, STC2 nu=4 (11,7). One warp owns one
// contiguous range of tokens and keeps four query accumulators in registers.
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>

using bf = __nv_bfloat16;
constexpr unsigned FULL = 0xffffffffu;

// Four interleaved two-bit symbols per lane. P = 1+D^3+D^4, P^32 = D^96
// on a closed length-128 path. Invert P with five Frobenius rounds.
template<int k> __device__ __forceinline__ unsigned delay(unsigned x) {
    constexpr int b = (2*k) % 8;
    unsigned lo = __shfl_sync(FULL, x, (threadIdx.x - k/4) & 31);
    if constexpr (!b) return lo;
    unsigned hi = __shfl_sync(FULL, x, (threadIdx.x - k/4 - 1) & 31);
    return ((lo << b) & 255) | (hi >> (8-b));
}

__device__ __forceinline__ void add_code(const uint8_t *p, const float *mag, float *v) {
    unsigned word = p[threadIdx.x & 31];
    unsigned u = (word ^ (word >> 1)) & 0x55;
    u ^= delay<3>(u) ^ delay<4>(u);
    u ^= delay<6>(u) ^ delay<8>(u);
    u ^= delay<12>(u) ^ delay<16>(u);
    u ^= delay<24>(u) ^ delay<32>(u);
    u ^= delay<48>(u) ^ delay<64>(u);
    u = delay<32>(u);
    unsigned neg = word ^ delay<1>(u) ^ delay<2>(u) ^ delay<3>(u);
    float scale = __half2float(__ushort_as_half(p[32] | (p[33] << 8)));
    #pragma unroll
    for (int j=0;j<4;j++)
        v[j] += ((neg >> (2*j)) & 1 ? -scale : scale) * mag[(word >> (2*j)) & 3];
}

__device__ __forceinline__ void unpack(const uint8_t *row, int h, const float *mag, float *v) {
    unsigned mask = row[0] | (row[1] << 8);
    // Mask pairs are K,V per head. Payload order is all keys then all values.
    int bit = 2*(h%8) + h/8;
    int before = (1 << bit)-1;
    int earlier = h<8 ? (before & 0x5555) : (0x5555 | (before & 0xaaaa));
    add_code(row+2+35*h,mag,v);
    if (mask & (1<<bit)) add_code(row+2+35*(16+__popc(mask & earlier)),mag,v);
}

__device__ __forceinline__ void hadamard(float *v) {
    #pragma unroll
    for (int k=1;k<4;k*=2) {
        #pragma unroll
        for (int i=0;i<4;i++) if (!(i&k)) {
            float a=v[i], b=v[i+k];
            v[i]=a+b; v[i+k]=a-b;
        }
    }
    #pragma unroll
    for (int k=1;k<32;k*=2) {
        #pragma unroll
        for (int i=0;i<4;i++) {
            float a=v[i], b=__shfl_xor_sync(FULL,a,k);
            v[i]=(threadIdx.x & k) ? b-a : a+b;
        }
    }
    #pragma unroll
    for (int j=0;j<4;j++) v[j] *= rsqrtf(128.f);
}

__global__ void decode_rows(const uint8_t *data, int stride, int n, const float *mag, float *out) {
    int w=(blockIdx.x*blockDim.x+threadIdx.x)/32;
    if (w>=n) return;
    float v[4]={};
    add_code(data+w*stride,mag,v);
    #pragma unroll
    for (int j=0;j<4;j++) out[w*128+4*(threadIdx.x&31)+j]=v[j];
}

template<bool predict>
__global__ void attention(const bf *query, const bf *anchors, const uint8_t *data,
                          const half *coeff, const bf *cos, const bf *sin, const float *mag,
                          int m, int n, int stride, int splits, float *parts) {
    int split=blockIdx.x*blockDim.x/32+threadIdx.x/32, h=blockIdx.y;
    if (split>=splits) return;
    int d=4*(threadIdx.x&31);
    float acc[4][4]={}, mx[4], sum[4]={};
    #pragma unroll
    for(int g=0;g<4;g++) mx[g]=-INFINITY;
    for(int t=split;t<n;t+=splits) {
        float k[4]={},v[4]={};
        if(t<m) {
            #pragma unroll
            for(int j=0;j<4;j++) {
                k[j]=float(anchors[t*2048+h*128+d+j]);
                v[j]=float(anchors[t*2048+(8+h)*128+d+j]);
            }
        } else {
            const uint8_t *row=data+(t-m)*stride;
            unpack(row,h,mag,k);
            unpack(row,h+8,mag,v);
            hadamard(k); hadamard(v);
            if constexpr(predict) {
                float pk[4]={},pv[4]={};
                for(int a=0;a<m;a++) {
                    float w=__half2float(coeff[(t-m)*m+a]);
                    #pragma unroll
                    for(int j=0;j<4;j++) {
                        pk[j]+=w*float(anchors[a*2048+h*128+d+j]);
                        pv[j]+=w*float(anchors[a*2048+(h+8)*128+d+j]);
                    }
                }
                #pragma unroll
                for(int j=0;j<4;j++) { k[j]+=pk[j]; v[j]+=pv[j]; }
            }
        }
        #pragma unroll
        for(int j=0;j<4;j++) {
            bf x=bf(k[j]), y=bf(__shfl_xor_sync(FULL,float(x),16));
            k[j]=float(__hadd(__hmul(x,cos[t*128+d+j]),__hmul(d<64 ? __hneg(y):y,sin[t*128+d+j])));
            v[j]=float(bf(v[j]));
        }
        #pragma unroll
        for(int g=0;g<4;g++) {
            float dot=0;
            #pragma unroll
            for(int j=0;j<4;j++) dot+=k[j]*float(query[(4*h+g)*128+d+j]);
            #pragma unroll
            for(int i=16;i;i/=2) dot+=__shfl_xor_sync(FULL,dot,i);
            dot*=rsqrtf(128.f);
            float top=fmaxf(mx[g],dot), a=__expf(mx[g]-top), b=__expf(dot-top);
            mx[g]=top; sum[g]=a*sum[g]+b;
            #pragma unroll
            for(int j=0;j<4;j++) acc[g][j]=a*acc[g][j]+b*v[j];
        }
    }
    #pragma unroll
    for(int g=0;g<4;g++) {
        float *p=parts+((4*h+g)*splits+split)*130;
        if(!d) { p[128]=mx[g]; p[129]=sum[g]; }
        #pragma unroll
        for(int j=0;j<4;j++) p[d+j]=acc[g][j];
    }
}

__global__ void reduce_parts(const float *parts,int splits,bf *out) {
    int h=blockIdx.x,d=threadIdx.x;
    float top=-INFINITY,acc=0,sum=0;
    for(int s=0;s<splits;s++) {
        const float *p=parts+(h*splits+s)*130;
        float next=fmaxf(top,p[128]), a=__expf(top-next), b=__expf(p[128]-next);
        sum=a*sum+b*p[129]; acc=a*acc+b*p[d]; top=next;
    }
    out[h*128+d]=bf(acc/sum);
}

extern "C" void rows(const uint8_t *p,int stride,int n,const float *mag,float *out,cudaStream_t stream) {
    decode_rows<<<(n+3)/4,128,0,stream>>>(p,stride,n,mag,out);
}
extern "C" void attend(const bf *q,const bf *a,const uint8_t *r,const half *w,
                       const bf *c,const bf *s,const float *mag,int m,int n,int stride,
                       int splits,float *parts,bf *out,cudaStream_t stream) {
    dim3 grid((splits+3)/4,8);
    if(w) attention<true><<<grid,128,0,stream>>>(q,a,r,w,c,s,mag,m,n,stride,splits,parts);
    else attention<false><<<grid,128,0,stream>>>(q,a,r,w,c,s,mag,m,n,stride,splits,parts);
    reduce_parts<<<32,128,0,stream>>>(parts,splits,out);
}
