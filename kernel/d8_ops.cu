// Copyright (c) NTUITIVE. All rights reserved.
// Licensed under the NTUitive Dual License Agreement.
// Non-Commercial Use Only.
// See LICENSE for details.

// Packed D8 weights. All transforms use FP32 arithmetic.
#include <ATen/ATen.h>
#include <torch/library.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>

namespace {
constexpr int max_width = 32768;
struct alignas(16) Vec8 { float v[8]; };
struct alignas(16) Half8 { at::Half v[8]; };

// One CTA reads eight consecutive rows in a group of 128 columns.
// Each lane reconstructs eight values for the prefill matrix multiply.
__global__ void unpack_weight(const unsigned short* __restrict__ codes,
    const Vec8* __restrict__ lut, const Vec8* __restrict__ basis,
    const Vec8* __restrict__ offsets, const float* __restrict__ mu,
    const float* __restrict__ logs, const float* __restrict__ scale, Half8* __restrict__ out,
    int rows, int groups) {
    int g = blockIdx.y;
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    int row = k / 16;
    int p = (g*rows/8 + blockIdx.x)*128 + (k%16)*8 + row%8;
    Vec8 v = lut[codes[p]];
    Vec8 offset = offsets[g];
    #pragma unroll
    for (int i=0; i<8; ++i) v.v[i] += offset.v[i];
    const float m = mu[g], l = logs[g], s = scale[row*groups+g];
    const float slope = __fdiv_rn(m, (1.f+m)*l);
    Half8 result;
    #pragma unroll
    for (int i=0; i<8; ++i) {
        const Vec8 b = basis[g*8+i];
        float w = 0.f;
        #pragma unroll
        for (int j=0; j<8; ++j) w = fmaf(b.v[j], v.v[j], w);
        float a = __fmul_rn(fabsf(w), 1.f/3.f);
        float core = __fdiv_rn(expm1f(fminf(a, 1.f)*l), m);
        float tail = 1.f + __fdiv_rn(a-1.f, slope);
        result.v[i] = at::Half(copysignf(a <= 1.f ? core : tail, w) * 3.f * s);
    }
    out[(row*groups+g)*16+k%16] = result;
}

at::Tensor prefill(const at::Tensor& codes, const at::Tensor& lut, const at::Tensor& basis,
                   const at::Tensor& offsets, const at::Tensor& mu, const at::Tensor& logs,
                   const at::Tensor& scale) {
    TORCH_CHECK(mu.is_cuda() && mu.numel()>0 && mu.numel()<=max_width/128);
    const c10::cuda::CUDAGuard guard(mu.device());
    const int groups = mu.numel();
    TORCH_CHECK(scale.numel()%groups==0 && scale.numel()<=max_width*groups);
    const int rows = scale.numel()/groups;
    TORCH_CHECK(rows>0 && rows%128==0);
    for (const auto* t : {&codes, &lut, &basis, &offsets, &mu, &logs, &scale}) {
        TORCH_CHECK(t->device()==mu.device() && t->is_contiguous());
        TORCH_CHECK(reinterpret_cast<uintptr_t>(t->data_ptr()) % 16 == 0);
        TORCH_CHECK(t->scalar_type()==(t == &codes ? at::kByte : at::kFloat));
    }
    TORCH_CHECK(codes.numel()==rows*groups*32 && basis.numel()==groups*64 &&
                offsets.numel()==groups*8 && logs.numel()==groups && lut.numel()==65536*8);
    auto out = at::empty({rows,groups*128}, mu.options().dtype(at::kHalf));
    auto stream = c10::cuda::getCurrentCUDAStream();
    unpack_weight<<<dim3(rows/8,groups),128,0,stream>>>(
        (const unsigned short*)codes.data_ptr(), (const Vec8*)lut.data_ptr(),
        (const Vec8*)basis.data_ptr(), (const Vec8*)offsets.data_ptr(),
        mu.data_ptr<float>(), logs.data_ptr<float>(), scale.data_ptr<float>(),
        (Half8*)out.data_ptr(), rows, groups);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

// Mirror GLVQ's 2048-wide blocks followed by descending power-of-two tails.
int rotation_blocks(int width) {
    return width/2048 + ((width & 1024)!=0) + ((width & 512)!=0) + ((width & 256)!=0);
}

// One CTA per independent Hadamard block. First handle bits 0..4 in a
// warp, transpose for bits 5..7, then finish the high bits in registers.
template<int N, typename In, typename Out, bool INVERSE, bool MLP=false>
__device__ __forceinline__ void rotate_block(const In *x, const float *sign, Out *y, const at::BFloat16 *aux=nullptr) {
    constexpr int chunks = N / 256;
    // A transposed read addresses 8 rows and 4 columns per warp.
    __shared__ float scratch[chunks][8][36];
    int t = threadIdx.x;
    float a[chunks];
    #pragma unroll
    for (int j=0; j<chunks; ++j) {
        int k = j*256+t;
        float v = (float)x[k];
        if constexpr (MLP && !INVERSE) {
            // Keep the two BF16 roundings of SiLU(gate) * up.
            at::BFloat16 act(v/(1.f+expf(-v)));
            v=float(at::BFloat16(float(act)*float(aux[k])));
        }
        if constexpr (!INVERSE) v *= sign[k];
        #pragma unroll
        for (int d=1; d<32; d*=2) {
            float b = __shfl_xor_sync(0xffffffff, v, d);
            v = t & d ? b-v : v+b;
        }
        scratch[j][t/32][t%32] = v;
    }
    __syncthreads();
    #pragma unroll
    for (int j=0; j<chunks; ++j) {
        float v = scratch[j][t%8][t/8];
        #pragma unroll
        for (int d=1; d<8; d*=2) {
            float b = __shfl_xor_sync(0xffffffff, v, d);
            v = t & d ? b-v : v+b;
        }
        a[j] = v;
    }
    #pragma unroll
    for (int d=1; d<chunks; d*=2) {
        #pragma unroll
        for (int j=0; j<chunks; ++j) {
            if (!(j & d)) {
                float v = a[j], b = a[j+d];
                a[j] = v+b;
                a[j+d] = v-b;
            }
        }
    }
    constexpr float norm = N == 2048 ? 0.02209708691207961f : N == 1024 ? 0.03125f :
                           N == 512 ? 0.04419417382415922f : 0.0625f;
    #pragma unroll
    for (int j=0; j<chunks; ++j) {
        int k = j*256 + (t%8)*32 + t/8;
        float v = a[j] * norm;
        if constexpr (INVERSE) v *= sign[k];
        if constexpr (MLP && INVERSE)
            v=float(at::BFloat16(v))+float(aux[k]);
        y[k] = (Out)v;
    }
}

template<typename In, typename Out, bool INVERSE, bool PREFILL=false>
__global__ void rotate_token(const In *x, const float *sign, Out *y, int width) {
    int start = blockIdx.x*2048;
    int size = 2048;
    if (start + size > width) {
        int tail = blockIdx.x - width/2048;
        start = (width/2048)*2048;
        for (size=1024; size>256; size/=2) {
            if (width & size) {
                if (tail == 0) break;
                start += size;
                --tail;
            }
        }
    }
    // In prefill the rows share signs. Grouped decode shares one input
    // across projections with different signs.
    if constexpr (PREFILL || INVERSE) x += blockIdx.y*width;
    if constexpr (!PREFILL) sign += blockIdx.y*width;
    y += blockIdx.y*width;
    x += start;
    y += start;
    sign += start;
    if (size == 2048) rotate_block<2048,In,Out,INVERSE>(x, sign, y);
    else if (size == 1024) rotate_block<1024,In,Out,INVERSE>(x, sign, y);
    else if (size == 512) rotate_block<512,In,Out,INVERSE>(x, sign, y);
    else rotate_block<256,In,Out,INVERSE>(x, sign, y);
}

at::Tensor prefill_rotate(const at::Tensor& x, const at::Tensor& signs, bool inverse) {
    TORCH_CHECK(x.is_cuda() && signs.device()==x.device() && x.is_contiguous() && signs.is_contiguous());
    TORCH_CHECK(x.scalar_type()==at::kFloat && signs.scalar_type()==at::kFloat);
    TORCH_CHECK(x.dim()==2 && x.size(0)>=1 && x.size(0)<=65535);
    TORCH_CHECK(x.size(1)>0 && x.size(1)<=max_width && x.size(1)%256==0);
    TORCH_CHECK(signs.dim()==1 && signs.numel()==x.size(1));
    const c10::cuda::CUDAGuard guard(x.device());
    auto y = at::empty_like(x);
    const int width = x.size(1);
    dim3 blocks(rotation_blocks(width), x.size(0));
    auto op = inverse ? rotate_token<float,float,true,true> : rotate_token<float,float,false,true>;
    op<<<blocks,256,0,c10::cuda::getCurrentCUDAStream()>>>(
        x.data_ptr<float>(), signs.data_ptr<float>(), y.data_ptr<float>(), width);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return y;
}

template<typename In, typename Out, bool INVERSE>
__global__ void mlp_rotate(const In *x, const float *sign, const at::BFloat16 *aux, Out *y) {
    int b=blockIdx.x, start=b<6 ? b*2048 : 10752;
    x+=start; sign+=start; aux+=start; y+=start;
    if(b<5) rotate_block<2048,In,Out,INVERSE,true>(x,sign,y,aux);
    else if(b==5) rotate_block<512,In,Out,INVERSE,true>(x,sign,y,aux);
    else rotate_block<256,In,Out,INVERSE,true>(x,sign,y,aux);
}

at::Tensor mlp_rotate_host(const at::Tensor& x, const at::Tensor& sign,
                           const at::Tensor& aux, bool inverse) {
    TORCH_CHECK(x.is_cuda() && sign.scalar_type()==at::kFloat && aux.scalar_type()==at::kBFloat16);
    TORCH_CHECK(x.scalar_type()==(inverse ? at::kFloat : at::kBFloat16));
    for(const auto *t : {&x,&sign,&aux})
        TORCH_CHECK(t->device()==x.device() && t->is_contiguous() && t->numel()==(inverse?4096:11008));
    const c10::cuda::CUDAGuard guard(x.device());
    auto y=at::empty_like(x,x.options().dtype(inverse?at::kBFloat16:at::kFloat));
    auto stream=c10::cuda::getCurrentCUDAStream();
    if(inverse)
        mlp_rotate<float,at::BFloat16,true><<<2,256,0,stream>>>(x.data_ptr<float>(),
            sign.data_ptr<float>(),aux.data_ptr<at::BFloat16>(),y.data_ptr<at::BFloat16>());
    else
        mlp_rotate<at::BFloat16,float,false><<<7,256,0,stream>>>(x.data_ptr<at::BFloat16>(),
            sign.data_ptr<float>(),aux.data_ptr<at::BFloat16>(),y.data_ptr<float>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return y;
}

at::Tensor rotate_host(const at::Tensor& x, const at::Tensor& signs, bool inverse, int64_t count) {
    TORCH_CHECK(x.is_cuda() && signs.device()==x.device() && x.is_contiguous() && signs.is_contiguous());
    TORCH_CHECK(count>=1 && count<=3 && signs.scalar_type()==at::kFloat);
    TORCH_CHECK(x.scalar_type()==(inverse ? at::kFloat : at::kBFloat16));
    TORCH_CHECK(signs.numel()>0 && signs.numel()<=count*max_width && signs.numel()%(count*256)==0);
    const int width=signs.numel()/count;
    TORCH_CHECK(x.numel()==(inverse ? count*width : width));
    const c10::cuda::CUDAGuard guard(x.device());
    auto opts=x.options().dtype(inverse ? at::kBFloat16 : at::kFloat);
    auto y = count==1 ? at::empty_like(x,opts) : at::empty({count,width},opts);
    auto stream = c10::cuda::getCurrentCUDAStream();
    dim3 blocks(rotation_blocks(width),count);
    if (inverse) {
        rotate_token<float,at::BFloat16,true><<<blocks,256,0,stream>>>(
            x.data_ptr<float>(), signs.data_ptr<float>(), y.data_ptr<at::BFloat16>(),width);
    } else {
        rotate_token<at::BFloat16,float,false><<<blocks,256,0,stream>>>(
            x.data_ptr<at::BFloat16>(), signs.data_ptr<float>(), y.data_ptr<float>(),width);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return y;
}

// Read adjacent output coordinates in a single transaction. Do low FWHT
// bits in registers before the two warp butterfly stages.
template<int N,int V>
__device__ __forceinline__ void packed_transform(const float* x,const float* sign,at::BFloat16* y,int rows) {
    constexpr int W=N/(32*V);
    struct alignas(V*4) Values { float v[V]; };
    __shared__ float sm[V][W][33];
    int t=threadIdx.x;
    if(t>=N/V) return;
    Values a[4]={};
    #pragma unroll
    for(int g=0;g<32;++g) {
        Values z=((const Values*)(x+g*rows))[t];
        #pragma unroll
        for(int j=0;j<V;++j) a[g%4].v[j]+=z.v[j];
    }
    float f[V];
    #pragma unroll
    for(int j=0;j<V;++j) f[j]=((a[0].v[j]+a[1].v[j])+a[2].v[j])+a[3].v[j];
    #pragma unroll
    for(int d=1;d<V;d*=2) {
        #pragma unroll
        for(int j=0;j<V;++j) if(!(j&d)) {
            float u=f[j],v=f[j+d];
            f[j]=u+v; f[j+d]=u-v;
        }
    }
    #pragma unroll
    for(int j=0;j<V;++j) {
        float u=f[j];
        #pragma unroll
        for(int d=1;d<32;d*=2) {
            float v=__shfl_xor_sync(0xffffffff,u,d);
            u=(t&d)?v-u:v+u;
        }
        sm[j][t/32][t%32]=u;
    }
    __syncthreads();
    int k=(t%W*32+t/W)*V;
    constexpr float norm=N==2048 ? 0.02209708691207961f : N==512 ? 0.04419417382415922f : 0.0625f;
    #pragma unroll
    for(int j=0;j<V;++j) {
        float u=sm[j][t%W][t/W];
        #pragma unroll
        for(int d=1;d<W;d*=2) {
            float v=__shfl_xor_sync(0xffffffff,u,d);
            u=(t&d)?v-u:v+u;
        }
        y[k+j]=at::BFloat16(u*norm*sign[k+j]);
    }
}

template<int V>
__global__ void packed_sum(const float* x,const float* s,at::BFloat16* y,int rows) {
    int b=blockIdx.x,start=b<6?b*2048:10752;
    x+=blockIdx.y*rows*32+start; s+=blockIdx.y*rows+start; y+=blockIdx.y*rows+start;
    if(b<5) packed_transform<2048,V>(x,s,y,rows);
    else if(b==5) packed_transform<512,V>(x,s,y,rows);
    else packed_transform<256,V>(x,s,y,rows);
}

at::Tensor sum_rotate(const at::Tensor& x, const at::Tensor& signs) {
    TORCH_CHECK(x.is_cuda() && signs.device()==x.device() && x.is_contiguous() && signs.is_contiguous());
    TORCH_CHECK(x.scalar_type()==at::kFloat && signs.scalar_type()==at::kFloat);
    TORCH_CHECK(reinterpret_cast<uintptr_t>(x.data_ptr())%16==0);
    TORCH_CHECK(x.dim()==2 && (x.size(1)==4096 || x.size(1)==11008));
    TORCH_CHECK(x.size(0)==32 || x.size(0)==64 || x.size(0)==96);
    const int batches=x.size(0)/32;
    TORCH_CHECK(signs.numel()==batches*x.size(1));
    const c10::cuda::CUDAGuard guard(x.device());
    auto y=at::empty({signs.numel()}, x.options().dtype(at::kBFloat16));
    packed_sum<4><<<dim3(x.size(1)==4096?2:7,batches),512,0,c10::cuda::getCurrentCUDAStream()>>>(
        x.data_ptr<float>(),signs.data_ptr<float>(),y.data_ptr<at::BFloat16>(),x.size(1));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return y;
}

// Match the contiguous FP32 mean of a single 4096-element row on CUDA:
// 512 workers, two vectors of four, then descending power-of-two strides.
template<bool ADD>
__global__ void rms4096(const at::BFloat16 *x, const at::BFloat16 *weight,
                        const at::BFloat16 *skip, at::BFloat16 *residual,
                        at::BFloat16 *out, float eps) {
    __shared__ float sums[512];
    int t=threadIdx.x;
    float v[8], sq[4];
    #pragma unroll
    for (int i=0;i<8;++i) {
        int j=4*t+i%4+2048*(i/4);
        float a=float(x[j]);
        if constexpr (ADD) {
            at::BFloat16 r(a+float(skip[j]));
            residual[j]=r;
            a=float(r);
        }
        v[i]=a;
        float b=__fmul_rn(a,a);
        if(i<4) sq[i]=b;
        else sq[i-4]+=b;
    }
    float sum=((sq[0]+sq[1])+sq[2])+sq[3];
    sums[t]=sum;
    #pragma unroll
    for(int d=256; d>=32; d/=2) {
        __syncthreads();
        if(t<d) sums[t]+=sums[t+d];
    }
    __syncthreads();
    sum=sums[t%32];
    #pragma unroll
    for(int d=16; d; d/=2) sum+=__shfl_xor_sync(0xffffffff,sum,d);
    float inv=rsqrtf(__fmul_rn(sum,1.f/4096)+eps);
    #pragma unroll
    for(int i=0;i<8;++i) {
        int j=4*t+i%4+2048*(i/4);
        at::BFloat16 z(v[i]*inv);
        out[j]=at::BFloat16(float(z)*float(weight[j]));
    }
}

std::tuple<at::Tensor,at::Tensor> norm_host(const at::Tensor& x, const at::Tensor& weight,
                                          const at::Tensor& skip, double eps, bool add) {
    TORCH_CHECK(x.is_cuda() && eps>0);
    for(const auto *t : {&x,&weight,&skip})
        TORCH_CHECK(t->device()==x.device() && t->numel()==4096 && t->is_contiguous()
                    && t->scalar_type()==at::kBFloat16);
    const c10::cuda::CUDAGuard guard(x.device());
    auto y=at::empty_like(x);
    auto r=add ? at::empty_like(x) : at::empty({0},x.options());
    auto kernel=add ? rms4096<true> : rms4096<false>;
    kernel<<<1,512,0,c10::cuda::getCurrentCUDAStream()>>>(
        x.data_ptr<at::BFloat16>(),weight.data_ptr<at::BFloat16>(),skip.data_ptr<at::BFloat16>(),
        r.data_ptr<at::BFloat16>(),y.data_ptr<at::BFloat16>(),float(eps));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {y,r};
}

}  // namespace

TORCH_LIBRARY(glvq_d8_ops, m) {
    m.def("prefill(Tensor codes, Tensor lut, Tensor generators, Tensor offsets, Tensor mu, Tensor log_mu, Tensor scale) -> Tensor");
    m.def("prefill_rotate(Tensor x, Tensor signs, bool inverse) -> Tensor");
    m.def("rotate(Tensor x, Tensor signs, bool inverse, int count=1) -> Tensor");
    m.def("mlp_rotate(Tensor x, Tensor sign, Tensor aux, bool inverse) -> Tensor");
    m.def("sum_rotate(Tensor x, Tensor signs) -> Tensor");
    m.def("norm(Tensor x, Tensor weight, Tensor skip, float eps, bool add) -> (Tensor, Tensor)");
}

TORCH_LIBRARY_IMPL(glvq_d8_ops, CUDA, m) {
    m.impl("prefill", &prefill);
    m.impl("prefill_rotate", &prefill_rotate);
    m.impl("rotate", &rotate_host);
    m.impl("mlp_rotate", &mlp_rotate_host);
    m.impl("sum_rotate", &sum_rotate);
    m.impl("norm", &norm_host);
}
