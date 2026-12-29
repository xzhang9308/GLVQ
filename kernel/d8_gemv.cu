// Copyright (c) NTUITIVE. All rights reserved.
// Licensed under the NTUitive Dual License Agreement.
// Non-Commercial Use Only.
// See LICENSE for details.

// Factor the group affine map onto the input before touching any E8P codes.
#include <ATen/ATen.h>
#include <torch/library.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>

namespace {
__global__ void transform128(const float* __restrict__ x, const float* __restrict__ map,
                             signed char* z, float2* stats) {
    int g=blockIdx.x, i=threadIdx.x;
    const float* a=map+g*72;
    const float* v=x+g*128;
    float y=0.f;
    #pragma unroll
    for(int j=0;j<8;j++) y=fmaf(v[(i&~7)+j],a[(i&7)*8+j],y);
    float b=v[i]*a[64+(i&7)], m=fabsf(y);
    __shared__ float2 parts[4];
    #pragma unroll
    for(int j=16;j;j>>=1){
        b+=__shfl_xor_sync(~0u,b,j);
        m=fmaxf(m,__shfl_xor_sync(~0u,m,j));
    }
    if(!(i&31)) parts[i/32]=make_float2(m,b);
    __syncthreads();
    float hi=fmaxf(fmaxf(parts[0].x,parts[1].x),fmaxf(parts[2].x,parts[3].x));
    float scale=fmaxf(hi/127.f,1e-30f);
    if(!i) stats[g]=make_float2(scale,(parts[0].y+parts[1].y)+(parts[2].y+parts[3].y));
    float t=y/scale;
    int h=__float2int_rn(t);
    z[g*256+i]=h;
    z[g*256+i+128]=__float2int_rn((t-h)*127.f);
}

__global__ void factor_dp(const int2* __restrict__ z,const float2* __restrict__ stats,
                          const unsigned short* __restrict__ codes,const int2* __restrict__ table,
                          const float* __restrict__ scales,float* __restrict__ out,int rows) {
    constexpr int R = 8;
    const int g=blockIdx.y, col=threadIdx.x&15;
    int base=g*rows+((blockIdx.x*blockDim.x+threadIdx.x)/16)*R;
    int2 x=z[32*g+col],dx=z[32*g+16+col];
    float2 st=stats[g];
    int sums[R],lo[R];
    // One 128-bit load gives this lane eight rows of 16-bit codes.
    const uint4 block = reinterpret_cast<const uint4*>(codes)[base * 2 + col];
    const unsigned words[4] = {block.x, block.y, block.z, block.w};
    unsigned select = 0;
    #pragma unroll
    for (int k = 0; k < 4; ++k)
        select |= ((col >> k) & 1u) * 255u << (8 * k);

    #pragma unroll
    for (int j = 0; j < R; ++j) {
        unsigned id = (words[j/2] >> (16 * (j%2))) & 65535;
        // Low byte selects the source, bit 15 selects the shift.
        const int4 rep = reinterpret_cast<const int4*>(table)[(id & 255) | ((id >> 7) & 256)];
        unsigned flags = (id >> 8) & 127;
        int m0 = __shfl_sync(~0u, select, flags & 15);
        int m1 = __shfl_sync(~0u, select, (flags >> 4) | ((__popc(flags) & 1) << 3));
        int2 w = make_int2(rep.x ^ ((rep.x ^ rep.z) & m0), rep.y ^ ((rep.y ^ rep.w) & m1));
        sums[j] = __dp4a(x.y, w.y, __dp4a(x.x, w.x, 0));
        lo[j] = __dp4a(dx.y, w.y, __dp4a(dx.x, w.x, 0));
    }
    // Keep one distinct row per lane. Each reduction stage exchanges just
    // the complementary partial, even for a 16-lane group.
    #pragma unroll
    for(int n=R/2;n>0;n>>=1) {
        #pragma unroll
        for(int j=0;j<n;j++){
            int a=sums[j],b=sums[j+n];
            sums[j]=((col&n)?b:a)+__shfl_xor_sync(~0u,(col&n)?a:b,n);
            a=lo[j]; b=lo[j+n];
            lo[j]=((col&n)?b:a)+__shfl_xor_sync(~0u,(col&n)?a:b,n);
        }
    }
    #pragma unroll
    for(int n=R;n<16;n<<=1){
        sums[0]+=__shfl_xor_sync(~0u,sums[0],n);
        lo[0]+=__shfl_xor_sync(~0u,lo[0],n);
    }
    float s=float(sums[0]);
    s=fmaf(float(lo[0]),1.f/127.f,s);
    if(col<R) out[base+col]=scales[base+col]*fmaf(s,st.x,st.y);
}

at::Tensor run(const at::Tensor& input,const at::Tensor& codes,const at::Tensor& table,
               const at::Tensor& map,const at::Tensor& scales) {
    // The input can include several projections stacked along the group axis.
    constexpr int max_width = 32768;
    TORCH_CHECK(input.is_cuda() && input.numel()>0 && input.numel()<=max_width && input.numel()%128==0);
    const c10::cuda::CUDAGuard guard(input.device());
    for(auto a:{&input,&codes,&table,&map,&scales}){
        TORCH_CHECK(a->device()==input.device() && a->is_contiguous() &&
                    reinterpret_cast<uintptr_t>(a->data_ptr())%8==0);
    }
    TORCH_CHECK(reinterpret_cast<uintptr_t>(table.data_ptr())%16==0);
    TORCH_CHECK(reinterpret_cast<uintptr_t>(codes.data_ptr())%16==0);
    const int groups=input.numel()/128;
    TORCH_CHECK(scales.numel()%groups==0 && scales.numel()<=groups*max_width);
    const int rows=scales.numel()/groups;
    TORCH_CHECK(rows>0 && rows%128==0 && codes.numel()==scales.numel()*32 &&
                map.numel()==groups*72 && table.numel()==512*16);
    TORCH_CHECK(input.scalar_type()==at::kFloat && map.scalar_type()==at::kFloat &&
                scales.scalar_type()==at::kFloat && codes.scalar_type()==at::kByte &&
                table.scalar_type()==at::kChar);
    auto z=at::empty({groups,256},table.options());
    auto stats=at::empty({groups,2},input.options());
    auto y=at::empty({groups,rows},input.options());
    auto stream=c10::cuda::getCurrentCUDAStream();
    transform128<<<groups,128,0,stream>>>(input.data_ptr<float>(),map.data_ptr<float>(),
                       z.data_ptr<int8_t>(),(float2*)stats.data_ptr());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    factor_dp<<<dim3(rows/32,groups),64,0,stream>>>(
        reinterpret_cast<const int2*>(z.data_ptr<int8_t>()),
        reinterpret_cast<const float2*>(stats.data_ptr<float>()),
        reinterpret_cast<const unsigned short*>(codes.data_ptr<uint8_t>()),
        reinterpret_cast<const int2*>(table.data_ptr<int8_t>()),
        scales.data_ptr<float>(), y.data_ptr<float>(), rows);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return y;
}
}  // namespace

TORCH_LIBRARY(glvq_d8_gemv, m) {
    m.def("forward(Tensor x, Tensor codes, Tensor table, Tensor mapping, Tensor scales) -> Tensor");
    m.impl("forward", c10::DispatchKey::CUDA, TORCH_FN(run));
}
