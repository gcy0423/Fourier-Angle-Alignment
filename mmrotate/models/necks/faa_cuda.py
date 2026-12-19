"""CUDA inference operators compatible with the original FAA checkpoints."""

import ctypes as ct
import math
import sys
from functools import lru_cache
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from mmdet.models.necks.fpn import FPN

from ..builder import ROTATED_NECKS, ROTATED_HEADS
from ..roi_heads.bbox_heads.faa_head import FAAHead
from .faafusion import FAAFusion, FAAFusionFPN


def _nvrtc():
    # PyTorch 1.13 wheels and conda installations use different library names.
    paths = [Path(sys.prefix) / 'lib/libnvrtc.so']
    paths.extend((Path(torch.__file__).parent / 'lib').glob('libnvrtc*.so.*'))
    for path in paths:
        if 'builtins' not in path.name and path.is_file():
            return ct.CDLL(str(path))
    return ct.CDLL('libnvrtc.so.11.2')


def _check(code, operation):
    if code:
        raise RuntimeError(f'FAA CUDA {operation} failed (status {code})')


@lru_cache(None)
def _kernels(device):
    nv = _nvrtc()
    driver = ct.CDLL('libcuda.so.1')
    major, minor = torch.cuda.get_device_capability(device)
    arch = f'--gpu-architecture=compute_{major}{minor}'.encode()
    options = (ct.c_char_p * 2)(arch, b'--fmad=false')
    program = ct.c_void_p()
    _check(
        nv.nvrtcCreateProgram(
            ct.byref(program), _SRC.encode(), b'faa_inference.cu', 0, None, None
        ),
        'create',
    )
    size = ct.c_size_t()
    try:
        if nv.nvrtcCompileProgram(program, len(options), options):
            _check(nv.nvrtcGetProgramLogSize(program, ct.byref(size)), 'log size')
            log = ct.create_string_buffer(size.value)
            _check(nv.nvrtcGetProgramLog(program, log), 'log')
            raise RuntimeError(log.value.decode())
        _check(nv.nvrtcGetPTXSize(program, ct.byref(size)), 'PTX size')
        ptx = ct.create_string_buffer(size.value)
        _check(nv.nvrtcGetPTX(program, ptx), 'PTX')
    finally:
        nv.nvrtcDestroyProgram(ct.byref(program))

    module = ct.c_void_p()
    _check(driver.cuModuleLoadData(ct.byref(module), ptx), 'load')
    functions = {}
    for name in _NAMES:
        func = ct.c_void_p()
        _check(driver.cuModuleGetFunction(ct.byref(func), module, name.encode()), name)
        functions[name] = func

    def launch(name, threads, *args):
        # Elementwise neck kernels have 64 items per spatial location. When
        # both sides are odd use full 64-thread blocks, never a partial tail.
        block = 128 if threads % 128 == 0 else 64
        if threads % block:
            raise ValueError(f'Invalid FAA launch size for {name}: {threads}')
        vals = [ct.c_void_p(t.data_ptr()) if torch.is_tensor(t) else ct.c_int(t) for t in args]
        params = (ct.c_void_p * len(vals))(*(ct.addressof(v) for v in vals))
        stream = ct.c_void_p(torch.cuda.current_stream(device).cuda_stream)
        _check(
            driver.cuLaunchKernel(
                functions[name], threads // block, 1, 1, block, 1, 1, 0, stream, params, None
            ),
            name,
        )

    return launch


_SRC = r"""

// Each real 7-point horizontal transform contributes four complex numbers.
// c1..3 and s1..3 are cos and sin of 2*pi*k/7, rounded to float32.
__device__ __forceinline__ void dot7(float x, float a, float b, float c,
                                     float d, float e, float f,
                                     float* r, float* j) {
    const float c1 = 0.62348980f, c2 = -0.22252093f, c3 = -0.90096885f;
    const float s1 = 0.7818315f, s2 = 0.9749279f, s3 = 0.43388373f;
    float A = a+f, B = b+e, C = c+d;
    float D = a-f, E = b-e, F = c-d;
    r[0] = x + A + B + C;
    r[1] = fmaf(C,c3,fmaf(B,c2,fmaf(A,c1,x)));
    r[2] = fmaf(C,c1,fmaf(B,c3,fmaf(A,c2,x)));
    r[3] = fmaf(C,c2,fmaf(B,c1,fmaf(A,c3,x)));
    j[1] = fmaf(F,s3,fmaf(E,s2,D*s1));
    j[2] = fmaf(F,-s1,fmaf(E,-s3,D*s2));
    j[3] = fmaf(F,s2,fmaf(E,-s1,D*s3));
}


__device__ __forceinline__ float amplitude(float x, float y) {
    return hypotf(x*(1.f/7.f),y*(1.f/7.f));
}

// Keep the lowest original flattened index in case of ties.
struct Peak {
    float value;
    int idx;
    __device__ void add(float val, int pos) {
        if (val > value || (val == value && pos < idx)) {
            value = val;
            idx = pos;
        }
    }
};

// The original neck applies fftshift to the spectrum but keeps the unshifted
// buffers. Reproduce that mapping for both members of each conjugate pair.
__device__ __forceinline__ void neck_score(Peak& p, int y, int x, float value,
                                           const float* rho) {
    int a = ((y+3)%7)*7 + (x+3)%7;
    int b = ((10-y)%7)*7 + (10-x)%7;
    if (a) p.add(value*rho[a-1], a-1);
    if (b) p.add(value*rho[b-1], b-1);
}

__device__ __forceinline__ void second7(float2* v, float* amp) {
    float r[4], j[4], u[4], t[4];
    dot7(v[0].x,v[1].x,v[2].x,v[3].x,v[4].x,v[5].x,v[6].x,r,j);
    dot7(v[0].y,v[1].y,v[2].y,v[3].y,v[4].y,v[5].y,v[6].y,u,t);
    amp[0] = amplitude(r[0],u[0]) + 1.e-8f;
    #pragma unroll
    for (int a=1;a<=3;++a) {
        amp[a] = amplitude(r[a]+t[a],u[a]-j[a]) + 1.e-8f;
        amp[7-a] = amplitude(r[a]-t[a],u[a]+j[a]) + 1.e-8f;
    }
}

// One block evaluates 32 adjacent valid 7x7 patches per projected channel.
// The real-input fft2 in the checkpoint's environment transforms y first.
__device__ __forceinline__ void pick_windows(const float* x, const float* rho, int* ids,
                                            int h, int w, int tiles) {
    __shared__ float2 buf[4][38];
    __shared__ Peak best[4][32];
    const int tid=threadIdx.x, lane=tid%32, k=tid/32;
    const int row=blockIdx.x/tiles, x0=blockIdx.x%tiles*32;
    const int c=row/(h-6), y=row%(h-6);
    const int off=(c*h+y)*w+x0;
    if(tid<38) {
        float r[4]={}, j[4]={};
        if(x0+tid<w) {
            const float* a=x+off+tid;
            dot7(a[0],a[w],a[2*w],a[3*w],a[4*w],a[5*w],a[6*w],r,j);
        }
        #pragma unroll
        for(int t=0;t<4;++t) buf[t][tid]=make_float2(r[t],-j[t]);
    }
    __syncthreads();
    float2 v[7];
    #pragma unroll
    for(int a=0;a<7;++a) v[a]=buf[k][lane+a];
    float mag[7];
    second7(v,mag);
    Peak top={-1.f,0};
    #pragma unroll
    for(int a=0;a<7;++a) neck_score(top,k,a,mag[a],rho);
    best[k][lane]=top;
    __syncthreads();
    if(k==0 && x0+lane<w-6) {
        #pragma unroll
        for(int t=1;t<4;++t) top.add(best[t][lane].value,best[t][lane].idx);
        ids[row*(w-6)+x0+lane]=top.idx;
    }
}

// Preserve constant folding for the original 1024x1024 inference path.
extern "C" __global__ void neck_pick(const float* x, const float* rho, int* ids) {
    pick_windows(x,rho,ids,256,256,8);
}

extern "C" __global__ void neck_pick_hw(const float* x, const float* rho, int* ids,
                                      int h, int w, int tiles) {
    pick_windows(x,rho,ids,h,w,tiles);
}

// FAA Head uses a different transform order and its stored 7x4 frequency grid.
extern "C" __global__ void roi_pick(const float* x, const float* rho, int* ids) {
    int tid=threadIdx.x;
    __shared__ float2 rows[32*7*4];
    #pragma unroll
    for (int z=tid;z<32*7;z+=128) {
        const float* a=x+(blockIdx.x*224+z)*7;
        float r[4],j[4];
        dot7(a[0],a[1],a[2],a[3],a[4],a[5],a[6],r,j);
        j[0]=0.f;
        #pragma unroll
        for(int k=0;k<4;++k) rows[z*4+k]=make_float2(r[k],-j[k]);
    }
    __syncthreads();
    const int ch=tid/4,k=tid%4;
    float2 v[7];
    #pragma unroll
    for(int a=0;a<7;++a) v[a]=rows[ch*28+4*a+k];
    float mag[7];
    second7(v,mag);
    Peak top={-1.f,0};
    #pragma unroll
    for(int a=0;a<7;++a) {
        int p=a*4+k;
        if(p!=24) {
            int index=p-(p>24);
            top.add(mag[a]*rho[index],index);
        }
    }
    #pragma unroll
    for(int step=2;step>0;step/=2) {
        float val=__shfl_xor_sync(0xffffffff,top.value,step,4);
        int pos=__shfl_xor_sync(0xffffffff,top.idx,step,4);
        top.add(val,pos);
    }
    if(k==0) ids[blockIdx.x*32+ch]=top.idx;
}

__device__ __forceinline__ float sample(const float* x, int4 d, float4 w) {
    float s = x[d.x]*w.x;
    s = fmaf(x[d.y],w.y,s);
    s = fmaf(x[d.z],w.z,s);
    return fmaf(x[d.w],w.w,s);
}

// The pair index is shared by up to 49 output pixels.
extern "C" __global__ void pairs(const int* lo, const int* hi, const int* table, int* index) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    index[i]=table[lo[i]*48+hi[i]]*49;
}

__device__ __forceinline__ void fold_windows(const float* x, const int* index,
      const int4* offset, const float4* weight, float* out, int height, int width) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    const int c=i/(height*width), y=i/width%height, col=i%width;
    int count=0;
    float total=0.f;
    // Iterate over valid patch origins in the same order as col2im.
    #pragma unroll 1
    for(int j=6;j>=0;--j) {
        int a=y-j;
        if ((unsigned)a>=(unsigned)(height-6)) continue;
        #pragma unroll
        for(int k=6;k>=0;--k) {
            int b=col-k;
            if ((unsigned)b>=(unsigned)(width-6)) continue;
            int p=(c*(height-6)+a)*(width-6)+b;
            int entry=index[p]+j*7+k;
            float4 w=weight[entry];
            if(w.x!=0.f) total+=sample(x+(c*height+a)*width+b,offset[entry],w);
            ++count;
        }
    }
    out[i]=total/(count+1.e-8f);
}

extern "C" __global__ void rotate_fold(const float* x, const int* index,
      const int4* offset, const float4* weight, float* out) {
    fold_windows(x,index,offset,weight,out,256,256);
}

extern "C" __global__ void rotate_fold_hw(const float* x, const int* index,
      const int4* offset, const float4* weight, float* out, int h, int w) {
    fold_windows(x,index,offset,weight,out,h,w);
}

extern "C" __global__ void roi_align(const float* x,const int* idx,
      const int4* offset,const float4* weight,const float* gamma,float* out) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    const int p=i/49, entry=idx[p]*49+i%49;
    out[i]=x[i]+gamma[0]*sample(x+p*49,offset[entry],weight[entry]);
}

extern "C" __global__ void merge(const float4* low, const float4* up,
        const float4* recon, const float* scale, float4* out) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    float4 a=low[i], b=up[i], c=recon[i];
    float s=scale[0];
    out[i]=make_float4(a.x+(s*c.x+b.x),a.y+(s*c.y+b.y),
                       a.z+(s*c.z+b.z),a.w+(s*c.w+b.w));
}
"""
_NAMES = ('neck_pick', 'rotate_fold', 'neck_pick_hw', 'rotate_fold_hw',
          'roi_pick', 'roi_align', 'merge', 'pairs')


def _eligible(m, x):
    return (
        not m.training
        and not torch.is_grad_enabled()
        and sys.platform == 'linux'
        and not torch.is_autocast_enabled()
        and x.is_cuda
        and x.dtype == torch.float32
        and torch.cuda.get_device_capability(x.device) == (8, 6)
    )


def _lookup(rotate, theta, stride):
    # Sample the original 49 basis images to preserve the original geometry,
    # affine rounding, interpolation weights, and boundary convention.
    basis = torch.eye(49, device=theta.device, dtype=torch.float32).view(1, 49, 7, 7)
    coeff = rotate(basis.expand(len(theta), -1, -1, -1).contiguous(), theta)
    coeff = coeff.flatten(2).transpose(1, 2)
    loc = torch.arange(49, device=theta.device)
    index = torch.where(coeff != 0, loc, 49).topk(4, dim=2, largest=False).values
    weights = F.pad(coeff, (0, 1)).gather(2, index)
    valid = index.clamp_max(48)
    offsets = (valid // 7 * stride + valid % 7).int()
    return offsets.contiguous(), weights.contiguous()


class _RuntimeTables:
    _table = None

    def _check_mask(self, expected_size, excluded):
        # The original two heads use different masks. Never silently substitute
        # another checkpoint's grid, including a corrected grid.
        f = self.fam if hasattr(self, 'fam') else self
        expected = torch.arange(expected_size, device=f.mask_flat.device) != excluded
        torch.testing.assert_close(f.mask_flat, expected, atol=0, rtol=0)

    def _first_check(self, fast, reference):
        try:
            torch.testing.assert_close(fast, reference, rtol=0, atol=0)
        except Exception:
            self._table = None
            raise

    def _load_from_state_dict(self, *args, **kwargs):
        self._table = None
        return super()._load_from_state_dict(*args, **kwargs)

    def _apply(self, fn):
        self._table = None
        return super()._apply(fn)


class FAAFusionCUDA(_RuntimeTables, FAAFusion):
    """Per-channel valid windows and original bilinear high-level features."""

    def _table_for(self, x):
        width = x.size(-1)
        table = self._table
        if table is None or table[0].device != x.device:
            self._check_mask(49, 0)
            angles = self.valid_thetas.remainder(math.pi)
            delta = (angles[:, None] - angles[None, :]).flatten()
            angles, inverse = torch.unique(delta, return_inverse=True)
            offsets, weights = _lookup(self._rotate_spatial_patch, angles, width)
            table = (inverse.int().contiguous(), offsets, weights, width)
            self._table = table
        elif width != table[3]:
            # Only the row stride changes. Keep a single table even for a
            # stream of images with many different aspect ratios.
            mapping, offsets, weights, stride = table
            rows = offsets // stride
            offsets = offsets + rows * (width - stride)
            table = (mapping, offsets, weights, width)
            self._table = table
        return table[:3]

    def estimate(self, x):
        if (x.ndim != 4 or x.shape[:2] != (1, 64) or min(x.shape[-2:]) < 7
                or x.numel() > 2**31 - 1 or not x.is_cuda or x.dtype != torch.float32):
            raise ValueError('Expected [1,64,H,W] FP32 CUDA projection with H,W >= 7')
        h, w = x.shape[-2:]
        ids = x.new_empty((64, h - 6, w - 6), dtype=torch.int32)
        run = _kernels(x.device)
        if (h, w) == (256, 256):
            run('neck_pick', 64 * 250 * 8 * 128, x.contiguous(), self.valid_rhos, ids)
        else:
            tiles = (w - 6 + 31) // 32
            run('neck_pick_hw', 64 * (h - 6) * tiles * 128,
                x.contiguous(), self.valid_rhos, ids, h, w, tiles)
        return ids

    def align(self, low, high):
        if low.shape != high.shape or low.device != high.device:
            raise ValueError('Projected FAA features must have the same shape and device')
        a, b = self.estimate(low), self.estimate(high)
        out = torch.empty_like(high, memory_format=torch.contiguous_format)
        mapping, offsets, weights = self._table_for(low)
        ids = torch.empty_like(a)
        run = _kernels(low.device)
        run('pairs', ids.numel(), a, b, mapping, ids)
        h, w = high.shape[-2:]
        if (h, w) == (256, 256):
            run('rotate_fold', out.numel(), high.contiguous(), ids, offsets, weights, out)
        else:
            run('rotate_fold_hw', out.numel(), high.contiguous(), ids, offsets, weights, out, h, w)
        return out

    def forward(self, x_high, x_low):
        if (
            not _eligible(self, x_low)
            or self.m != 7
            or self.c_mid != 64
            or x_low.ndim != 4 or x_low.shape[:2] != (1, 256)
            or x_high.ndim != 4 or x_high.shape[:2] != (1, 256)
            or min(x_low.shape[-2:]) < 7
            or x_low.numel() // 4 > 2**31 - 1
            or x_high.device != x_low.device
            or x_high.dtype != x_low.dtype
            or not x_low.is_contiguous()
            or x_low.data_ptr() % 16
            or x_high.data_ptr() % 16
            or self.layer_scale.dtype != torch.float32
            or self.eps != 1e-8
            or self.valid_rhos.numel() != 48
            or self.valid_rhos.dtype != torch.float32
            or self.valid_thetas.numel() != 48
        ):
            return super().forward(x_high, x_low)
        with torch.cuda.device(x_low.device):
            first = self._table is None or self._table[0].device != x_low.device
            up = x_high
            if x_high.shape[-2:] != x_low.shape[-2:]:
                up = F.interpolate(
                    x_high, size=x_low.shape[-2:], mode='bilinear', align_corners=False
                )
            lo, hi = self.proj_low(x_low), self.proj_high(up)
            aligned = self.align(lo, hi)
            recon = self.recon(aligned)
            result = torch.empty_like(x_low, memory_format=torch.contiguous_format)
            _kernels(x_low.device)(
                'merge',
                result.numel() // 4,
                x_low,
                up.contiguous(),
                recon.contiguous(),
                self.layer_scale,
                result,
            )
            if first:
                self._first_check(result, super().forward(x_high, x_low))
            return result


@ROTATED_NECKS.register_module()
class FAAFusionFPNCUDA(FAAFusionFPN):
    def __init__(
        self,
        in_channels,
        out_channels,
        num_outs,
        fusion_modes,
        start_level=0,
        end_level=-1,
        add_extra_convs=False,
        relu_before_extra_convs=False,
        no_norm_on_lateral=False,
        conv_cfg=None,
        norm_cfg=None,
        act_cfg=None,
        upsample_cfg=dict(mode='nearest'),
        init_cfg=dict(type='Xavier', layer='Conv2d', distribution='uniform'),
        fam_cfg=None,
    ):
        FPN.__init__(
            self,
            in_channels,
            out_channels,
            num_outs,
            start_level=start_level,
            end_level=end_level,
            add_extra_convs=add_extra_convs,
            relu_before_extra_convs=relu_before_extra_convs,
            no_norm_on_lateral=no_norm_on_lateral,
            conv_cfg=conv_cfg,
            norm_cfg=norm_cfg,
            act_cfg=act_cfg,
            upsample_cfg=upsample_cfg,
            init_cfg=init_cfg,
        )
        if len(fusion_modes) != self.backbone_end_level - self.start_level - 1 or any(
            m not in ('add', 'faa') for m in fusion_modes
        ):
            raise ValueError('Invalid FAA fusion modes')
        self.fusion_modes = fusion_modes
        opts = dict(m=7, c_mid=64) if fam_cfg is None else fam_cfg
        self.fam_modules = nn.ModuleList(
            FAAFusionCUDA(**opts) if m == 'faa' else None for m in fusion_modes
        )


@ROTATED_HEADS.register_module()
class FAAHeadCUDA(_RuntimeTables, FAAHead):
    """Keep the 256 independent rotations, gamma and original shared FCs."""

    def estimate(self, x):
        if (
            x.shape[1:] != (256, 7, 7)
            or not 0 < len(x) <= 4096
            or not x.is_cuda
            or x.dtype != torch.float32
        ):
            raise ValueError('Expected [N,256,7,7] FP32 CUDA RoIs')
        ids = x.new_empty((len(x), 256), dtype=torch.int32)
        _kernels(x.device)('roi_pick', len(x) * 256 * 4, x.contiguous(), self.fam.valid_rhos, ids)
        return ids

    def forward(self, x):
        f = self.fam
        if (
            not _eligible(self, x)
            or self.with_avg_pool
            or not f.return_aligned
            or not 0 < len(x) <= 4096
            or x.shape[1:] != (256, 7, 7)
            or self.gamma.dtype != torch.float32
            or f.eps != 1e-8
            or f.valid_rhos.numel() != 27
            or f.valid_rhos.dtype != x.dtype
            or f.valid_thetas.numel() != 27
        ):
            return super().forward(x)
        with torch.cuda.device(x.device):
            first = self._table is None or self._table[0].device != x.device
            if first:
                self._check_mask(28, 24)
                self._table = _lookup(f._rotate_images, f.valid_thetas, 7)
            ids = self.estimate(x)
            out = torch.empty_like(x, memory_format=torch.contiguous_format)
            _kernels(x.device)(
                'roi_align', out.numel(), x.contiguous(), ids, *self._table, self.gamma, out
            )
            feat = out.flatten(1)
            for fc in self.shared_fcs:
                feat = self.relu(fc(feat))
            result = (
                self.fc_cls(feat) if self.with_cls else None,
                self.fc_reg(feat) if self.with_reg else None,
            )
            if first:
                self._first_check(result, super().forward(x))
            return result
