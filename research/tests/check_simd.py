"""Native CPU regression and kernel-only throughput. Uses Blender Python + NumPy."""
from pathlib import Path
from time import perf_counter
import sys
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'fluxsim'))
import cpu

rng = np.random.default_rng(1789)
caps = cpu.dll().flux_cpu_caps()
paths = [k for k,mask in cpu.LEVELS.items() if not mask or caps & mask]
print("CPU_CAPABILITIES",caps,paths, "automatic",cpu.select_isa('AUTO'))
for side in (2, 3, 5, 13, 40, 161):
    n = side**2
    idx = np.arange(n, dtype=np.int32).reshape(side,side)
    pairs = []
    for a,b in [(idx[1:],idx[:-1]), (idx[:,1:],idx[:,:-1]), (idx[1:,1:],idx[:-1,:-1]),
                (idx[1:,:-1],idx[:-1,1:]), (idx[2:],idx[:-2]), (idx[:,2:],idx[:,:-2])]:
        pairs.append(np.column_stack((a.ravel(), b.ravel())))
    pairs = np.concatenate(pairs)
    order, offsets = cpu.ordering(n,pairs)
    pairs = np.ascontiguousarray(pairs[order])
    m = len(pairs)
    rest = np.ones(m, np.float32)
    w = rng.random(n,dtype=np.float32)
    w[::7] = 0.
    pos = np.column_stack((idx.ravel()%side,idx.ravel()//side,np.zeros(n))).astype(np.float32)
    pos += .2*rng.random((n,3),dtype=np.float32)
    pos[1] = pos[0]
    for algorithm in ['PBD','XPBD']:
        alpha = rng.random(m,dtype=np.float32) if algorithm=='XPBD' else np.zeros(m, np.float32)
        coeff = np.column_stack((.6 / np.maximum(.01, w[pairs[:,0]]+w[pairs[:,1]]+alpha),alpha))
        coeff[::53,0] = 0.
        reference = None
        for key in [*paths, 'AUTO']:
            b = cpu.Backend(pairs,offsets,w,key)
            x = pos.copy()
            b.solve(x,rest,coeff,5)
            if reference is None:
                reference = x.copy()
            np.testing.assert_array_equal(x[w==0],pos[w==0])
            error = np.max(np.abs(x-reference))
            assert np.isfinite(x).all() and error < 1.e-4, (key,side,algorithm,error)
            if side == 161:
                timings=[]
                for _ in range(24):
                    np.copyto(x,pos)
                    t0 = perf_counter()
                    b.solve(x,rest,coeff,5)
                    timings.append(1000.*(perf_counter()-t0))
                print('CPU_BENCH',algorithm,key,'edges=%d med_ms=%.4f error=%.8f'%(m,np.median(timings[4:]),error))
    for request,bit in cpu.LEVELS.items():
        if not bit or caps & bit:
            continue
        b = cpu.Backend(pairs,offsets,w,request)
        assert b.isa == cpu.select_isa('AUTO') and b.isa != request
        pointers = [a.ctypes.data for a in (pairs,w,pos,rest,coeff,b.lam)]
        status = cpu.dll().flux_project_simd(bit,n,m,1,*pointers,len(offsets)-1,offsets.ctypes.data)
        assert status == -3, status
        if side == 161:
            print('UNSUPPORTED_GUARD',request,'fallback',b.isa,'native status',status)
print('SIMD_OK')
