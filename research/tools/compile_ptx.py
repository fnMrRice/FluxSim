"""Ahead-of-time CUDA source to PTX. Only the build host needs NVRTC."""
from pathlib import Path
import ctypes as C
import os
import sys

root = Path(__file__).resolve().parents[1]
source = root / 'native'
args = sys.argv[1:]
if not args and os.getenv('CUDA_PATH'):
    args = [p for p in (Path(os.environ['CUDA_PATH']) / 'bin').rglob('nvrtc64_*.dll') if '.alt.' not in p.name]
if not args:
    raise SystemExit('Usage: python tools/compile_ptx.py <path to nvrtc64_130_0.dll>')
path = Path(args[0]).resolve(strict=True)
with os.add_dll_directory(str(path.parent)):
    # The isolated Blender Python can suppress the DLL search locations
    # NVRTC uses to locate its matching companion library.
    companion = path.with_name("nvrtc-builtins64_" + path.stem.split("_")[1] + ".dll")
    builtins = C.CDLL(str(companion)) if companion.is_file() else None
    lib = C.CDLL(str(path))
    code = b'\n'.join((source/h).read_bytes() for h in ['common.h','edges.h','volume.h','contact.h'])
    prog = C.c_void_p()
    def check(code):
        if code:
            raise RuntimeError('NVRTC status %s' % code)
    check(lib.nvrtcCreateProgram(C.byref(prog),code,b'fluxsim.cu',0,None,None))
    try:
        flags = (C.c_char_p*3)(b'--std=c++17', b'--gpu-architecture=compute_75', b'--fmad=false')
        rc = lib.nvrtcCompileProgram(prog,len(flags),flags)
        size = C.c_size_t()
        check(lib.nvrtcGetProgramLogSize(prog,C.byref(size)))
        log = C.create_string_buffer(size.value)
        check(lib.nvrtcGetProgramLog(prog,log))
        if log.value:
            print(log.value.decode('utf-8','replace'))
        check(rc)
        check(lib.nvrtcGetPTXSize(prog,C.byref(size)))
        out = C.create_string_buffer(size.value)
        check(lib.nvrtcGetPTX(prog,out))
        target = root/'fluxsim'/'bin'/'flux.ptx'
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(out.value)
        print('CUDA_PTX',target.stat().st_size)
    finally:
        check(lib.nvrtcDestroyProgram(C.byref(prog)))
