"""Compile the CUDA branch of step.c to in-memory T4 PTX. No GPU or driver calls."""
import argparse
import ctypes as ct
import hashlib
import os
from pathlib import Path
import re
import sys
from contextlib import nullcontext

HERE = Path(__file__).resolve().parent
DEFAULT_LIB = HERE.parents[2] / ".runtime/cuda/nvidia/cuda_nvrtc/bin"


def select_library(path):
    path = path.expanduser().resolve()
    if path.is_dir():
        choices = [p for p in path.glob("nvrtc64_*.dll") if ".alt." not in p.name]
        if len(choices) != 1:
            raise ValueError(f"Found {len(choices)} NVRTC DLLs in {path}. Use --lib FILE.")
        return choices[0]
    if not path.is_file():
        raise FileNotFoundError(f"NVRTC library not found at {path}. Use --lib FILE.")
    return path


def compile_ptx(lib, source, cubin=False, sm='75'):
    program = ct.c_void_p
    strings = ct.POINTER(ct.c_char_p)

    def bind(name, *args, result=ct.c_int):
        fn = getattr(lib, "nvrtc" + name)
        fn.argtypes, fn.restype = args, result
        return fn

    error = bind("GetErrorString", ct.c_int, result=ct.c_char_p)
    version = bind("Version", ct.POINTER(ct.c_int), ct.POINTER(ct.c_int))
    create = bind("CreateProgram", ct.POINTER(program), ct.c_char_p, ct.c_char_p,
                  ct.c_int, strings, strings)
    compile_program = bind("CompileProgram", program, ct.c_int, strings)
    destroy = bind("DestroyProgram", ct.POINTER(program))

    def check(rc):
        if rc:
            raise RuntimeError(error(rc).decode(errors="replace"))

    def get_bytes(name):
        size = ct.c_size_t()
        check(bind("Get" + name + "Size", program, ct.POINTER(ct.c_size_t))(p, ct.byref(size)))
        buf = ct.create_string_buffer(size.value)
        check(bind("Get" + name, program, ct.POINTER(ct.c_char))(p, buf))
        return buf.value  # Skip the terminating NUL.

    major, minor = ct.c_int(), ct.c_int()
    check(version(ct.byref(major), ct.byref(minor)))
    # NVRTC 12.6 calls LoadLibrary by basename, outside Python's DLL search policy.
    # Preload the matching sibling rather than mutating PATH or trusting the CWD.
    if os.name == "nt":
        builtins = Path(lib._name).with_name(f"nvrtc-builtins64_{major.value}{minor.value}.dll")
        if builtins.exists():
            _builtins_handle = ct.CDLL(str(builtins))
    print(f"NVRTC {major.value}.{minor.value} | WindLab -> {'sm' if cubin else 'compute'}_{sm}")
    p = program()
    check(create(ct.byref(p), source, b"step.c", 0, None, None))
    try:
        args=[b'--fmad=false',f"--gpu-architecture={'sm' if cubin else 'compute'}_{sm}".encode(), b'--std=c++14']
        if cubin:args.append(b'--ptxas-options=-v')
        options = (ct.c_char_p * len(args))(*args)
        rc = compile_program(p, len(options), options)
        log = get_bytes("ProgramLog")
        if log.strip():
            print(log.decode(errors="replace").strip(), file=sys.stderr)
        check(rc)
        if not cubin:return get_bytes("PTX")
        n=ct.c_size_t()
        check(bind("GetCUBINSize",program,ct.POINTER(ct.c_size_t))(p,ct.byref(n)))
        buf=ct.create_string_buffer(n.value)
        check(bind("GetCUBIN",program,ct.c_char_p)(p,buf))
        return buf.raw,log.decode(errors='replace')
    finally:
        check(destroy(ct.byref(p)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lib", type=Path, default=DEFAULT_LIB,
                        help="NVRTC shared library file or directory containing its Windows DLL")
    args = parser.parse_args()
    try:
        path = select_library(args.lib)
        from .codegen import Options,source as generate
        source = generate(Options(q=19,les=True,x="characteristic",y="slip",sponge=True)).encode()
        # nvrtc-builtins is loaded during compilation, so keep the directory active.
        with os.add_dll_directory(str(path.parent)) if os.name == "nt" else nullcontext():
            ptx = compile_ptx(ct.CDLL(str(path)), source)
        if not re.search(rb"(?m)^[ \t]*\.target\s+sm_75\b", ptx):
            raise RuntimeError("Expected .target sm_75 in PTX")
        if not re.search(rb"(?m)^[ \t]*\.visible\s+\.entry\s+advance\s*\(", ptx):
            raise RuntimeError("No visible, unmangled advance kernel in PTX")
    except (AttributeError, OSError, RuntimeError, ValueError) as exc:
        parser.error(str(exc))
    print(f"PASS | .target sm_75 | .visible .entry advance | {len(ptx)} PTX bytes")
    print("step.c SHA256", hashlib.sha256(source).hexdigest())
    print("PTX SHA256   ", hashlib.sha256(ptx).hexdigest())


if __name__ == "__main__":
    main()
