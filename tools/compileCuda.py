"""使用指定的 NVIDIA 运行时编译器将 CUDA 源码构建为驱动可加载的 PTX"""

import argparse
import ctypes
import os
from pathlib import Path


def check(status, operation):
    """将编译器错误码与失败的具体操作一并报告"""
    if status:
        raise RuntimeError(f"{operation} returned NVRTC status {status}")


def compileProgram(library, source, output):
    """编译只依赖设备内建函数的内核，失败时输出 NVIDIA 编译器的完整诊断"""
    program = ctypes.c_void_p()
    check(library.nvrtcCreateProgram(ctypes.byref(program), source.read_bytes(), b"bake.cu", 0, None, None),
          "create program")
    try:
        options = (ctypes.c_char_p * 2)(b"--std=c++17", b"--gpu-architecture=compute_75")
        status = library.nvrtcCompileProgram(program, 2, options)
        if status:
            size = ctypes.c_size_t()
            check(library.nvrtcGetProgramLogSize(program, ctypes.byref(size)), "get log size")
            log = ctypes.create_string_buffer(size.value)
            check(library.nvrtcGetProgramLog(program, log), "get log")
            raise RuntimeError(log.value.decode(errors="replace"))

        size = ctypes.c_size_t()
        check(library.nvrtcGetPTXSize(program, ctypes.byref(size)), "get PTX size")
        code = ctypes.create_string_buffer(size.value)
        check(library.nvrtcGetPTX(program, code), "get PTX")
        output.write_bytes(code.value)
    finally:
        library.nvrtcDestroyProgram(ctypes.byref(program))


def main():
    """从命令行读取编译器和路径，将依赖库搜索范围限定在编译器所在目录"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("library", type=Path)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with os.add_dll_directory(str(args.library.resolve().parent)):
        compiler = ctypes.WinDLL(str(args.library.resolve()))
        major, minor = ctypes.c_int(), ctypes.c_int()
        check(compiler.nvrtcVersion(ctypes.byref(major), ctypes.byref(minor)), "read compiler version")
        builtins = args.library.resolve().with_name(f"nvrtc-builtins64_{major.value}{minor.value}.dll")
        loadedBuiltins = ctypes.WinDLL(str(builtins))
        compileProgram(compiler, args.source, args.output)


if __name__ == "__main__":
    main()
