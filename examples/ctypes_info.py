#!/usr/bin/env python3
# SPDX-License-Identifier: Unlicense
"""Call libsam3cl from Python through ctypes.

MODULE:     ctypes_info.py
AUTHOR(S):  Yann Chemin
PURPOSE:    Print the libsam3cl version and open an OpenCL context on the
            default device, without a Python binding. Only opaque handles
            and strings cross the boundary, so no C structure is declared.
"""

import ctypes
import sys


def load_library(name="libsam3cl.so.0"):
    """Load libsam3cl and declare the functions this example uses.

    :param name: Shared library name or path.
    :return: The loaded library.
    :rtype: ctypes.CDLL
    """
    lib = ctypes.CDLL(name)
    lib.sam3cl_version.restype = ctypes.c_char_p
    lib.sam3cl_ctx_create.restype = ctypes.c_void_p
    lib.sam3cl_ctx_create.argtypes = [
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.c_size_t,
    ]
    lib.sam3cl_ctx_destroy.argtypes = [ctypes.c_void_p]
    lib.sam3cl_ctx_device_name.restype = ctypes.c_char_p
    lib.sam3cl_ctx_device_name.argtypes = [ctypes.c_void_p]
    lib.sam3cl_ctx_profile.argtypes = [ctypes.c_void_p]
    lib.sam3cl_profile_name.restype = ctypes.c_char_p
    lib.sam3cl_profile_name.argtypes = [ctypes.c_int]
    return lib


def main():
    """Open a context, print the device and profile, and close it.

    :return: Exit status.
    :rtype: int
    """
    lib = load_library()
    err = ctypes.create_string_buffer(1024)
    ctx = lib.sam3cl_ctx_create(None, err, len(err))
    if not ctx:
        sys.stderr.write(f"sam3cl: {err.value.decode()}\n")
        return 1
    try:
        profile = lib.sam3cl_profile_name(lib.sam3cl_ctx_profile(ctx))
        print(
            f"sam3cl {lib.sam3cl_version().decode()} on "
            f"{lib.sam3cl_ctx_device_name(ctx).decode()}, "
            f"profile {profile.decode()}"
        )
    finally:
        lib.sam3cl_ctx_destroy(ctx)
    return 0


if __name__ == "__main__":
    sys.exit(main())
