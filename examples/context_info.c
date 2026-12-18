/*
 * MODULE:     context_info
 * AUTHOR(S):  Yann Chemin
 * PURPOSE:    Smallest libsam3cl program: open an OpenCL context on the
 *             default device and print the library version, the device and
 *             the profile chosen for it. Checks that the headers, the
 *             pkg-config file and the shared library are installed.
 *
 * SPDX-License-Identifier: Unlicense
 */

#include <stdio.h>

#include <sam3cl.h>

int main(void)
{
    char err[1024];
    sam3cl_ctx *ctx;

    /* NULL options: first GPU that builds the kernels, profile auto. */
    ctx = sam3cl_ctx_create(NULL, err, sizeof err);
    if (!ctx) {
        fprintf(stderr, "sam3cl: %s\n", err);
        return 1;
    }
    printf("sam3cl %s on %s (%s), profile %s: %s\n", sam3cl_version(),
           sam3cl_ctx_device_name(ctx), sam3cl_ctx_platform_name(ctx),
           sam3cl_profile_name(sam3cl_ctx_profile(ctx)),
           sam3cl_ctx_profile_reason(ctx));
    sam3cl_ctx_destroy(ctx);
    return 0;
}
