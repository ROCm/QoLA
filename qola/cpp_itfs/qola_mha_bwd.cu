// SPDX-License-Identifier: MIT
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
//
// Thin cpp_itfs entry point for AITER's mha_bwd.

#include "qola_mha_bwd.h"
#include "mha_bwd.h"  // aiter::mha_bwd_args, aiter::mha_bwd()
#if ENABLE_CK
// CK-full build: pull stream_config from the real Composable Kernel headers.
// When ENABLE_CK=0 (asm-v3-only build, e.g. gfx1250) ck_tile::stream_config is
// already provided by ck_tile_shim.h via mha_bwd.h -> aiter_hip_common.h, and
// the CK include path is not on the compile line.
#include "fmha_bwd.hpp"  // fmha_bwd_traits, fmha_bwd_launcher
#include "ck_tile/host/stream_config.hpp"
#endif

QOLA_NS_BEGIN

float mha_bwd(const aiter::mha_bwd_args& args, const ck_tile::stream_config& stream_config)
{
    return ::aiter::mha_bwd(args, stream_config);
}

#if ENABLE_CK
size_t mha_bwd_workspace_size(const fmha_bwd_traits& traits)
{
    return ::fmha_bwd_launcher(traits).workspace_size;
}
#endif

QOLA_NS_END
