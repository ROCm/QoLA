// SPDX-License-Identifier: MIT
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
//
// Thin cpp_itfs entry point for AITER's mha_fwd.

#include "qola_mha_fwd.h"
#include "mha_fwd.h"  // aiter::mha_fwd_args, aiter::mha_fwd()
#if ENABLE_CK
// CK-free builds (ENABLE_CK==0, e.g. the gfx1250 v3-only tier) get
// ck_tile::stream_config from ck_tile_shim.h via aiter_hip_common.h; pulling the
// real header in too would redefine the struct. Mirror mha_fwd.h's guard.
#include "ck_tile/host/stream_config.hpp"
#endif

QOLA_NS_BEGIN

float mha_fwd(const aiter::mha_fwd_args& args, const ck_tile::stream_config& stream_config)
{
    return ::aiter::mha_fwd(args, stream_config);
}

#if FA_WITH_NATIVE_SPLITKV
int mha_fwd_calculate_num_splits(const aiter::mha_fwd_args& args)
{
    return ::aiter::mha_fwd_calculate_num_splits(args);
}

size_t mha_fwd_workspace_size(const aiter::mha_fwd_args& a)
{
    return ::aiter::mha_fwd_workspace_size(a);
}
#endif

#if FA_WITH_SINK
bool mha_fwd_with_sink_asm_supported(const aiter::mha_fwd_args& a)
{
    return ::aiter::mha_fwd_with_sink_asm_supported(a);
}
#endif

QOLA_NS_END
