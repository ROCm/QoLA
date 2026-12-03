// SPDX-License-Identifier: MIT
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
//
// QoLA cpp_itfs wrapper for AITER's mha_fwd kernel.
//
// No include guard: a consumer usiung several QoLA builds from one TU may include this header
// again with QOLA_NAMESPACE redefined each time, to declare the entry points in each namespace.
//
// Declarations only: the parameter types are forward-declared in qola_aiter_types.h, so this
// header does not drag in AITER / CK (and can sit in one TU next to qola_mha_bwd.h).
// Include AITER's mha_fwd.h yourself  to construct aiter::mha_fwd_args / ck_tile::stream_config.
#include <cstddef>

#include "qola_common.h"
#include "qola_aiter_types.h"

QOLA_NS_BEGIN

__attribute__((visibility("default")))
float mha_fwd(const aiter::mha_fwd_args& args, const ck_tile::stream_config& stream_config);

#if FA_WITH_NATIVE_SPLITKV
__attribute__((visibility("default")))
int mha_fwd_calculate_num_splits(const aiter::mha_fwd_args& args);

__attribute__((visibility("default"))) size_t mha_fwd_workspace_size(const aiter::mha_fwd_args& a);
#endif

#if FA_WITH_SINK
__attribute__((visibility("default")))
bool mha_fwd_with_sink_asm_supported(const aiter::mha_fwd_args& a);
#endif

QOLA_NS_END
