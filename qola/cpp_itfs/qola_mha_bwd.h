// SPDX-License-Identifier: MIT
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
//
// QoLA cpp_itfs wrapper for AITER's mha_bwd kernel.
//
// No include guard: a consumer usiung several QoLA builds from one TU may include this header
// again with QOLA_NAMESPACE redefined each time, to declare the entry points in each namespace.
//
// Declarations only: the parameter types are forward-declared in qola_aiter_types.h, so this
// header does not drag in AITER / CK (and can sit in one TU next to qola_mha_fwd.h).
// Include AITER's mha_bwd.h yourself  to construct aiter::mha_bwd_args / ck_tile::stream_config.
#include <cstddef>

#include "qola_common.h"
#include "qola_aiter_types.h"

QOLA_NS_BEGIN

__attribute__((visibility("default")))
float mha_bwd(const aiter::mha_bwd_args& args, const ck_tile::stream_config& stream_config);

#if ENABLE_CK
// Device workspace bytes the CK (v2) bwd path needs for its launcher metadata and
// dq_acc accumulator, computed host-side from the traits (no kernel launch).
// Exposed so ahead-of-time callers can reserve the buffer their workspace_alloc
// callback carves from: the underlying fmha_bwd_launcher symbol is forced local by
// QoLA's export script, so this query must be evaluated inside the QoLA library.
// CK-free builds (ENABLE_CK==0, e.g. the gfx1250 v3-only tier) have no v2 launcher
// and no fmha_bwd_traits, so the query is gated out alongside its dependencies.
__attribute__((visibility("default")))
size_t mha_bwd_workspace_size(const fmha_bwd_traits& traits);
#endif

QOLA_NS_END
