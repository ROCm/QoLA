// SPDX-License-Identifier: MIT
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
//
// Forward declarations of the AITER / Composable Kernel types that QoLA's
// cpp_itfs interface headers (qola_mha_fwd.h, qola_mha_bwd.h) take by
// reference. The interface headers include ONLY this, never AITER's
// mha_fwd.h / mha_bwd.h: those pull in CK's fmha_fwd.hpp / fmha_bwd.hpp,
// which both define FmhaMasks and therefore cannot coexist in one
// translation unit -- a consumer that wants to see both the fwd and the bwd
// API in one TU (e.g. a per-arch dispatch table) could not otherwise.
//
// A consumer that CONSTRUCTS these objects includes the AITER headers
// itself (mha_fwd.h / mha_bwd.h, fmha_bwd.hpp, ck_tile/host/stream_config.hpp
// -- or, for ENABLE_CK=0 builds, AITER's ck_tile_shim.h via
// aiter_hip_common.h). All four are plain structs upstream, in both the real
// CK headers and the shim, so these declarations match either.
#pragma once

namespace aiter {
struct mha_fwd_args;  // csrc/include/mha_fwd.h
struct mha_bwd_args;  // csrc/include/mha_bwd.h
}  // namespace aiter

namespace ck_tile {
struct stream_config;  // ck_tile/host/stream_config.hpp (or ck_tile_shim.h)
}  // namespace ck_tile

struct fmha_bwd_traits;  // example/ck_tile/01_fmha/fmha_bwd.hpp
