// SPDX-License-Identifier: MIT
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
//
// This header only defines macros whose QOLA_NAMESPACE token
// is expanded at each *use* (QOLA_NS_BEGIN etc.), and it pulls in
// qola_config.h's baked-in default namespace. A consumer declaring several
// QoLA builds in one translation unit redefines QOLA_NAMESPACE and
// does not need re-including this header and qola_config.h.
#pragma once
#include <hip/hip_runtime.h>
#include "qola_config.h"

// Allow consumers to wrap exports in a unique namespace to prevent symbol
// collisions when multiple QoLA-built libraries coexist in one process.
//   QOLA_NAMESPACE=te  ->  namespace qola { namespace te { ... } }
//   (unset)            ->  namespace qola { ... }
#ifdef QOLA_NAMESPACE
#define QOLA_NS_BEGIN namespace qola { namespace QOLA_NAMESPACE {
#define QOLA_NS_END   } }
#define QOLA_NS(sym)  qola::QOLA_NAMESPACE::sym
#else
#define QOLA_NS_BEGIN namespace qola {
#define QOLA_NS_END   }
#define QOLA_NS(sym)  qola::sym
#endif
