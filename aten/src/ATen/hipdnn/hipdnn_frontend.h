#pragma once

// Include hipDNN's native frontend through this header, never directly, so the
// SDPA API is visible and the version floor is checked in every translation unit.

#include <ATen/HipDNNConfig.h>

#if AT_HIPDNN_ENABLED()

// hipDNN publishes HIPDNN_ENABLE_SDPA only through its CMake target, and its
// headers hide the SDPA API without it. Define it here so builds that do not
// consume that target see the same API. Only hipDNN's header-only frontend
// reads it; a hipDNN without SDPA engines declines the graphs at run time.
#ifndef HIPDNN_ENABLE_SDPA
#define HIPDNN_ENABLE_SDPA
#endif

#include <hipdnn_frontend.hpp>
#include <hipdnn_frontend/version.h>

// 0.6.0 is the first version whose native Graph offers deselect_numeric_notes(),
// which the SDPA backward needs for deterministic mode.
static_assert(
    HIPDNN_FRONTEND_VERSION_MAJOR * 10000 +
            HIPDNN_FRONTEND_VERSION_MINOR * 100 +
            HIPDNN_FRONTEND_VERSION_PATCH >=
        600,
    "hipDNN's frontend is older than 0.6.0, the first version this "
    "integration was validated against.");

#endif // AT_HIPDNN_ENABLED()
