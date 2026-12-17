#pragma once

#include <string>

#include <torch/version.h>
#if TORCH_VERSION_MAJOR == 2 && TORCH_VERSION_MINOR < 16
#include <c10/util/string_view.h>
#endif

namespace pyg {
namespace ops {

#if TORCH_VERSION_MAJOR > 2 || \
    (TORCH_VERSION_MAJOR == 2 && TORCH_VERSION_MINOR >= 16)
using reduction_string_t = std::string;
#else
using reduction_string_t = c10::string_view;
#endif

}  // namespace ops
}  // namespace pyg
