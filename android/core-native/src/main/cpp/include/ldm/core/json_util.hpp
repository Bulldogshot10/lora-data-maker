#pragma once

#include <string>
#include <string_view>

namespace ldm::core {
std::string json_escape(std::string_view value);
std::string utc_now_iso8601();
std::string make_id();
}  // namespace ldm::core
