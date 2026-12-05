#pragma once
#include <string>
namespace ldm::core {
class AiEngine {
public:
    std::string capabilities_json() const;
};
}  // namespace ldm::core
