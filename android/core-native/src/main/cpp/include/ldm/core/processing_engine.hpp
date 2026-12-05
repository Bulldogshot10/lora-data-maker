#pragma once
#include <string>
namespace ldm::core {
class ProcessingEngine {
public:
    std::string capabilities_json() const;
};
}  // namespace ldm::core
