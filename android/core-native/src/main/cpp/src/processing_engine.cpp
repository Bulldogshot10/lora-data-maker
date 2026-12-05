#include "ldm/core/processing_engine.hpp"

namespace ldm::core {
std::string ProcessingEngine::capabilities_json() const {
    return "{\"status\":\"adapter_pending\","
           "\"opencv\":{\"linked\":false,\"status\":\"not_bundled\"},"
           "\"libvips\":{\"linked\":false,\"status\":\"not_bundled\"}}";
}
}  // namespace ldm::core
