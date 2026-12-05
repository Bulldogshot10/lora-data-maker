#include "ldm/core/ai_engine.hpp"

namespace ldm::core {
std::string AiEngine::capabilities_json() const {
    return "{\"status\":\"adapter_pending\","
           "\"onnxruntime\":{\"linked\":false,\"status\":\"not_bundled\"},"
           "\"llama_cpp\":{\"linked\":false,\"status\":\"not_bundled\"}}";
}
}  // namespace ldm::core
