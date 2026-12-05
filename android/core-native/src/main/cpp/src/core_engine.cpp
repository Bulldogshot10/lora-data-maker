#include "ldm/core/core_engine.hpp"

#include <utility>

namespace ldm::core {
CoreEngine::CoreEngine(std::filesystem::path projects_root)
    : datasets_(std::move(projects_root)) {}

std::string CoreEngine::capabilities_json() const {
    return "{\"ok\":true,\"core\":\"native-cpp\","
        "\"dataset_manager\":\"ready\","
        "\"processing\":" + processing_.capabilities_json() + ","
        "\"ai\":" + ai_.capabilities_json() + ","
        "\"scraper\":{\"runtime\":\"python-proot\",\"integration\":\"ndjson-worker\"}}";
}

std::string CoreEngine::list_datasets_json() const {
    return datasets_.list_json();
}

std::string CoreEngine::create_dataset_json(const std::string& name) {
    return datasets_.create_json(name);
}

std::string CoreEngine::import_raw_images_json(
    const std::string& dataset_id,
    const std::vector<std::filesystem::path>& source_files
) {
    return datasets_.import_raw_images_json(dataset_id, source_files);
}
}  // namespace ldm::core
