#pragma once

#include <filesystem>
#include <string>
#include <vector>

#include "ldm/core/ai_engine.hpp"
#include "ldm/core/dataset_manager.hpp"
#include "ldm/core/processing_engine.hpp"

namespace ldm::core {
class CoreEngine {
public:
    explicit CoreEngine(std::filesystem::path projects_root);
    std::string capabilities_json() const;
    std::string list_datasets_json() const;
    std::string create_dataset_json(const std::string& name);
    std::string import_raw_images_json(
        const std::string& dataset_id,
        const std::vector<std::filesystem::path>& source_files
    );
private:
    DatasetManager datasets_;
    ProcessingEngine processing_;
    AiEngine ai_;
};
}  // namespace ldm::core
