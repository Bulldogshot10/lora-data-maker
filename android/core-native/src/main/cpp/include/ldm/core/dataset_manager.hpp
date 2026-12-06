#pragma once

#include <filesystem>
#include <mutex>
#include <string>
#include <vector>

namespace ldm::core {

struct DatasetSummary {
    std::string id;
    std::string name;
    std::string created_at;
    std::size_t raw_count = 0;
};

class DatasetManager {
public:
    explicit DatasetManager(std::filesystem::path projects_root);

    std::string list_json() const;
    std::string create_json(const std::string& name);
    std::string import_raw_images_json(
        const std::string& dataset_id,
        const std::vector<std::filesystem::path>& source_files
    );
    const std::filesystem::path& projects_root() const noexcept;

private:
    std::filesystem::path dataset_path(const std::string& dataset_id) const;
    DatasetSummary read_summary(const std::filesystem::path& path) const;
    void ensure_dataset_layout(const std::filesystem::path& path) const;

    std::filesystem::path projects_root_;
    mutable std::mutex mutex_;
};

}  // namespace ldm::core
