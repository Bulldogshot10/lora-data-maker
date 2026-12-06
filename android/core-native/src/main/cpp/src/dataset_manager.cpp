#include "ldm/core/dataset_manager.hpp"
#include "ldm/core/json_util.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cctype>
#include <fstream>
#include <stdexcept>
#include <system_error>
#include <utility>

namespace fs = std::filesystem;

namespace ldm::core {
namespace {

constexpr std::uintmax_t kMaxFileBytes = 100U * 1024U * 1024U;

bool safe_id(const std::string& value) {
    if (value.size() != 32U) return false;
    return std::all_of(value.begin(), value.end(), [](unsigned char ch) {
        return std::isxdigit(ch) != 0;
    });
}

bool allowed_image(const fs::path& path) {
    std::string extension = path.extension().string();
    std::transform(extension.begin(), extension.end(), extension.begin(),
                   [](unsigned char ch) { return static_cast<char>(std::tolower(ch)); });
    static constexpr std::array<const char*, 9> extensions = {
        ".jpg", ".jpeg", ".png", ".webp", ".gif", ".bmp", ".tif", ".tiff", ".avif"
    };
    return std::any_of(extensions.begin(), extensions.end(), [&](const char* item) {
        return extension == item;
    });
}

void write_atomic(const fs::path& destination, const std::string& content) {
    const fs::path temporary = destination.parent_path() /
        (destination.filename().string() + "." + make_id() + ".tmp");
    {
        std::ofstream output(temporary, std::ios::binary | std::ios::trunc);
        if (!output) throw std::runtime_error("Cannot create metadata file.");
        output.write(content.data(), static_cast<std::streamsize>(content.size()));
        output.flush();
        if (!output) {
            std::error_code ignored;
            fs::remove(temporary, ignored);
            throw std::runtime_error("Cannot write metadata file.");
        }
    }
    std::error_code error;
    fs::rename(temporary, destination, error);
    if (error) {
        fs::remove(temporary);
        throw std::runtime_error("Cannot publish metadata: " + error.message());
    }
}

std::string error_json(const std::string& message) {
    return "{\"ok\":false,\"error\":\"" + json_escape(message) + "\"}";
}

}  // namespace

DatasetManager::DatasetManager(fs::path projects_root)
    : projects_root_(std::move(projects_root)) {
    if (projects_root_.empty()) throw std::invalid_argument("Dataset root cannot be empty.");
    fs::create_directories(projects_root_);
    projects_root_ = fs::canonical(projects_root_);
}

const fs::path& DatasetManager::projects_root() const noexcept {
    return projects_root_;
}

fs::path DatasetManager::dataset_path(const std::string& dataset_id) const {
    if (!safe_id(dataset_id)) throw std::invalid_argument("Invalid dataset identifier.");
    const fs::path result = (projects_root_ / dataset_id).lexically_normal();
    if (result.parent_path() != projects_root_) {
        throw std::invalid_argument("Dataset path escapes the app data root.");
    }
    return result;
}

void DatasetManager::ensure_dataset_layout(const fs::path& path) const {
    fs::create_directories(path / "raw");
    fs::create_directories(path / "processed");
    fs::create_directories(path / "exports");
    fs::create_directories(path / "staging");
}

DatasetSummary DatasetManager::read_summary(const fs::path& path) const {
    if (fs::is_symlink(path) || !fs::is_directory(path)) {
        throw std::runtime_error("Dataset entry is not a regular directory.");
    }
    const std::string id = path.filename().string();
    if (!safe_id(id)) throw std::runtime_error("Dataset identifier is invalid.");

    std::ifstream name_input(path / "name.txt", std::ios::binary);
    std::string name;
    if (!name_input || !std::getline(name_input, name) || name.empty()) {
        throw std::runtime_error("Dataset name metadata is missing.");
    }
    std::ifstream date_input(path / "created_at.txt", std::ios::binary);
    std::string created;
    if (!date_input || !std::getline(date_input, created)) created.clear();

    std::size_t count = 0;
    const fs::path raw = path / "raw";
    if (fs::is_directory(raw) && !fs::is_symlink(raw)) {
        for (const auto& entry : fs::directory_iterator(raw)) {
            std::error_code error;
            if (entry.is_regular_file(error) && !entry.is_symlink() &&
                allowed_image(entry.path())) {
                ++count;
            }
        }
    }
    return DatasetSummary{id, name, created, count};
}

std::string DatasetManager::list_json() const {
    const std::lock_guard<std::mutex> lock(mutex_);
    try {
        std::vector<DatasetSummary> rows;
        for (const auto& entry : fs::directory_iterator(projects_root_)) {
            try {
                rows.push_back(read_summary(entry.path()));
            } catch (const std::exception&) {
                // Ignore incomplete directories and unrelated files.
            }
        }
        std::sort(rows.begin(), rows.end(), [](const auto& a, const auto& b) {
            if (a.created_at != b.created_at) return a.created_at > b.created_at;
            return a.id > b.id;
        });

        std::string output = "{\"ok\":true,\"datasets\":[";
        bool first = true;
        for (const auto& row : rows) {
            if (!first) output += ",";
            first = false;
            output += "{\"id\":\"" + json_escape(row.id) +
                "\",\"name\":\"" + json_escape(row.name) +
                "\",\"created_at\":\"" + json_escape(row.created_at) +
                "\",\"raw_count\":" + std::to_string(row.raw_count) + "}";
        }
        return output + "]}";
    } catch (const std::exception& error) {
        return error_json(error.what());
    }
}

std::string DatasetManager::create_json(const std::string& name) {
    const std::lock_guard<std::mutex> lock(mutex_);
    fs::path created_path;
    try {
        if (name.empty() || name.size() > 240U) {
            throw std::invalid_argument("Dataset name must contain 1 to 240 UTF-8 bytes.");
        }
        for (const char raw_character : name) {
            const auto ch = static_cast<unsigned char>(raw_character);
            if (ch < 0x20U || ch == 0x7fU) {
                throw std::invalid_argument("Dataset name cannot contain control characters.");
            }
        }

        const std::string id = make_id();
        const std::string created = utc_now_iso8601();
        created_path = dataset_path(id);
        if (!fs::create_directory(created_path)) {
            throw std::runtime_error("Could not reserve a dataset directory.");
        }

        ensure_dataset_layout(created_path);
        write_atomic(created_path / "name.txt", name + "\n");
        write_atomic(created_path / "created_at.txt", created + "\n");
        write_atomic(
            created_path / "project.json",
            "{\"schema_version\":1,\"id\":\"" + id +
                "\",\"name\":\"" + json_escape(name) +
                "\",\"created_at\":\"" + created +
                "\",\"storage\":\"native-v1\"}\n"
        );
        write_atomic(created_path / "images.jsonl", "");

        return "{\"ok\":true,\"dataset\":{\"id\":\"" + id +
            "\",\"name\":\"" + json_escape(name) +
            "\",\"created_at\":\"" + created +
            "\",\"raw_count\":0}}";
    } catch (const std::exception& error) {
        if (!created_path.empty()) {
            std::error_code ignored;
            fs::remove_all(created_path, ignored);
        }
        return error_json(error.what());
    }
}

std::string DatasetManager::import_raw_images_json(
    const std::string& dataset_id,
    const std::vector<fs::path>& source_files
) {
    const std::lock_guard<std::mutex> lock(mutex_);
    std::vector<fs::path> created_files;
    fs::path index_path;
    std::uintmax_t original_index_size = 0;
    bool index_modified = false;
    try {
        const fs::path project = dataset_path(dataset_id);
        if (!fs::is_directory(project) || fs::is_symlink(project)) {
            throw std::invalid_argument("Dataset does not exist or is unsafe.");
        }
        const fs::path raw = project / "raw";
        if (!fs::is_directory(raw) || fs::is_symlink(raw)) {
            throw std::runtime_error("Dataset raw directory is missing or unsafe.");
        }

        index_path = project / "images.jsonl";
        std::error_code index_error;
        if (fs::exists(index_path, index_error) &&
            (fs::is_symlink(index_path) || !fs::is_regular_file(index_path))) {
            throw std::runtime_error("Dataset image index is not a regular file.");
        }
        if (index_error) throw std::runtime_error("Cannot inspect dataset image index.");
        if (fs::exists(index_path)) original_index_size = fs::file_size(index_path);

        std::string records;
        std::size_t imported = 0;
        std::size_t skipped = 0;
        std::ofstream index(index_path, std::ios::binary | std::ios::app);
        if (!index) throw std::runtime_error("Cannot open the dataset image index.");

        for (const fs::path& source : source_files) {
            std::error_code error;
            if (source.empty() || fs::is_symlink(source) ||
                !fs::is_regular_file(source, error) || !allowed_image(source)) {
                ++skipped;
                continue;
            }
            const auto bytes = fs::file_size(source, error);
            if (error || bytes == 0U || bytes > kMaxFileBytes) {
                ++skipped;
                continue;
            }

            const std::string image_id = make_id();
            const std::string extension = source.extension().string();
            const fs::path destination = raw / (image_id + extension);
            const fs::path temporary = raw / (image_id + extension + ".part");
            fs::copy_file(source, temporary, fs::copy_options::none, error);
            if (error) {
                ++skipped;
                continue;
            }
            fs::rename(temporary, destination, error);
            if (error) {
                fs::remove(temporary);
                ++skipped;
                continue;
            }

            created_files.push_back(destination);
            records += "{\"image_id\":\"" + image_id +
                "\",\"path\":\"raw/" + json_escape(destination.filename().string()) +
                "\",\"source_name\":\"" + json_escape(source.filename().string()) +
                "\",\"status\":\"downloaded\",\"created_at\":\"" +
                utc_now_iso8601() + "\"}\n";
            ++imported;
        }

        if (!records.empty()) {
            index_modified = true;
            index.write(records.data(), static_cast<std::streamsize>(records.size()));
            index.flush();
            if (!index) {
                index.close();
                std::error_code rollback_error;
                if (original_index_size > 0U) {
                    fs::resize_file(index_path, original_index_size, rollback_error);
                } else {
                    fs::remove(index_path, rollback_error);
                }
                index_modified = false;
                throw std::runtime_error("Could not append imported images to the dataset index.");
            }
        }

        return "{\"ok\":true,\"imported\":" + std::to_string(imported) +
            ",\"skipped\":" + std::to_string(skipped) + "}";
    } catch (const std::exception& error) {
        if (!index_modified) {
            for (const auto& path : created_files) {
                std::error_code ignored;
                fs::remove(path, ignored);
            }
        }
        return error_json(error.what());
    }
}

}  // namespace ldm::core
