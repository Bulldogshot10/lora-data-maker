#include "ldm/core/dataset_manager.hpp"

#include <atomic>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <regex>
#include <stdexcept>
#include <string>
#include <system_error>
#include <thread>
#include <vector>

namespace fs = std::filesystem;

namespace {
void expect(bool condition, const std::string& message) {
    if (!condition) throw std::runtime_error(message);
}
void write_file(const fs::path& path, const std::string& value) {
    std::ofstream stream(path, std::ios::binary | std::ios::trunc);
    expect(static_cast<bool>(stream), "could not create test input");
    stream.write(value.data(), static_cast<std::streamsize>(value.size()));
    expect(static_cast<bool>(stream), "could not write test input");
}
}

int main() {
    const auto nonce = fs::file_time_type::clock::now().time_since_epoch().count();
    const fs::path root = fs::temp_directory_path() /
        ("ldm-native-test-" + std::to_string(nonce));
    try {
        ldm::core::DatasetManager manager(root);
        const std::string created = manager.create_json("native test dataset");
        expect(created.find("\"ok\":true") != std::string::npos, "dataset creation failed");

        const std::regex id_pattern(R"re("id":"([a-f0-9]{32})")re");
        std::smatch match;
        expect(std::regex_search(created, match, id_pattern), "dataset id was not returned");
        const std::string id = match[1].str();

        const fs::path image = root / "source.jpg";
        const fs::path non_image = root / "notes.txt";
        write_file(image, "fake-image-bytes");
        write_file(non_image, "not an image");

        const std::string imported = manager.import_raw_images_json(
            id, std::vector<fs::path>{image, non_image});
        expect(imported.find("\"ok\":true") != std::string::npos, "native import failed");
        expect(imported.find("\"imported\":1") != std::string::npos, "wrong import count");
        expect(imported.find("\"skipped\":1") != std::string::npos, "non-image not skipped");

        const std::string listed = manager.list_json();
        expect(listed.find("\"name\":\"native test dataset\"") != std::string::npos, "dataset not listed");
        expect(listed.find("\"raw_count\":1") != std::string::npos, "wrong raw image count");

        const std::string bad_id = manager.import_raw_images_json("../escape", {image});
        expect(bad_id.find("\"ok\":false") != std::string::npos, "unsafe dataset id accepted");

        constexpr std::size_t worker_count = 4U;
        constexpr std::size_t images_per_worker = 8U;
        std::vector<std::string> concurrent_results(worker_count);
        std::vector<std::thread> importers;
        std::atomic<bool> concurrent_reads_ok{true};

        std::thread reader([&manager, &concurrent_reads_ok]() {
            for (std::size_t index = 0; index < 100U; ++index) {
                const std::string snapshot = manager.list_json();
                if (snapshot.find("\"ok\":true") == std::string::npos) {
                    concurrent_reads_ok.store(false);
                }
            }
        });

        for (std::size_t index = 0; index < worker_count; ++index) {
            importers.emplace_back([&, index]() {
                const std::vector<fs::path> batch(images_per_worker, image);
                concurrent_results[index] = manager.import_raw_images_json(id, batch);
            });
        }
        for (auto& importer : importers) importer.join();
        reader.join();

        expect(concurrent_reads_ok.load(), "concurrent dataset listing failed");
        for (const auto& result : concurrent_results) {
            expect(result.find("\"ok\":true") != std::string::npos,
                   "concurrent native import failed");
            expect(result.find("\"imported\":8") != std::string::npos,
                   "concurrent native import lost an image");
        }

        const std::string concurrent_listed = manager.list_json();
        expect(concurrent_listed.find("\"raw_count\":33") != std::string::npos,
               "concurrent imports were lost from dataset listing");

        std::size_t raw_files = 0;
        for (const auto& entry : fs::directory_iterator(root / id / "raw")) {
            if (entry.is_regular_file()) ++raw_files;
        }
        expect(raw_files == 33U, "unexpected raw file count after concurrent imports");

        std::ifstream index_stream(root / id / "images.jsonl", std::ios::binary);
        expect(static_cast<bool>(index_stream), "dataset image index is missing");
        std::size_t index_rows = 0;
        std::string index_row;
        while (std::getline(index_stream, index_row)) {
            expect(index_row.starts_with("{\"image_id\":"),
                   "dataset image index contains a malformed row");
            ++index_rows;
        }
        expect(index_rows == 33U, "dataset image index lost or interleaved records");

        std::error_code cleanup;
        fs::remove_all(root, cleanup);
        expect(!cleanup, "could not remove test directory");
        std::cout << "native DatasetManager tests passed\n";
        return 0;
    } catch (const std::exception& error) {
        std::error_code cleanup;
        fs::remove_all(root, cleanup);
        std::cerr << "native DatasetManager test failed: " << error.what() << '\n';
        return 1;
    }
}
