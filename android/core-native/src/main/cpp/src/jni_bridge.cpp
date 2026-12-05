#include <jni.h>

#include "ldm/core/core_engine.hpp"
#include "ldm/core/json_util.hpp"

#include <cstdint>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using ldm::core::CoreEngine;

std::string encode_utf8(const jchar* input, jsize length) {
    std::string output;
    output.reserve(static_cast<std::size_t>(length) * 3U);
    for (jsize index = 0; index < length; ++index) {
        std::uint32_t cp = input[index];
        if (cp >= 0xD800U && cp <= 0xDBFFU) {
            if (index + 1 >= length) throw std::invalid_argument("Unpaired UTF-16 high surrogate.");
            const std::uint32_t low = input[++index];
            if (low < 0xDC00U || low > 0xDFFFU) {
                throw std::invalid_argument("Malformed UTF-16 surrogate pair.");
            }
            cp = 0x10000U + ((cp - 0xD800U) << 10U) + (low - 0xDC00U);
        } else if (cp >= 0xDC00U && cp <= 0xDFFFU) {
            throw std::invalid_argument("Unpaired UTF-16 low surrogate.");
        }

        if (cp <= 0x7FU) {
            output.push_back(static_cast<char>(cp));
        } else if (cp <= 0x7FFU) {
            output.push_back(static_cast<char>(0xC0U | (cp >> 6U)));
            output.push_back(static_cast<char>(0x80U | (cp & 0x3FU)));
        } else if (cp <= 0xFFFFU) {
            output.push_back(static_cast<char>(0xE0U | (cp >> 12U)));
            output.push_back(static_cast<char>(0x80U | ((cp >> 6U) & 0x3FU)));
            output.push_back(static_cast<char>(0x80U | (cp & 0x3FU)));
        } else {
            output.push_back(static_cast<char>(0xF0U | (cp >> 18U)));
            output.push_back(static_cast<char>(0x80U | ((cp >> 12U) & 0x3FU)));
            output.push_back(static_cast<char>(0x80U | ((cp >> 6U) & 0x3FU)));
            output.push_back(static_cast<char>(0x80U | (cp & 0x3FU)));
        }
    }
    return output;
}

std::vector<jchar> decode_utf8(const std::string& value) {
    std::vector<jchar> output;
    output.reserve(value.size());
    std::size_t index = 0;
    while (index < value.size()) {
        const auto first = static_cast<unsigned char>(value[index++]);
        std::uint32_t cp = 0;
        std::size_t tail = 0;
        if (first <= 0x7FU) {
            cp = first;
        } else if ((first & 0xE0U) == 0xC0U) {
            cp = first & 0x1FU;
            tail = 1;
            if (cp < 2U) throw std::invalid_argument("Invalid UTF-8 response.");
        } else if ((first & 0xF0U) == 0xE0U) {
            cp = first & 0x0FU;
            tail = 2;
        } else if ((first & 0xF8U) == 0xF0U) {
            cp = first & 0x07U;
            tail = 3;
        } else {
            throw std::invalid_argument("Invalid UTF-8 response.");
        }

        for (std::size_t n = 0; n < tail; ++n) {
            if (index >= value.size()) throw std::invalid_argument("Truncated UTF-8 response.");
            const auto next = static_cast<unsigned char>(value[index++]);
            if ((next & 0xC0U) != 0x80U) throw std::invalid_argument("Invalid UTF-8 continuation.");
            cp = (cp << 6U) | (next & 0x3FU);
        }

        if ((tail == 2U && cp < 0x800U) ||
            (tail == 3U && cp < 0x10000U) ||
            cp > 0x10FFFFU ||
            (cp >= 0xD800U && cp <= 0xDFFFU)) {
            throw std::invalid_argument("Non-canonical UTF-8 response.");
        }

        if (cp <= 0xFFFFU) {
            output.push_back(static_cast<jchar>(cp));
        } else {
            cp -= 0x10000U;
            output.push_back(static_cast<jchar>(0xD800U + (cp >> 10U)));
            output.push_back(static_cast<jchar>(0xDC00U + (cp & 0x3FFU)));
        }
    }
    return output;
}

class JavaString {
public:
    JavaString(JNIEnv* env, jstring value) : env_(env), value_(value) {
        if (value_ != nullptr) {
            length_ = env_->GetStringLength(value_);
            chars_ = env_->GetStringChars(value_, nullptr);
            if (chars_ == nullptr) throw std::runtime_error("Could not read Java string.");
        }
    }
    ~JavaString() {
        if (chars_ != nullptr) env_->ReleaseStringChars(value_, chars_);
    }
    JavaString(const JavaString&) = delete;
    JavaString& operator=(const JavaString&) = delete;
    std::string utf8() const {
        if (chars_ == nullptr) return {};
        return encode_utf8(chars_, length_);
    }
private:
    JNIEnv* env_;
    jstring value_;
    const jchar* chars_ = nullptr;
    jsize length_ = 0;
};

CoreEngine* engine_from(jlong handle) {
    if (handle == 0) throw std::invalid_argument("Native core is not initialized.");
    return reinterpret_cast<CoreEngine*>(handle);
}

jstring to_java(JNIEnv* env, const std::string& value) {
    const std::vector<jchar> chars = decode_utf8(value);
    static const jchar empty = 0;
    const jchar* data = chars.empty() ? &empty : chars.data();
    return env->NewString(data, static_cast<jsize>(chars.size()));
}

jstring error_json(JNIEnv* env, const std::exception& error) {
    return to_java(
        env,
        "{\"ok\":false,\"error\":\"" + ldm::core::json_escape(error.what()) + "\"}"
    );
}

}  // namespace

extern "C" JNIEXPORT jlong JNICALL
Java_com_bulldogshot_loradatamaker_core_NativeCoreJni_nativeCreate(
    JNIEnv* env, jobject, jstring root
) {
    try {
        const JavaString path(env, root);
        auto* instance = new CoreEngine(std::filesystem::path(path.utf8()));
        return reinterpret_cast<jlong>(instance);
    } catch (const std::exception&) {
        return 0;
    }
}

extern "C" JNIEXPORT void JNICALL
Java_com_bulldogshot_loradatamaker_core_NativeCoreJni_nativeDestroy(
    JNIEnv*, jobject, jlong handle
) {
    delete reinterpret_cast<CoreEngine*>(handle);
}

extern "C" JNIEXPORT jstring JNICALL
Java_com_bulldogshot_loradatamaker_core_NativeCoreJni_nativeCapabilities(
    JNIEnv* env, jobject, jlong handle
) {
    try {
        return to_java(env, engine_from(handle)->capabilities_json());
    } catch (const std::exception& error) {
        return error_json(env, error);
    }
}

extern "C" JNIEXPORT jstring JNICALL
Java_com_bulldogshot_loradatamaker_core_NativeCoreJni_nativeListDatasets(
    JNIEnv* env, jobject, jlong handle
) {
    try {
        return to_java(env, engine_from(handle)->list_datasets_json());
    } catch (const std::exception& error) {
        return error_json(env, error);
    }
}

extern "C" JNIEXPORT jstring JNICALL
Java_com_bulldogshot_loradatamaker_core_NativeCoreJni_nativeCreateDataset(
    JNIEnv* env, jobject, jlong handle, jstring name
) {
    try {
        const JavaString dataset_name(env, name);
        return to_java(env, engine_from(handle)->create_dataset_json(dataset_name.utf8()));
    } catch (const std::exception& error) {
        return error_json(env, error);
    }
}

extern "C" JNIEXPORT jstring JNICALL
Java_com_bulldogshot_loradatamaker_core_NativeCoreJni_nativeImportRawImages(
    JNIEnv* env, jobject, jlong handle, jstring dataset_id, jobjectArray source_paths
) {
    try {
        const JavaString id(env, dataset_id);
        const jsize length = env->GetArrayLength(source_paths);
        std::vector<std::filesystem::path> paths;
        paths.reserve(static_cast<std::size_t>(length));
        for (jsize index = 0; index < length; ++index) {
            auto item = static_cast<jstring>(env->GetObjectArrayElement(source_paths, index));
            const JavaString path(env, item);
            paths.emplace_back(path.utf8());
            env->DeleteLocalRef(item);
        }
        return to_java(env, engine_from(handle)->import_raw_images_json(id.utf8(), paths));
    } catch (const std::exception& error) {
        return error_json(env, error);
    }
}
