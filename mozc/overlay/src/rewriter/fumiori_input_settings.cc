#include "rewriter/fumiori_input_settings.h"

#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <string>
#include <string_view>

namespace mozc::fumiori {
namespace {

bool ReadBool(std::string_view content, std::string_view key, bool fallback) {
  const size_t field = content.find("\"" + std::string(key) + "\"");
  if (field == std::string_view::npos) return fallback;
  const size_t colon = content.find(':', field + key.size() + 2);
  if (colon == std::string_view::npos) return fallback;
  const size_t value = content.find_first_not_of(" \n\r\t", colon + 1);
  if (value == std::string_view::npos) return fallback;
  if (content.substr(value).starts_with("true")) return true;
  if (content.substr(value).starts_with("false")) return false;
  return fallback;
}

}  // namespace

InputSettings GetInputSettings() {
#ifdef _WIN32
  if (std::getenv("TEST_TMPDIR") != nullptr) {
    if (std::getenv("YAMATANA_TEST_INPUT_FEATURES") != nullptr) {
      return {true, true, true};
    }
    return {};
  }
  if (const char* disabled = std::getenv("YAMATANA_DISABLE_MODELESS_CONFIG");
      disabled != nullptr && disabled[0] == '1') return {};
  const wchar_t* directory = _wgetenv(L"LOCALAPPDATA");
  if (directory == nullptr || *directory == L'\0') return {};

  static std::mutex mutex;
  static InputSettings cached;
  static auto last_check = std::chrono::steady_clock::time_point::min();
  const auto now = std::chrono::steady_clock::now();
  std::lock_guard lock(mutex);
  if (last_check != std::chrono::steady_clock::time_point::min() &&
      now - last_check < std::chrono::milliseconds(500)) return cached;
  last_check = now;

  std::ifstream file(std::filesystem::path(directory) / L"YamatanaAIIME" /
                         L"settings.json", std::ios::binary);
  std::string contents(65536, '\0');
  if (file) file.read(contents.data(), contents.size());
  contents.resize(static_cast<size_t>(file.gcount()));
  const bool live = ReadBool(contents, "live_conversion", true);
  cached = {
      live && ReadBool(contents, "seamless_english", true) &&
          ReadBool(contents, "auto_english_phrase", true),
      ReadBool(contents, "typo_correction", true),
      live && ReadBool(contents, "typo_auto_commit_live", true),
  };
  return cached;
#else
  return {};
#endif
}

}  // namespace mozc::fumiori

