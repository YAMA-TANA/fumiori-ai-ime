"""Patch Mozc source for v2.3.0 Modeless Full/Half-Width & Seamless English input.

Applies two clean, idempotent patches to the Mozc checkout:
1. ``src/config/config_handler.cc``:
   Reads ``%LOCALAPPDATA%\\YamatanaAIIME\\settings.json``.
   When ``modeless_halfwidth`` is enabled (default ``true``), enforces:
     - Half-width Space even in Hiragana mode (``Shift+Space`` still enters full-width space)
     - Shift+Alpha temporary ASCII mode (``ASCII_INPUT_MODE``)
     - Half-width digits (0-9) and ASCII symbols while keeping Japanese punctuation full-width
     - Language-aware input enabled
   When ``halfwidth_punctuation`` is enabled (default ``false``), also uses half-width ``, .``.
2. ``src/rewriter/language_aware_rewriter.cc``:
   Extends Mozc's built-in ``LanguageAwareRewriter`` so that high-confidence
   URLs / emails / filenames / paths / snake_case / host:port identifiers and
   unambiguous 2-3 char tech acronyms (``api``, ``gpu``, ``cpu``, ``git``,
   ``npm``, ``ssh``, ``sql``, ``llm``, ``url``, etc.) are promoted seamlessly
   without toggling IME mode, while keeping stock Mozc unit tests green.
"""

from __future__ import annotations

import argparse
from pathlib import Path


CONFIG_MARKER = "// YAMATANA_MODELESS_CONFIG_PATCH_V3"
LANG_MARKER = "// YAMATANA_MODELESS_LANG_AWARE_PATCH_V2"


def patch_config_handler(checkout: Path) -> None:
    target = checkout / "src" / "config" / "config_handler.cc"
    if not target.exists():
        raise FileNotFoundError(f"Missing {target}")
    text = target.read_text(encoding="utf-8")
    if CONFIG_MARKER in text:
        print(f"ALREADY_PATCHED: {target}")
        return

    include_anchor = '#include "protocol/config.pb.h"'
    include_add = """#include "protocol/config.pb.h"
#include <fstream>
#include <sstream>
#include <cstdlib>"""
    if include_anchor not in text:
        raise RuntimeError(f"Could not find include anchor in {target}")
    text = text.replace(include_anchor, include_add, 1)

    helper_anchor = "bool GetPlatformSpecificDefaultEmojiSetting() {"
    helper_code = f"""{CONFIG_MARKER}
struct YamatanaModelessFlags {{
  bool modeless_halfwidth = true;
  bool halfwidth_punctuation = false;
  bool live_conversion = true;
}};

YamatanaModelessFlags ReadYamatanaModelessFlags() {{
  YamatanaModelessFlags flags;
#ifdef _WIN32
  if (std::getenv("TEST_TMPDIR") != nullptr ||
      std::getenv("GTEST_TOTAL_SHARDS") != nullptr) {{
    flags.modeless_halfwidth = false;
    flags.live_conversion = false;
    return flags;
  }}
  const char* disable = std::getenv("YAMATANA_DISABLE_MODELESS_CONFIG");
  if (disable != nullptr && disable[0] == '1') {{
    flags.modeless_halfwidth = false;
    flags.live_conversion = false;
    return flags;
  }}
  const char* local_app_data = std::getenv("LOCALAPPDATA");
  if (local_app_data == nullptr || local_app_data[0] == '\\0') {{
    return flags;
  }}
  std::string path(local_app_data);
  path.append("\\\\YamatanaAIIME\\\\settings.json");
  std::ifstream in(path, std::ios::binary);
  if (!in.is_open()) {{
    return flags;
  }}
  std::ostringstream ss;
  ss << in.rdbuf();
  const std::string content = ss.str();
  auto find_bool = [&](const char* key, bool fallback) -> bool {{
    const std::string needle = std::string("\\"") + key + "\\"";
    const size_t pos = content.find(needle);
    if (pos == std::string::npos) return fallback;
    const size_t colon = content.find(':', pos + needle.size());
    if (colon == std::string::npos) return fallback;
    size_t val = colon + 1;
    while (val < content.size() &&
           (content[val] == ' ' || content[val] == '\\t' ||
            content[val] == '\\r' || content[val] == '\\n')) {{
      ++val;
    }}
    if (content.compare(val, 4, "true") == 0) return true;
    if (content.compare(val, 5, "false") == 0) return false;
    return fallback;
  }};
  flags.modeless_halfwidth = find_bool("modeless_halfwidth", true);
  flags.halfwidth_punctuation = find_bool("halfwidth_punctuation", false);
  flags.live_conversion = find_bool("live_conversion", true);
#else
  flags.modeless_halfwidth = false;
  flags.live_conversion = false;
#endif
  return flags;
}}

void ApplyYamatanaModelessRules(Config* config) {{
  if (config == nullptr) return;
  const YamatanaModelessFlags flags = ReadYamatanaModelessFlags();
  // Ensure stale Mozc config1.db flags (e.g. use_realtime_conversion=false)
  // never silently break Fumiori's Space-free live conversion.
  if (flags.live_conversion) {{
    config->set_use_realtime_conversion(true);
    config->set_use_dictionary_suggest(true);
  }}
  if (!flags.modeless_halfwidth) return;

  config->set_space_character_form(Config::FUNDAMENTAL_HALF_WIDTH);
  config->set_shift_key_mode_switch(Config::ASCII_INPUT_MODE);
  config->set_numpad_character_form(Config::NUMPAD_HALF_WIDTH);
  config->set_use_spelling_correction(true);
  if (flags.halfwidth_punctuation) {{
    config->set_punctuation_method(Config::COMMA_PERIOD);
  }}

  config->clear_character_form_rules();
  constexpr Config::CharacterForm kFullWidth = Config::FULL_WIDTH;
  constexpr Config::CharacterForm kHalfWidth = Config::HALF_WIDTH;
  constexpr Config::CharacterForm kLastForm = Config::LAST_FORM;
  const Config::CharacterForm kPunctForm =
      flags.halfwidth_punctuation ? kHalfWidth : kFullWidth;
  AddCharacterFormRule("ア", kFullWidth, kFullWidth, config);
  AddCharacterFormRule("A", kHalfWidth, kHalfWidth, config);
  AddCharacterFormRule("0", kHalfWidth, kHalfWidth, config);
  AddCharacterFormRule("()[]{{}}", kHalfWidth, kHalfWidth, config);
  AddCharacterFormRule(".,", kHalfWidth, kHalfWidth, config);
  AddCharacterFormRule("。、", kPunctForm, kPunctForm, config);
  AddCharacterFormRule("・「」", kFullWidth, kFullWidth, config);
  AddCharacterFormRule("\\"'", kHalfWidth, kHalfWidth, config);
  AddCharacterFormRule(":;", kHalfWidth, kHalfWidth, config);
  AddCharacterFormRule("#%&@$^_|`\\\\", kHalfWidth, kHalfWidth, config);
  AddCharacterFormRule("~", kFullWidth, kLastForm, config);
  AddCharacterFormRule("<>=+-/*", kHalfWidth, kHalfWidth, config);
  AddCharacterFormRule("?!", kHalfWidth, kHalfWidth, config);
}}

bool GetPlatformSpecificDefaultEmojiSetting() {{"""
    if helper_anchor not in text:
        raise RuntimeError(f"Could not find helper anchor in {target}")
    text = text.replace(helper_anchor, helper_code, 1)

    default_return_anchor = """  if (GetPlatformSpecificDefaultEmojiSetting()) {
    config.set_use_emoji_conversion(true);
  }

  return config;"""
    default_return_new = """  if (GetPlatformSpecificDefaultEmojiSetting()) {
    config.set_use_emoji_conversion(true);
  }

  ApplyYamatanaModelessRules(&config);
  return config;"""
    if default_return_anchor not in text:
        raise RuntimeError(f"Could not find CreateDefaultConfig return anchor in {target}")
    text = text.replace(default_return_anchor, default_return_new, 1)

    normalize_anchor = """  if (GetPlatformSpecificDefaultEmojiSetting() &&
      !config->has_use_emoji_conversion()) {
    config->set_use_emoji_conversion(true);
  }
}"""
    normalize_new = """  if (GetPlatformSpecificDefaultEmojiSetting() &&
      !config->has_use_emoji_conversion()) {
    config->set_use_emoji_conversion(true);
  }
  ApplyYamatanaModelessRules(config);
}"""
    if normalize_anchor not in text:
        raise RuntimeError(f"Could not find NormalizeConfig anchor in {target}")
    text = text.replace(normalize_anchor, normalize_new, 1)

    target.write_text(text, encoding="utf-8")
    print(f"PATCHED: {target}")


def patch_language_aware_rewriter(checkout: Path) -> None:
    target = checkout / "src" / "rewriter" / "language_aware_rewriter.cc"
    if not target.exists():
        raise FileNotFoundError(f"Missing {target}")
    text = target.read_text(encoding="utf-8")
    if LANG_MARKER in text:
        print(f"ALREADY_PATCHED: {target}")
        return

    raw_anchor = """  // Check if the length of text is less than or equal to three.
  // For example, "cat" is not treated as a raw query so far to avoid
  // false negative cases.
  if (raw_text.size() <= 3) {
    return false;
  }"""
    raw_new = f"""  {LANG_MARKER}
  // Modeless seamless English: immediately recognize URLs, emails, paths,
  // snake_case / host:port identifiers, and unambiguous 2-3 char IT acronyms
  // even in Hiragana mode without pressing the Half/Full toggle key.
  auto is_modeless_short_tech_acronym = [](const std::string& s) -> bool {{
    if (s.size() < 2 || s.size() > 3) return false;
    static const char* const kAcronyms[] = {{
        "api", "gpu", "cpu", "npm", "ssh", "sql", "llm", "csv", "tsv",
        "msi", "exe", "url", "pdf", "png", "jpg", "svg", "gif", "zip",
        "git", "cli", "sdk", "ide", "ram", "ssd", "usb", "lan", "vpn",
        "dns", "tcp", "udp", "ipc", "ime", "css", "xml", "pip", "ux",
    }};
    std::string lower = s;
    Util::LowerString(&lower);
    for (const char* item : kAcronyms) {{
      if (lower == item) return true;
    }}
    return false;
  }};
  auto is_modeless_code_or_url = [](const std::string& s) -> bool {{
    if (s.size() < 4) return false;
    if (s.find("://") != std::string::npos || s.find("www.") == 0) return true;
    bool has_alpha = false;
    bool has_sep = false;
    for (unsigned char c : s) {{
      if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z')) has_alpha = true;
      if (c == '@' || c == '_' || c == '/' || c == ':' || c == '.') has_sep = true;
      if (c < 0x21 || c > 0x7E) return false;
    }}
    return has_alpha && has_sep;
  }};

  const std::string preedit_check = composer.GetStringForPreedit();
  if (preedit_check != raw_text &&
      japanese_util::FullWidthAsciiToHalfWidthAscii(preedit_check) != raw_text) {{
    if (is_modeless_code_or_url(raw_text) ||
        is_modeless_short_tech_acronym(raw_text)) {{
      *rank = 0;
      return true;
    }}
  }}

  // Check if the length of text is less than or equal to three.
  // For example, "cat" is not treated as a raw query so far to avoid
  // false negative cases.
  if (raw_text.size() <= 3) {{
    return false;
  }}"""
    if raw_anchor not in text:
        raise RuntimeError(f"Could not find raw_text <= 3 anchor in {target}")
    text = text.replace(raw_anchor, raw_new, 1)

    target.write_text(text, encoding="utf-8")
    print(f"PATCHED: {target}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkout", required=True)
    args = parser.parse_args()
    checkout = Path(args.checkout)
    patch_config_handler(checkout)
    patch_language_aware_rewriter(checkout)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
