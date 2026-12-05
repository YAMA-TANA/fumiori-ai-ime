#include "rewriter/english_detector.h"
#include <initializer_list>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <iterator>
#include <limits>
#include <string>
#include <string_view>
#include <vector>

namespace mozc::fumiori {
namespace {

struct Word {
  const char* text;
  uint16_t rank;
};

#include "rewriter/english_lexicon.inc"

constexpr std::array<std::string_view, 16> kTitleExceptions = {
    "a", "an", "and", "as", "at", "but", "by", "for",
    "in", "of", "on", "or", "the", "to", "via", "with"};
constexpr std::pair<std::string_view, std::string_view> kEnglishNames[] = {
    {"api", "API"}, {"cpu", "CPU"}, {"github", "GitHub"}, {"gpu", "GPU"},
    {"ime", "IME"},
    {"css", "CSS"}, {"csv", "CSV"}, {"docker", "Docker"}, {"excel", "Excel"},
    {"directml", "DirectML"}, {"onnx", "ONNX"}, {"git", "Git"},
    {"chatgpt", "ChatGPT"}, {"npm", "npm"}, {"ssh", "SSH"}, {"ram", "RAM"},
    {"ssd", "SSD"}, {"usb", "USB"}, {"cuda", "CUDA"}, {"ffmpeg", "FFmpeg"},
    {"comfyui", "ComfyUI"}, {"mozc", "Mozc"}, {"bazel", "Bazel"},
    {"vercel", "Vercel"}, {"webgpu", "WebGPU"}, {"webgl", "WebGL"},
    {"sqlite", "SQLite"}, {"sqlite3", "SQLite3"}, {"huggingface", "Hugging Face"},
    {"nodejs", "Node.js"}, {"nextjs", "Next.js"}, {"react", "React"},
    {"html", "HTML"}, {"iphone", "iPhone"}, {"javascript", "JavaScript"},
    {"json", "JSON"}, {"llm", "LLM"}, {"macos", "macOS"}, {"openai", "OpenAI"},
    {"office", "Office"}, {"pdf", "PDF"}, {"reddit", "Reddit"},
    {"powershell", "PowerShell"}, {"python", "Python"}, {"pytorch", "PyTorch"},
    {"sql", "SQL"}, {"tensorflow", "TensorFlow"}, {"typescript", "TypeScript"},
    {"windows", "Windows"}, {"yaml", "YAML"}, {"youtube", "YouTube"},
    {"adobe", "Adobe"}, {"airbnb", "Airbnb"}, {"android", "Android"},
    {"applewatch", "Apple Watch"}, {"blender", "Blender"},
    {"chrome", "Chrome"}, {"cloudflare", "Cloudflare"}, {"discord", "Discord"},
    {"dropbox", "Dropbox"}, {"firefox", "Firefox"}, {"figma", "Figma"},
    {"githubactions", "GitHub Actions"}, {"gitlab", "GitLab"}, {"gmail", "Gmail"},
    {"googlecloud", "Google Cloud"}, {"googledrive", "Google Drive"},
    {"instagram", "Instagram"}, {"ipad", "iPad"},
    {"jensenhuang", "Jensen Huang"}, {"kubernetes", "Kubernetes"},
    {"linkedin", "LinkedIn"}, {"linux", "Linux"}, {"minecraft", "Minecraft"},
    {"microsoftteams", "Microsoft Teams"}, {"neovim", "Neovim"},
    {"newyorktimes", "New York Times"}, {"nintendoswitch", "Nintendo Switch"},
    {"notion", "Notion"}, {"nvidia", "NVIDIA"}, {"obsidian", "Obsidian"},
    {"onedrive", "OneDrive"}, {"postgresql", "PostgreSQL"}, {"reactnative", "React Native"},
    {"safaribrowser", "Safari Browser"}, {"slack", "Slack"}, {"spotify", "Spotify"},
    {"starwars", "Star Wars"}, {"studioghibli", "Studio Ghibli"}, {"tiktok", "TikTok"},
    {"unrealengine", "Unreal Engine"}, {"visualstudiocode", "Visual Studio Code"},
    {"vscode", "VS Code"}, {"wikipedia", "Wikipedia"},
};

constexpr std::pair<std::string_view, std::string_view> kJapaneseNameAliases[] = {
    {"hideokojima", "Hideo Kojima"}, {"kyoto", "Kyoto"}, {"osaka", "Osaka"},
    {"shibuya", "Shibuya"}, {"shinjuku", "Shinjuku"}, {"tanaka", "Tanaka"},
    {"yamada", "Yamada"}, {"yokohama", "Yokohama"},
};

struct CompactPhrase {
  std::string_view raw;
  std::string_view value;
  bool corrected = false;
};

constexpr CompactPhrase kCompactPhrases[] = {
    {"japanasnumberone", "Japan as Number One"},
    {"thedieiscast", "The Die Is Cast"},
    {"thediascast", "The Die Is Cast", true},
    {"thedieascast", "The Die Is Cast", true},
};

bool StartsWithFolded(std::string_view lower, std::string_view spelling) {
  if (lower.size() < spelling.size()) return false;
  return std::equal(spelling.begin(), spelling.end(), lower.begin(),
                    [](char a, char b) {
                      if (a >= 'A' && a <= 'Z') a += 'a' - 'A';
                      return a == b;
                    });
}

std::string_view EnglishName(std::string_view lower) {
  const bool spaced = lower.find(' ') != std::string_view::npos;
  for (const auto& [key, value] : kEnglishNames) {
    if (lower == key) return value;
    if (spaced && lower.size() == value.size() && StartsWithFolded(lower, value)) return value;
  }
  return {};
}

CompactPhrase MatchCompactEnglish(std::string_view lower, bool spelling) {
  if (const auto value = EnglishName(lower); !value.empty()) {
    return {lower, value};
  }
  for (const auto& phrase : kCompactPhrases) {
    if (lower == phrase.raw && (spelling || !phrase.corrected)) return phrase;
  }
  return {};
}

bool IsLetter(char c) {
  return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z');
}

bool IsLiteralEnglish(std::string_view raw) {
  if (raw == "C#" || raw == "c#" || raw == "F#" || raw == "f#") return true;
  if (raw.size() < 3 || !IsLetter(raw.front()) ||
      !std::all_of(raw.begin(), raw.end(), [](unsigned char c) { return c > 32 && c < 127; })) {
    return false;
  }
  if (raw.starts_with("https://")) return raw.size() > 8;
  if (raw.starts_with("http://")) return raw.size() > 7;
  if (raw.starts_with("www.")) return raw.size() > 4;
  if (raw.size() == 3 && raw.substr(1) == "++") return true;
  const auto at = raw.find('@');
  if (at != std::string_view::npos) {
    const auto dot = raw.find('.', at + 1);
    return dot != std::string_view::npos && dot > at + 1 && dot + 2 < raw.size();
  }
  const auto dash = raw.find('-');
  return dash >= 2 && dash < raw.size() - 1 &&
         raw[dash + 1] >= '0' && raw[dash + 1] <= '9';
}

std::string Lower(std::string_view text) {
  std::string lower(text);
  for (char& ch : lower) {
    if (ch >= 'A' && ch <= 'Z') ch += 'a' - 'A';
  }
  return lower;
}

bool IsWordInput(std::string_view word) {
  return !word.empty() && word.size() <= 30 &&
         std::all_of(word.begin(), word.end(), IsLetter);
}

const Word* LowerBound(std::string_view word) {
  return std::lower_bound(std::begin(kWords), std::end(kWords), word,
                          [](const Word& entry, std::string_view key) {
                            return std::string_view(entry.text) < key;
                          });
}

int WordId(std::string_view lower) {
  const Word* word = LowerBound(lower);
  return word != std::end(kWords) && lower == word->text
             ? static_cast<int>(word - std::begin(kWords))
             : -1;
}

bool HasBigram(int left, int right) {
  if (left < 0 || right < 0) return false;
  const uint32_t pair = (static_cast<uint32_t>(left) << 16) | right;
  return std::binary_search(std::begin(kBigrams), std::end(kBigrams), pair);
}

uint32_t DeleteHash(std::string_view word) {
  uint32_t hash = 2166136261u;
  for (unsigned char c : word) hash = (hash ^ c) * 16777619u;
  return hash;
}

int EditDistance(std::string_view left, std::string_view right) {
  if (left.size() > right.size() + 2 || right.size() > left.size() + 2) return 3;
  std::array<int, 32> older{}, previous{}, current{};
  for (size_t j = 0; j <= right.size(); ++j) previous[j] = static_cast<int>(j);
  for (size_t i = 1; i <= left.size(); ++i) {
    current[0] = static_cast<int>(i);
    for (size_t j = 1; j <= right.size(); ++j) {
      current[j] = std::min({current[j - 1] + 1, previous[j] + 1,
                            previous[j - 1] + (left[i - 1] != right[j - 1])});
      if (i > 1 && j > 1 && left[i - 1] == right[j - 2] &&
          left[i - 2] == right[j - 1]) {
        current[j] = std::min(current[j], older[j - 2] + 1);
      }
    }
    older.swap(previous);
    previous.swap(current);
  }
  return previous[right.size()];
}

int CorrectSpelling(std::string_view word, int left, int right) {
  if (word.size() < 4 || word.size() > 20) return -1;
  std::vector<uint32_t> hashes{DeleteHash(word)};
  for (size_t i = 0; i < word.size(); ++i) {
    std::string once(word);
    once.erase(i, 1);
    hashes.push_back(DeleteHash(once));
    for (size_t j = i; j < once.size() && once.size() > 3; ++j) {
      std::string twice(once);
      twice.erase(j, 1);
      hashes.push_back(DeleteHash(twice));
    }
  }
  std::vector<uint16_t> ids;
  for (uint32_t hash : hashes) {
    const uint64_t key = static_cast<uint64_t>(hash) << 16;
    for (auto it = std::lower_bound(std::begin(kSpellingDeletes),
                                    std::end(kSpellingDeletes), key);
         it != std::end(kSpellingDeletes) && (*it >> 16) == hash; ++it) {
      ids.push_back(static_cast<uint16_t>(*it));
    }
  }
  std::sort(ids.begin(), ids.end());
  ids.erase(std::unique(ids.begin(), ids.end()), ids.end());
  int best = -1;
  int best_score = std::numeric_limits<int>::min();
  int second_score = best_score;
  for (uint16_t id : ids) {
    const int distance = EditDistance(word, kWords[id].text);
    const bool bigram = HasBigram(left, id) || HasBigram(id, right);
    if (distance > 2 || (distance == 2 && !bigram)) continue;
    const int score = (bigram ? 7500 : 0) - 12000 * distance - kWords[id].rank;
    if (score > best_score) {
      second_score = best_score;
      best_score = score;
      best = id;
    } else {
      second_score = std::max(second_score, score);
    }
  }
  if (best < 0 || (second_score != std::numeric_limits<int>::min() &&
                   best_score - second_score < 500)) {
    return -1;
  }
  return best;
}

std::vector<std::string_view> Split(std::string_view phrase) {
  std::vector<std::string_view> words;
  size_t start = 0;
  while (true) {
    const size_t end = phrase.find(' ', start);
    words.push_back(phrase.substr(start, end - start));
    if (end == std::string_view::npos) return words;
    start = end + 1;
  }
}

bool LooksLikeJapaneseTail(std::string_view word) {
  // Wait for at least one complete mora after the particle. In particular,
  // "wo", "wor" and "world" should remain eligible as English.
  constexpr std::array<std::string_view, 13> particles = {
      "nitsuite", "toshite", "kara", "made", "desu", "woshi", "wotsu",
      "wo", "ha", "ga", "ni", "de", "to"};
  for (std::string_view particle : particles) {
    if (!word.starts_with(particle)) continue;
    const auto tail = word.substr(particle.size());
    if (tail.size() >= 2 && tail.find_first_of("aiueo") != std::string_view::npos) {
      return true;
    }
  }
  return false;
}

}  // namespace

bool IsEnglishWord(std::string_view word) {
  return IsWordInput(word) && WordId(Lower(word)) >= 0;
}

bool IsEnglishPrefix(std::string_view word) {
  if (!IsWordInput(word)) return false;
  const std::string lower = Lower(word);
  const Word* first = LowerBound(lower);
  return first != std::end(kWords) && std::string_view(first->text).starts_with(lower);
}

bool IsStrongEnglish(std::string_view word) {
  constexpr std::array<std::string_view, 13> clusters = {
      "th", "ck", "qu", "str", "pl", "bl", "cr", "fr", "cl",
      "wr", "dr", "ld", "ght"};
  const std::string lower = Lower(word);
  if (lower.find("://") != std::string::npos ||
      lower.find_first_of("@_/\\") != std::string::npos) return true;
  return std::any_of(clusters.begin(), clusters.end(), [&](std::string_view cluster) {
    return lower.find(cluster) != std::string::npos;
  }) || lower.ends_with("ber") || lower.ends_with("ment");
}

bool CanStartEnglishPhrase(std::string_view word, bool spelling) {
  if (!IsWordInput(word) || word.size() <= 1) return false;
  const std::string lower = Lower(word);
  return !MatchCompactEnglish(lower, spelling).value.empty() ||
         WordId(lower) >= 0 || (spelling && word == lower &&
                               CorrectSpelling(lower, -1, -1) >= 0);
}

EnglishPhrase AnalyzeEnglishPhrase(std::string_view raw, bool spelling,
                                   bool allow_partial) {
  if (raw.size() > 192) return {};
  if (raw.find(' ') == std::string_view::npos) {
    if (IsLiteralEnglish(raw)) return {std::string(raw), std::string_view::npos, false, true};
    if (!IsWordInput(raw)) return {};
    const std::string lower = Lower(raw);
    // Explicit capitalization is evidence; lowercase ai/make/take still
    // compete with Japanese rather than becoming unconditional English names.
    if (raw == "AI" || raw == "UI") return {std::string(raw)};
    if (raw == "Make" || raw == "MAKE" || raw == "Take" || raw == "TAKE") {
      return {std::string(raw)};
    }
    const auto exact = MatchCompactEnglish(lower, spelling);
    if (!exact.value.empty()) {
      return {std::string(exact.value), std::string_view::npos, exact.corrected};
    }
    if (IsEnglishPrefix(lower)) return {};
    // Only an established name or phrase can split a continuous input run.
    const std::string_view input(lower);
    for (size_t n = input.size(); n-- > 3;) {
      if (!LooksLikeJapaneseTail(input.substr(n))) continue;
      const auto prefix = MatchCompactEnglish(input.substr(0, n), spelling);
      if (!prefix.value.empty()) {
        return {std::string(prefix.value), n, prefix.corrected};
      }
    }
    return {};
  }
  if (const auto name = EnglishName(Lower(raw)); !name.empty()) {
    return {std::string(name)};
  }
  const auto words = Split(raw);
  if (words.size() > 12) return {};
  const bool starts_with_name =
      !MatchCompactEnglish(Lower(words.front()), spelling).value.empty();
  std::vector<int> ids;
  ids.reserve(words.size());
  for (auto word : words) ids.push_back(IsWordInput(word) ? WordId(Lower(word)) : -1);

  EnglishPhrase result;
  bool has_evidence = false;
  bool previous_is_name = false;
  size_t offset = 0;
  for (size_t i = 0; i < words.size(); ++i) {
    const auto word = words[i];
    const bool last = i + 1 == words.size();
    const std::string lower = Lower(word);
    const int previous = i == 0 ? -1 : ids[i - 1];
    const int next = last ? -1 : ids[i + 1];
    auto known = MatchCompactEnglish(lower, spelling);
    if (ids[i] < 0 && known.value.empty()) {
      // An already established phrase can meet a Japanese particle without
      // an intervening space. Commit only the verified English prefix.
      if (last && (has_evidence || previous_is_name) && IsWordInput(word) &&
          !IsEnglishPrefix(lower)) {
        if (LooksLikeJapaneseTail(lower)) {
          result.japanese_tail = offset;
          return result;
        }
        for (size_t n = word.size(); n-- > 2;) {
          const auto prefix = lower.substr(0, n);
          const auto tail = lower.substr(n);
          const int split_word = WordId(prefix);
          const auto split = MatchCompactEnglish(prefix, spelling);
          if ((!split.value.empty() ||
               (split_word >= 0 && (HasBigram(previous, split_word) ||
                                    kWords[split_word].rank < 4000))) &&
              LooksLikeJapaneseTail(tail)) {
            if (i > 0) result.value += ' ';
            result.value.append(
                !split.value.empty() && starts_with_name ? split.value
                                                         : word.substr(0, n));
            result.japanese_tail = offset + n;
            result.corrected |= split.corrected;
            return result;
          }
        }
      }
      if (spelling && IsWordInput(word) && word == lower &&
          (!last || !IsEnglishPrefix(lower))) {
        ids[i] = CorrectSpelling(lower, previous, next);
      }
      if (ids[i] < 0) {
        if (!(last && allow_partial &&
              (((has_evidence || previous_is_name) && word.empty()) ||
               IsEnglishPrefix(word)))) return {};
      } else {
        result.corrected = true;
        known = MatchCompactEnglish(kWords[ids[i]].text, spelling);
      }
    }
    if (i > 0) result.value += ' ';
    if (!known.value.empty() &&
        (starts_with_name || known.value.find(' ') != std::string_view::npos)) {
      result.value.append(known.value);
    } else {
      result.value.append(ids[i] >= 0 && WordId(lower) != ids[i]
                              ? kWords[ids[i]].text : word);
    }
    has_evidence |= HasBigram(previous, ids[i]) ||
                    (previous_is_name && !known.value.empty()) ||
                    (i > 0 && ids[i] >= 0 && kWords[ids[i]].rank < 6000 &&
                     (IsStrongEnglish(word) || (previous >= 0 && kWords[previous].rank < 3500)));
    result.corrected |= known.corrected;
    previous_is_name = !known.value.empty();
    offset += word.size() + 1;
  }

  // During the first following word, a legal English prefix is enough to keep
  // the pending space visible. Commit requires positive evidence.
  return (has_evidence || (allow_partial && ids.back() < 0))
             ? result : EnglishPhrase{};
}

std::string_view CompleteEnglishName(std::string_view raw) {
  if (raw.size() < 4 || !IsWordInput(raw)) return {};
  const std::string lower = Lower(raw);
  if (WordId(lower) >= 0) return {};
  std::string_view completion;
  for (const auto& [key, value] : kEnglishNames) {
    if (key.size() != lower.size() + 1 || !key.starts_with(lower)) continue;
    if (!completion.empty()) return {};
    completion = value;
  }
  return completion;
}

std::string_view EnglishAliasForJapaneseName(std::string_view raw) {
  const auto lower = Lower(raw);
  for (const auto& [keys, value] : kJapaneseNameAliases) {
    if (lower == keys) return value;
  }
  return {};
}

std::vector<EnglishSpan> FindMixedEnglishSpans(std::string_view raw) {
  if (raw.size() < 3 || raw.size() > 512) return {};
  const auto phrase = AnalyzeEnglishPhrase(raw, false, false);
  if (phrase.japanese_tail == std::string_view::npos && !phrase.value.empty()) {
    return {};
  }

  const auto lower = Lower(raw);
  std::vector<EnglishSpan> spans;
  size_t start = 0;
  if (phrase.japanese_tail != std::string_view::npos) {
    spans.push_back({0, phrase.japanese_tail, phrase.value});
    start = phrase.japanese_tail;
  }
  // Work on original keystrokes, not the already transliterated kana.
  // Recognize names/acronyms and common dictionary words only at plausible
  // Japanese/English boundaries. Ambiguous complete romaji stays Japanese.
  const auto right_boundary = [](std::string_view tail, bool known) {
    if (tail.empty() || !IsLetter(tail.front())) return true;
    constexpr std::string_view endings[] = {
        "nitsuite", "toshite", "shimasu", "simasu", "shita", "shite",
        "sita", "site", "suru", "muke", "yori", "kara", "made", "desu",
        "wo", "ha", "wa", "ga", "ni", "de", "to", "no", "mo", "he"};
    for (const auto ending : endings) {
      if (tail.starts_with(ending)) {
        const auto rest = tail.substr(ending.size());
        if (rest.empty() || !IsLetter(rest.front()) ||
            rest.find_first_of("aiueo") != std::string_view::npos) return true;
        if (known && rest.size() <= 2) return true;
      }
      if (known && tail.size() >= 1 && ending.starts_with(tail)) return true;
    }
    return false;
  };
  for (size_t pos = start; pos < lower.size(); ++pos) {
    if (!IsLetter(lower[pos])) continue;
    const bool left_boundary = pos == start || !IsLetter(lower[pos - 1]) ||
        std::string_view("aiueon").find(lower[pos - 1]) != std::string_view::npos ||
        (!spans.empty() && spans.back().end == pos);
    if (!left_boundary) continue;
    const std::string_view remaining = std::string_view(lower).substr(pos);
    std::string name;
    size_t length = 0;
    const auto left = std::string_view(lower).substr(0, pos);
    // A valid Japanese reading is not enough to decide English. Only strong,
    // local technical evidence (or explicit case) makes these raw spans fixed.
    const auto starts_any = [](std::string_view input,
                               std::initializer_list<std::string_view> options) {
      return std::any_of(options.begin(), options.end(),
                         [&](auto option) { return input.starts_with(option); });
    };
    for (const auto word : {std::string_view("ai"), std::string_view("ui"),
                            std::string_view("make"), std::string_view("take")}) {
      if (!remaining.starts_with(word)) continue;
      const auto tail = remaining.substr(word.size());
      const auto typed = raw.substr(pos, word.size());
      const bool explicit_case = typed == "AI" || typed == "UI" ||
                                 typed == "Make" || typed == "MAKE" ||
                                 typed == "Take" || typed == "TAKE";
      const bool technical =
          (word == "ai" && (starts_any(tail, {"moderu", "ejento", "asistanto",
               "chatto", "kaihatu", "kaihatsu", "seisei", "dounyuu", "woseisei",
               "wokaihatu", "wokaihatsu"}) || left.ends_with("seisei"))) ||
          (word == "ui" && starts_any(tail, {"dezain", "sekkei", "konponento"})) ||
          (word == "make" && (starts_any(tail, {"komando", "fairu", "file"}) ||
               left.ends_with("birudono") || left.ends_with("komandono")));
      if (!technical && !(explicit_case && right_boundary(tail, true))) continue;
      length = word.size();
      name = word == "ai" ? "AI" : word == "ui" ? "UI" : std::string(typed);
    }
    for (const auto& [spelling, value] : kEnglishNames) {
      const size_t match = remaining.starts_with(spelling) ? spelling.size()
                         : value.find(' ') != std::string_view::npos &&
                                   StartsWithFolded(remaining, value) ? value.size() : 0;
      if (match <= length) continue;
      const auto tail = remaining.substr(match);
      // ime can also occur inside Japanese romaji (e.g. kaime). At an
      // interior lowercase boundary require a nearby technical clue.
      if (spelling == "ime" && pos != 0 && IsLetter(lower[pos - 1]) &&
          raw.substr(pos, match) == "ime" &&
          !left.ends_with("nihongo") && !left.ends_with("atarashii") &&
          !left.ends_with("ai") && !left.ends_with("windows") &&
          !starts_any(tail, {"no", "wokaihatu", "wokaihatsu", "wotukau", "wotsukau",
                            "wotukuru", "wotsukuru", "wodounyuu"})) continue;
      if (!right_boundary(tail, true)) continue;
      // Do not split a longer intact English word such as officework.
      if (!tail.empty() && IsLetter(tail.front()) &&
          IsEnglishPrefix(remaining)) continue;
      length = match;
      name = value;
    }
    // A small bounded dictionary search covers ordinary words such as push.
    // A complete vowel-final romaji-like word needs case or consonant evidence.
    size_t letters = 0;
    while (letters < remaining.size() && letters < 20 &&
           IsLetter(remaining[letters])) ++letters;
    for (size_t n = letters; n >= 4 && n > length; --n) {
      const auto word = remaining.substr(0, n);
      if (!right_boundary(remaining.substr(n), false)) continue;
      if (n < remaining.size() && IsLetter(remaining[n]) &&
          IsEnglishPrefix(remaining)) continue;
      const int id = WordId(word);
      if (id < 0 || kWords[id].rank >= 8000) continue;
      const auto typed = raw.substr(pos, n);
      const bool capitalized = typed.front() >= 'A' && typed.front() <= 'Z';
      const bool consonant_end =
          std::string_view("aiueon").find(word.back()) == std::string_view::npos;
      if (!capitalized && !consonant_end && !IsStrongEnglish(word)) continue;
      length = n;
      name = std::string(typed);
      break;
    }
    if (length > 0) {
      spans.push_back({pos, pos + length, std::move(name)});
      pos += length - 1;
      if (spans.size() == 16) break;
    }
  }
  return spans;
}

std::string SegmentCompactEnglish(std::string_view raw) {
  if (raw.size() < 9 || raw.size() > 56 ||
      !std::all_of(raw.begin(), raw.end(), IsLetter)) return {};
  const auto lower = Lower(raw);
  if (WordId(lower) >= 0) return {};

  struct Path {
    int last = -1;
    int pairs = 0;
    int count = 0;
    int names = 0;
    double score = 0.0;
    std::string value;
  };
  constexpr size_t kBeamWidth = 6;
  std::vector<std::vector<Path>> best(raw.size() + 1);
  best.front().push_back({});
  for (size_t pos = 0; pos < raw.size(); ++pos) {
    if (best[pos].empty()) continue;
    for (size_t end = pos + 1; end <= std::min(pos + 20, raw.size()); ++end) {
      const auto word = std::string_view(lower).substr(pos, end - pos);
      if (word.size() == 1 && word != "a" && word != "i") continue;
      const int id = WordId(word);
      if (id < 0 || kWords[id].rank >= 16000) continue;
      const auto name = EnglishName(word);
      for (const auto& previous : best[pos]) {
        const bool bigram = HasBigram(previous.last, id);
        Path next{id, previous.pairs + bigram, previous.count + 1,
                  previous.names + !name.empty(),
                  previous.score - 1.7 - std::log1p(kWords[id].rank) + (bigram ? 5.0 : 0.0),
                  previous.value};
        if (pos > 0) next.value += ' ';
        next.value.append(name.empty() ? raw.substr(pos, end - pos) : name);
        auto& paths = best[end];
        const auto insert = std::lower_bound(paths.begin(), paths.end(), next.score,
                                            [](const Path& p, double score) {
                                              return p.score > score;
                                            });
        paths.insert(insert, std::move(next));
        if (paths.size() > kBeamWidth) paths.pop_back();
      }
    }
  }
  for (const auto& path : best.back()) {
    if (raw.size() < 3 * static_cast<size_t>(path.count)) continue;
    if (path.pairs >= 2 || (path.pairs == 1 && path.count <= 4) ||
        (path.count >= 2 && path.count == path.names)) return path.value;
  }
  return {};
}

std::string EnglishTitleCase(std::string_view phrase) {
  const auto words = Split(phrase);
  std::string title;
  for (size_t i = 0; i < words.size(); ++i) {
    std::string word = Lower(words[i]);
    if (i > 0) title += ' ';
    if (word.empty()) continue;
    if (const auto name = EnglishName(word); !name.empty()) {
      title.append(name);
      continue;
    }
    if (i == 0 || i + 1 == words.size() ||
        std::find(kTitleExceptions.begin(), kTitleExceptions.end(), word) ==
            kTitleExceptions.end()) {
      if (word[0] >= 'a' && word[0] <= 'z') word[0] -= 'a' - 'A';
    }
    title += word;
  }
  return title;
}

std::string EnglishUpperCase(std::string_view phrase) {
  std::string upper(phrase);
  for (char& ch : upper) {
    if (ch >= 'a' && ch <= 'z') ch -= 'a' - 'A';
  }
  return upper;
}

}  // namespace mozc::fumiori

