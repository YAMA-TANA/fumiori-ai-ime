#include "rewriter/english_detector.h"

#include <algorithm>
#include <array>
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
constexpr std::array<std::pair<std::string_view, std::string_view>, 18> kTechCase = {{
    {"api", "API"}, {"cpu", "CPU"}, {"github", "GitHub"}, {"gpu", "GPU"},
    {"html", "HTML"}, {"iphone", "iPhone"}, {"javascript", "JavaScript"},
    {"json", "JSON"}, {"llm", "LLM"}, {"macos", "macOS"}, {"openai", "OpenAI"},
    {"powershell", "PowerShell"}, {"python", "Python"}, {"pytorch", "PyTorch"},
    {"sql", "SQL"}, {"tensorflow", "TensorFlow"}, {"typescript", "TypeScript"},
    {"yaml", "YAML"},
}};

bool IsLetter(char c) {
  return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z');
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
  return WordId(lower) >= 0 || (spelling && word == lower &&
                               CorrectSpelling(lower, -1, -1) >= 0);
}

EnglishPhrase AnalyzeEnglishPhrase(std::string_view raw, bool spelling,
                                   bool allow_partial) {
  if (raw.size() > 192 || raw.find(' ') == std::string_view::npos) return {};
  const auto words = Split(raw);
  if (words.size() > 12) return {};
  std::vector<int> ids;
  ids.reserve(words.size());
  for (auto word : words) ids.push_back(IsWordInput(word) ? WordId(Lower(word)) : -1);

  EnglishPhrase result;
  bool has_evidence = false;
  size_t offset = 0;
  for (size_t i = 0; i < words.size(); ++i) {
    const auto word = words[i];
    const bool last = i + 1 == words.size();
    const std::string lower = Lower(word);
    const int previous = i == 0 ? -1 : ids[i - 1];
    const int next = last ? -1 : ids[i + 1];
    if (ids[i] < 0) {
      // An already established phrase can meet a Japanese particle without
      // an intervening space. Commit only the verified English prefix.
      if (last && has_evidence && IsWordInput(word)) {
        for (size_t n = word.size(); n-- > 2;) {
          const auto prefix = lower.substr(0, n);
          const auto tail = lower.substr(n);
          const int split_word = WordId(prefix);
          if (split_word >= 0 && !IsEnglishPrefix(lower) &&
              (HasBigram(previous, split_word) || kWords[split_word].rank < 4000) &&
              LooksLikeJapaneseTail(tail)) {
            if (i > 0) result.value += ' ';
            result.value.append(word.substr(0, n));
            result.japanese_tail = offset + n;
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
              ((has_evidence && word.empty()) || IsEnglishPrefix(word)))) return {};
      } else {
        result.corrected = true;
      }
    }
    if (i > 0) result.value += ' ';
    result.value.append(ids[i] >= 0 && word != kWords[ids[i]].text &&
                                WordId(lower) != ids[i] ? kWords[ids[i]].text : word);
    has_evidence |= HasBigram(previous, ids[i]) ||
                    (i > 0 && ids[i] >= 0 && kWords[ids[i]].rank < 6000 &&
                     (IsStrongEnglish(word) || (previous >= 0 && kWords[previous].rank < 3500)));
    offset += word.size() + 1;
  }

  // During the first following word, a legal English prefix is enough to keep
  // the pending space visible. Commit requires positive evidence.
  return (has_evidence || (allow_partial && ids.back() < 0 &&
                           !words.back().empty())) ? result : EnglishPhrase{};
}

std::string EnglishTitleCase(std::string_view phrase) {
  const auto words = Split(phrase);
  std::string title;
  for (size_t i = 0; i < words.size(); ++i) {
    std::string word = Lower(words[i]);
    if (i > 0) title += ' ';
    if (word.empty()) continue;
    const auto tech = std::find_if(kTechCase.begin(), kTechCase.end(),
                                   [&](const auto& entry) { return entry.first == word; });
    if (tech != kTechCase.end()) {
      title.append(tech->second);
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

