#include "rewriter/typo_corrector.h"

#include <algorithm>
#include <array>
#include <limits>
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "base/japanese_util.h"
#include "base/util.h"
#include "converter/attribute.h"
#include "converter/candidate.h"
#include "dictionary/dictionary_token.h"
#include "rewriter/english_detector.h"

namespace mozc::fumiori {
namespace {

bool IsVowel(char c) {
  return std::string_view("aiueo").find(c) != std::string_view::npos;
}

std::string_view Neighbors(char c) {
  constexpr std::array<std::string_view, 26> kNeighbors = {
      "qwsz", "vghn", "xdfv", "ersfcx", "wsdr", "rtgdvc", "tyfhbv",
      "yugjnb", "ujko", "uihknm", "iojlm", "opk", "njk", "bhjm",
      "iklp", "ol", "wa", "edft", "wedxza", "rfgy", "yhji", "cfgb",
      "qase", "zsdc", "tghu", "asx"};
  return kNeighbors[c - 'a'];
}

class BestToken : public dictionary::DictionaryInterface::Callback {
 public:
  ResultType OnToken(absl::string_view, absl::string_view,
                     const dictionary::Token& token) override {
    if (token.attributes & dictionary::Token::USER_DICTIONARY) {
      user_word = true;
      return TRAVERSE_DONE;
    }
    if (!(token.attributes & dictionary::Token::SPELLING_CORRECTION) &&
        !token.value.empty() && (!best || token.cost < best->cost)) {
      best = token;
    }
    return TRAVERSE_CONTINUE;
  }

  std::optional<dictionary::Token> best;
  bool user_word = false;
};

std::map<std::string, int> GenerateReadings(std::string_view raw, bool broken) {
  std::map<std::string, int> readings;
  auto add = [&](const std::string& edit, int penalty) {
    std::string kana = japanese_util::RomanjiToHiragana(edit);
    if (Util::GetScriptType(kana) != Util::HIRAGANA) return;
    auto store = [&](std::string value, int score) {
      const auto [it, inserted] = readings.try_emplace(std::move(value), score);
      if (!inserted) it->second = std::min(it->second, score);
    };
    store(kana, penalty);
    if (kana.ends_with("わ") && edit.find("nn") != std::string::npos) {
      kana.replace(kana.size() - std::string_view("わ").size(),
                   std::string_view("わ").size(), "は");
      store(std::move(kana), penalty + 80);
    }
  };

  for (size_t i = 0; i < raw.size(); ++i) {
    const char key = raw[i];
    std::string edit(raw);
    if (i + 1 < raw.size() && key != raw[i + 1]) {
      std::swap(edit[i], edit[i + 1]);
      add(edit, 90);
    }
    if (i > 0 && key == raw[i - 1]) {
      edit.assign(raw);
      edit.erase(i, 1);
      add(edit, 110);
    }
    if (key == 'n' && i + 1 < raw.size() && IsVowel(raw[i + 1])) {
      edit.assign(raw);
      edit.insert(i, 1, 'n');
      add(edit, 150);
      // In Mozc's table "nn" consumes both letters. Keep the original n
      // available for the next mora when the missing syllable was ん.
      edit.insert(i, 1, 'n');
      add(edit, 180);
    }
    if (broken && key != 'n' && !IsVowel(key) &&
        (i + 1 == raw.size() || !IsVowel(raw[i + 1]))) {
      for (char vowel : std::string_view("aiueo")) {
        edit.assign(raw);
        edit.insert(i + 1, 1, vowel);
        add(edit, 140);
      }
    }
    for (char neighbor : Neighbors(key)) {
      edit.assign(raw);
      edit[i] = neighbor;
      add(edit, 450);
    }
  }
  return readings;
}

}  // namespace

bool AddJapaneseTypingCorrections(
    std::string_view raw, std::string_view reading,
    const dictionary::DictionaryInterface& dictionary, bool allow_live_top,
    Segment* segment) {
  if (segment == nullptr || segment->candidates_size() == 0 ||
      segment->key() != reading || raw.size() < 4 || raw.size() > 26 ||
      !std::all_of(raw.begin(), raw.end(), [](char ch) { return ch >= 'a' && ch <= 'z'; }) ||
      IsEnglishWord(raw) || Util::CharsLen(reading) <= 2) return false;

  const auto& first = segment->candidate(0);
  if (first.attributes & converter::Attribute::USER_DICTIONARY) return false;
  const std::string normalized = japanese_util::FullWidthAsciiToHalfWidthAscii(reading);
  const bool broken = Util::ContainsScriptType(normalized, Util::HIRAGANA) &&
                      Util::ContainsScriptType(normalized, Util::ALPHABET);
  if (!broken && Util::GetScriptType(reading) != Util::HIRAGANA) return false;

  BestToken original;
  dictionary.LookupExact(reading, &original);
  if (original.user_word) return false;
  const int original_cost = original.best ? original.best->cost :
      (broken ? std::numeric_limits<int>::max() : first.cost);
  if (!broken && original_cost < 5200) return false;
  struct Correction {
    int score;
    dictionary::Token token;
  };
  std::vector<Correction> candidates;
  for (const auto& [kana, penalty] : GenerateReadings(raw, broken)) {
    if (kana == reading) continue;
    BestToken alternative;
    dictionary.LookupExact(kana, &alternative);
    if (!alternative.best || alternative.user_word) continue;
    const int score = alternative.best->cost + penalty;
    if (score > original_cost - 650) continue;
    candidates.push_back({score, std::move(*alternative.best)});
  }
  std::sort(candidates.begin(), candidates.end(), [](const auto& left, const auto& right) {
    return left.score < right.score || (left.score == right.score &&
                                        left.token.value < right.token.value);
  });
  int rank = 1;
  int added = 0;
  for (size_t i = 0; i < candidates.size() && added < 3; ++i) {
    const auto& item = candidates[i];
    bool duplicate = false;
    for (const auto* candidate : segment->candidates()) {
      if (candidate->value == item.token.value) {
        duplicate = true;
        break;
      }
    }
    if (duplicate) continue;
    const bool validated = i == 0 && broken && allow_live_top &&
        (candidates.size() == 1 || candidates[1].score - item.score >= 350);
    auto* candidate = segment->insert_candidate(validated ? 0 : rank);
    candidate->key = std::string(reading);
    candidate->content_key = candidate->key;
    candidate->value = item.token.value;
    candidate->content_value = candidate->value;
    candidate->description = "誤字補正";
    candidate->lid = item.token.lid;
    candidate->rid = item.token.rid;
    candidate->cost = item.score;
    candidate->attributes = converter::Attribute::TYPING_CORRECTION |
        converter::Attribute::NO_VARIANTS_EXPANSION | converter::Attribute::NO_LEARNING;
    if (validated) {
      candidate->attributes |= converter::Attribute::REALTIME_TOP;
      ++rank;  // Reserve candidate 2 for the original spelling.
    } else {
      ++rank;
    }
    ++added;
  }
  return added != 0;
}

}  // namespace mozc::fumiori

