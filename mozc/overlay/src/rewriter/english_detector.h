#ifndef MOZC_REWRITER_ENGLISH_DETECTOR_H_
#define MOZC_REWRITER_ENGLISH_DETECTOR_H_

#include <cstddef>
#include <string>
#include <string_view>
#include <vector>

namespace mozc::fumiori {

struct EnglishPhrase {
  std::string value;
  size_t japanese_tail = std::string_view::npos;
  bool corrected = false;
  bool literal = false;
};

struct EnglishSpan {
  size_t begin;
  size_t end;
  std::string value;
};

bool IsEnglishWord(std::string_view word);
bool IsEnglishPrefix(std::string_view word);
bool IsStrongEnglish(std::string_view word);
bool CanStartEnglishPhrase(std::string_view word, bool spelling);
EnglishPhrase AnalyzeEnglishPhrase(std::string_view raw, bool spelling,
                                   bool allow_partial);
std::string_view CompleteEnglishName(std::string_view raw);
std::vector<EnglishSpan> FindMixedEnglishSpans(std::string_view raw);
std::string SegmentCompactEnglish(std::string_view raw);
std::string_view EnglishAliasForJapaneseName(std::string_view raw);
std::string EnglishTitleCase(std::string_view phrase);
std::string EnglishUpperCase(std::string_view phrase);

}  // namespace mozc::fumiori

#endif  // MOZC_REWRITER_ENGLISH_DETECTOR_H_

