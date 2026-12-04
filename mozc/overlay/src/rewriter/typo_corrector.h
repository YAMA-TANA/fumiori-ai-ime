#ifndef MOZC_REWRITER_TYPO_CORRECTOR_H_
#define MOZC_REWRITER_TYPO_CORRECTOR_H_

#include <string_view>

#include "converter/segments.h"
#include "dictionary/dictionary_interface.h"

namespace mozc::fumiori {

bool AddJapaneseTypingCorrections(
    std::string_view raw, std::string_view reading,
    const dictionary::DictionaryInterface& dictionary, bool allow_live_top,
    Segment* segment);

}  // namespace mozc::fumiori

#endif  // MOZC_REWRITER_TYPO_CORRECTOR_H_

