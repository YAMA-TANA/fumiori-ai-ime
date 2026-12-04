#ifndef MOZC_REWRITER_FUMIORI_INPUT_SETTINGS_H_
#define MOZC_REWRITER_FUMIORI_INPUT_SETTINGS_H_

namespace mozc::fumiori {

struct InputSettings {
  bool auto_english_phrase = false;
  bool typo_correction = false;
  bool typo_auto_commit_live = false;
};

InputSettings GetInputSettings();

}  // namespace mozc::fumiori

#endif  // MOZC_REWRITER_FUMIORI_INPUT_SETTINGS_H_

