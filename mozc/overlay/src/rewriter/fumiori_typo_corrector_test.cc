#include "rewriter/typo_corrector.h"

#include <array>
#include <initializer_list>
#include <string_view>
#include <vector>

#include "converter/attribute.h"
#include "converter/candidate.h"
#include "dictionary/dictionary_token.h"
#include "testing/gunit.h"

namespace mozc::fumiori {
namespace {

class SmallDictionary : public dictionary::DictionaryInterface {
 public:
  SmallDictionary(std::initializer_list<dictionary::Token> tokens)
      : tokens_(tokens) {}

  void LookupExact(absl::string_view key, Callback* callback) const override {
    for (const auto& token : tokens_) {
      if (token.key == key &&
          callback->OnToken(key, key, token) == Callback::TRAVERSE_DONE) return;
    }
  }

 private:
  std::vector<dictionary::Token> tokens_;
};

void Prepare(std::string_view reading, Segment* segment) {
  segment->set_key(reading);
  auto* original = segment->add_candidate();
  original->key = reading;
  original->value = reading;
  original->cost = 7500;
}

TEST(FumioriTypoCorrectorTest, GeneratesFourKindsOfJapaneseCorrections) {
  const SmallDictionary dictionary({
      {"ありがとう", "ありがとう", 2900, 1, 1, 0},
      {"です", "です", 1800, 1, 1, 0},
      {"こんにちは", "こんにちは", 2900, 1, 1, 0},
      {"げんき", "元気", 2500, 1, 1, 0},
  });
  for (const auto& [raw, kana, expected] :
       std::initializer_list<std::array<std::string_view, 3>>{
           {"argatou", "あrがとう", "ありがとう"},
           {"arigtaou", "ありがたおう", "ありがとう"},
           {"dessu", "でっす", "です"},
           {"konichiwa", "こにちわ", "こんにちは"},
           {"gemki", "げmき", "元気"}}) {
    Segment segment;
    Prepare(kana, &segment);
    EXPECT_TRUE(AddJapaneseTypingCorrections(raw, kana, dictionary, true, &segment))
        << raw;
    bool found = false;
    for (const auto* candidate : segment.candidates()) {
      if (candidate->value == expected &&
          (candidate->attributes & converter::Attribute::TYPING_CORRECTION)) found = true;
    }
    EXPECT_TRUE(found) << raw;
  }
}

TEST(FumioriTypoCorrectorTest, RespectsUserWordsAndKeepsOriginalWhenAutoIsOff) {
  const SmallDictionary dictionary({
      {"ありがとう", "ありがとう", 2900, 1, 1, 0},
      {"ありがたおう", "ありがた王", 2000, 1, 1, dictionary::Token::USER_DICTIONARY},
  });
  Segment user;
  Prepare("ありがたおう", &user);
  EXPECT_FALSE(AddJapaneseTypingCorrections("arigtaou", "ありがたおう", dictionary, true, &user));
  Segment typo;
  Prepare("あrがとう", &typo);
  EXPECT_TRUE(AddJapaneseTypingCorrections("argatou", "あrがとう", dictionary, false, &typo));
  EXPECT_EQ(typo.candidate(0).value, "あrがとう");
  EXPECT_EQ(typo.candidate(1).value, "ありがとう");
  Segment code;
  Prepare("path/to/file", &code);
  EXPECT_FALSE(AddJapaneseTypingCorrections("path/to/file", "path/to/file", dictionary, true, &code));
}

}  // namespace
}  // namespace mozc::fumiori

