#include "rewriter/english_detector.h"

#include <algorithm>
#include <string>
#include <string_view>
#include <utility>

#include "testing/gunit.h"

namespace mozc::fumiori {
namespace {

TEST(FumioriEnglishTest, RecognizesPhrasesWithoutPromotingSingleJapaneseWords) {
  EXPECT_TRUE(CanStartEnglishPhrase("japan", true));
  EXPECT_TRUE(IsEnglishPrefix("numb"));
  EXPECT_TRUE(AnalyzeEnglishPhrase("hana", true, true).value.empty());
  EXPECT_EQ(AnalyzeEnglishPhrase("japan a", true, true).value, "japan a");
  for (std::string_view phrase : {
           "japan as number one", "how to use api", "react server components",
           "thank you very much", "the quick brown fox jumps over the lazy dog",
           "see you next time", "open source software",
       }) {
    EXPECT_EQ(AnalyzeEnglishPhrase(phrase, true, false).value, phrase);
  }
  EXPECT_EQ(EnglishTitleCase("japan as number one"), "Japan as Number One");
  EXPECT_EQ(EnglishTitleCase("how to use github"), "How to Use GitHub");
  EXPECT_EQ(EnglishUpperCase("japan as number one"), "JAPAN AS NUMBER ONE");
}

TEST(FumioriEnglishTest, RecognizesTechnicalNamesAndCompactPhrases) {
  for (const auto [raw, expected] :
       {std::pair<std::string_view, std::string_view>{"python", "Python"},
        {"html", "HTML"}, {"pdf", "PDF"}, {"office", "Office"},
        {"reddit", "Reddit"}, {"youtube", "YouTube"}, {"html pdf", "HTML PDF"},
        {"japanasnumberone", "Japan as Number One"},
        {"thedieiscast", "The Die Is Cast"},
        {"thediAscast", "The Die Is Cast"}}) {
    EXPECT_EQ(AnalyzeEnglishPhrase(raw, true, false).value, expected) << raw;
  }
  EXPECT_TRUE(AnalyzeEnglishPhrase("thediascast", false, false).value.empty());
  EXPECT_TRUE(AnalyzeEnglishPhrase("thediascast", true, false).corrected);
  EXPECT_FALSE(AnalyzeEnglishPhrase("thedieiscast", true, false).corrected);
  EXPECT_EQ(CompleteEnglishName("pytho"), "Python");
  EXPECT_TRUE(CompleteEnglishName("pyth").empty());
  for (const std::string_view raw : {"ai", "hana", "konnichiha", "nihongo", "kanji"}) {
    EXPECT_TRUE(AnalyzeEnglishPhrase(raw, true, true).value.empty()) << raw;
    EXPECT_TRUE(CompleteEnglishName(raw).empty()) << raw;
  }
}

TEST(FumioriEnglishTest, ResumesJapaneseAtVerifiedBoundary) {
  constexpr std::string_view raw = "japan as number onewoyonde";
  const auto phrase = AnalyzeEnglishPhrase(raw, true, true);
  ASSERT_EQ(phrase.value, "japan as number one");
  ASSERT_NE(phrase.japanese_tail, std::string_view::npos);
  EXPECT_EQ(raw.substr(phrase.japanese_tail), "woyonde");
  EXPECT_EQ(AnalyzeEnglishPhrase("hello world", true, true).japanese_tail,
            std::string_view::npos);
}

TEST(FumioriEnglishTest, FindsIndependentEnglishSpansInJapanese) {
  constexpr std::string_view raw = "kinougithubactionsdepythonwougokasita";
  const auto spans = FindMixedEnglishSpans(raw);
  ASSERT_EQ(spans.size(), 2);
  EXPECT_EQ(raw.substr(spans[0].begin, spans[0].end - spans[0].begin), "githubactions");
  EXPECT_EQ(spans[0].value, "GitHub Actions");
  EXPECT_EQ(raw.substr(spans[1].begin, spans[1].end - spans[1].begin), "python");
  EXPECT_EQ(spans[1].value, "Python");
  EXPECT_TRUE(FindMixedEnglishSpans("aishiteimasu").empty());
  EXPECT_TRUE(FindMixedEnglishSpans("visual studio code").empty());
  EXPECT_TRUE(FindMixedEnglishSpans("python").empty());
}

TEST(FumioriEnglishTest, AmbiguousShortEnglishNeedsLocalEvidence) {
  EXPECT_TRUE(AnalyzeEnglishPhrase("ai", true, false).value.empty());
  EXPECT_TRUE(AnalyzeEnglishPhrase("make", true, false).value.empty());
  EXPECT_EQ(AnalyzeEnglishPhrase("AI", true, false).value, "AI");
  EXPECT_EQ(AnalyzeEnglishPhrase("ime", true, false).value, "IME");
  for (const auto [raw, expected] :
       {std::pair<std::string_view, std::string_view>{"aimoderuwotsukau", "AI"},
        {"nihongoimewotsukau", "IME"},
        {"makekomandowotsukau", "make"}, {"AIwotsukau", "AI"},
        {"aiwoshinjiru", ""}, {"makenai", ""}, {"takewokiru", ""},
        {"nikaimedesu", ""}}) {
    SCOPED_TRACE(raw);
    const auto spans = FindMixedEnglishSpans(raw);
    if (expected.empty()) {
      EXPECT_TRUE(std::none_of(spans.begin(), spans.end(), [](const auto& span) {
        return span.value == "AI" || span.value == "IME" ||
               span.value == "make" || span.value == "take";
      }));
    } else {
      EXPECT_TRUE(std::any_of(spans.begin(), spans.end(), [&](const auto& span) {
        return span.value == expected;
      }));
    }
  }
}

TEST(FumioriEnglishTest, MixedTechnicalWordsAndShortAcronyms) {
  for (const auto [raw, expected] :
       {std::pair<std::string_view, std::string_view>{"kinouGitHubni", "GitHub"},
        {"cpuyorimodirectmlnohougaosoi", "CPU"},
        {"windowsmukenobuildwo", "Windows"},
        {"github actionsdewindowsmuke", "GitHub Actions"},
        {"githubnipushshita", "push"},
        {"python", ""}}) {
    SCOPED_TRACE(raw);
    const auto spans = FindMixedEnglishSpans(raw);
    if (expected.empty()) {
      EXPECT_TRUE(spans.empty());
    } else {
      EXPECT_TRUE(std::any_of(spans.begin(), spans.end(), [&](const auto& span) {
        return span.value == expected;
      }));
    }
  }
  for (const std::string_view raw : {"konnichiwa", "kinouhaamegafutta",
                                     "ashitahayasumidesu", "shippaishita"}) {
    EXPECT_TRUE(FindMixedEnglishSpans(raw).empty()) << raw;
  }
  std::string long_input;
  for (int i = 0; i < 12; ++i) long_input += "kinouhaamegafutta";
  long_input += "githubni";
  const auto spans = FindMixedEnglishSpans(long_input);
  EXPECT_TRUE(std::any_of(spans.begin(), spans.end(), [](const auto& span) {
    return span.value == "GitHub";
  }));
}

TEST(FumioriEnglishTest, CompactEnglishUsesWordEvidenceAndPreservesIdentifiers) {
  EXPECT_EQ(SegmentCompactEnglish("canyousendmethefile"), "can you send me the file");
  EXPECT_EQ(SegmentCompactEnglish("thequickbrownfox"), "the quick brown fox");
  EXPECT_EQ(SegmentCompactEnglish("openaiapi"), "OpenAI API");
  EXPECT_TRUE(SegmentCompactEnglish("ashitahayasumidesu").empty());
  EXPECT_TRUE(SegmentCompactEnglish("asitamoyoroshiku").empty());
  EXPECT_TRUE(AnalyzeEnglishPhrase("yokohama", true, false).value.empty());
  EXPECT_EQ(EnglishAliasForJapaneseName("yokohama"), "Yokohama");
  for (std::string_view literal : {"GPT-4o", "C++", "C#", "https://example.com/API"}) {
    const auto phrase = AnalyzeEnglishPhrase(literal, true, false);
    EXPECT_TRUE(phrase.literal) << literal;
    EXPECT_EQ(phrase.value, literal);
  }
}

TEST(FumioriEnglishTest, ResumesJapaneseAfterNamesAndCompactPhrases) {
  for (const auto [raw, expected] :
       {std::pair<std::string_view, std::string_view>{"pythonwotsukau", "Python"},
        {"youtubewomiru", "YouTube"}, {"html woyomu", "HTML"},
        {"html pdfwoyomu", "HTML PDF"}, {"japanasnumberonewoyomu", "Japan as Number One"},
        {"thedieiscastwoyomu", "The Die Is Cast"}}) {
    const auto phrase = AnalyzeEnglishPhrase(raw, true, true);
    ASSERT_NE(phrase.japanese_tail, std::string_view::npos) << raw;
    EXPECT_EQ(phrase.value, expected) << raw;
    EXPECT_TRUE(raw.substr(phrase.japanese_tail).starts_with("wo")) << raw;
  }
  EXPECT_EQ(AnalyzeEnglishPhrase("officework", true, true).japanese_tail,
            std::string_view::npos);
}

TEST(FumioriEnglishTest, CorrectsKnownEnglishTyposOnlyInsideAPhrase) {
  auto corrected = AnalyzeEnglishPhrase("japna as numbre one", true, false);
  EXPECT_EQ(corrected.value, "japan as number one");
  EXPECT_TRUE(corrected.corrected);
  EXPECT_FALSE(AnalyzeEnglishPhrase("japan as number one", true, false).corrected);
  EXPECT_TRUE(AnalyzeEnglishPhrase("japna", true, false).value.empty());
  EXPECT_TRUE(AnalyzeEnglishPhrase("japna as numbre one", false, false).value.empty());
  EXPECT_TRUE(AnalyzeEnglishPhrase("https://example.org in code", true, false).value.empty());
}

TEST(FumioriEnglishTest, CommonPhrasesPreserveAllWords) {
  constexpr std::string_view phrases[] = {
      "please send me the report", "thank you for your time",
      "where is the train station", "i would like a cup of coffee",
      "you can read the book", "would you like to go",
      "take a look at this", "can you open the window",
      "let me tell you a story", "give me a minute",
      "i do not understand", "there is no other way",
      "what are you doing", "tell me more about it",
      "i think we should go", "help me find my keys",
      "i really do not know", "this is a good idea",
      "you are my best friend", "i will be right back",
      "lets go to the park", "he went to the store",
      "the sun is shining", "i want to go home",
      "i am looking for a job", "i am happy to help",
      "we are going to dinner", "come with me now",
      "have a nice day", "it is time to leave",
      "how did you find it", "the company has a new office",
      "let us take a break", "there might be a problem",
      "we can do it together", "have you seen this before",
      "i went to buy a new book", "we will talk about it later",
      "my office is on the second floor", "this is the first time",
      "we need to buy some food", "that is good to know",
      "the meeting starts at noon", "put the bag on the table",
      "find the answer to the question", "please try again later",
      "turn the page to continue", "i can make a cup of tea",
      "she lives in a small town", "the children are playing outside",
  };
  for (const auto text : phrases) {
    EXPECT_EQ(AnalyzeEnglishPhrase(text, true, false).value, text);
  }
}

TEST(FumioriEnglishTest, MixedInputPreservesJapaneseTailAcrossParticleTypes) {
  for (const std::string_view tail : {
      "woyonde", "wotukau", "womiru", "wokau", "wokiku", "woshirabetai",
      "wotsukaimasu", "hajuyou", "hayuumei", "gakieru", "gaaru", "gatsuzuku",
      "nitsuite", "niiru", "niokuru", "deasobu", "dekensaku", "denihongo",
      "toyomu", "karahajimeru",
  }) {
    const std::string raw = "japan as number one" + std::string(tail);
    const auto phrase = AnalyzeEnglishPhrase(raw, true, true);
    ASSERT_NE(phrase.japanese_tail, std::string::npos) << raw;
    EXPECT_EQ(phrase.value, "japan as number one");
    EXPECT_EQ(std::string_view(raw).substr(phrase.japanese_tail), tail);
  }
}

}  // namespace
}  // namespace mozc::fumiori

