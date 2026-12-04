#ifndef MOZC_ENGINE_FUMIORI_SHORTCUTS_H_
#define MOZC_ENGINE_FUMIORI_SHORTCUTS_H_

#include <charconv>
#include <string>
#include <string_view>
#include <vector>

#include "base/japanese_util.h"
#include "base/util.h"

namespace mozc::engine {

inline constexpr std::string_view kEstimateReading = "あいみつもり";

inline std::vector<std::string> FindFumioriShortcut(std::string_view key) {
  std::string reading = japanese_util::FullWidthAsciiToHalfWidthAscii(
      japanese_util::KatakanaToHiragana(key));
  if (reading == kEstimateReading) return {"相見積もり", "相見積り"};

  if (reading.starts_with("るーと")) {
    const std::string_view digits = std::string_view(reading).substr(
        std::string_view("るーと").size());
    if (!digits.empty() && digits.size() <= 12 &&
        digits.find_first_not_of("0123456789") == std::string_view::npos) {
      return {"√" + std::string(digits)};
    }
  }
  if (reading.starts_with("まる")) {
    const std::string_view digits = std::string_view(reading).substr(
        std::string_view("まる").size());
    int number = -1;
    const auto end = digits.data() + digits.size();
    const auto parsed = std::from_chars(digits.data(), end, number);
    if (parsed.ec == std::errc{} && parsed.ptr == end && number >= 0 && number <= 50) {
      const char32_t codepoint = number == 0 ? U'⓪'
          : number <= 20 ? U'①' + number - 1
          : number <= 35 ? U'㉑' + number - 21
                         : U'㊱' + number - 36;
      return {Util::CodepointToUtf8(codepoint)};
    }
  }
  if (reading.starts_with("ぶんすう")) {
    reading.erase(0, std::string_view("ぶんすう").size());
    // Some romaji tables consume both n keys before the vowel in "bunno".
    if (reading == "3ぶんお1") return {"⅓"};
  }
  if (reading == "2ぶんの1" || reading == "にぶんのいち") return {"½"};
  if (reading == "3ぶんの1" || reading == "さんぶんのいち") return {"⅓"};
  if (reading == "3ぶんの2" || reading == "さんぶんのに") return {"⅔"};
  if (reading == "4ぶんの1" || reading == "よんぶんのいち") return {"¼"};
  if (reading == "4ぶんの3" || reading == "よんぶんのさん") return {"¾"};
  if (reading == "えっくすにじょう" || reading == "えっくす2じょう") return {"x²"};
  if (reading == "えいちつーおー" || reading == "えいち2おー") return {"H₂O"};
  if (reading == "しぐま") return {"Σ", "σ", "∑"};
  if (reading == "みぎやじるし") return {"→", "⇒", "⟶", "➜"};
  if (reading == "ひだりやじるし") return {"←", "⇐", "⟵"};
  if (reading == "はーと") return {"♡", "♥", "❤", "❤️"};

  const bool emoji_requested = reading.starts_with("えもじ") ||
      reading.starts_with("絵文字") || reading.ends_with("えもじ") ||
      reading.ends_with("絵文字");
  const auto matches = [&](std::string_view word) {
    return reading == word || (emoji_requested && reading.find(word) != std::string::npos);
  };
  if (matches("わらってるかお") || matches("わらっているかお") || matches("わらうかお") ||
      (emoji_requested && matches("わらい"))) return {"😂", "🤣", "😆"};
  if (matches("うれしいかお") || (emoji_requested && matches("うれしい")))
    return {"😊", "😄", "🥰"};
  if (matches("ないてるかお") || matches("ないているかお") || matches("かなしそうなかお") ||
      (emoji_requested && (matches("かなしい") || matches("ないてる") || matches("ないている"))))
    return {"😢", "😭", "🥺"};
  if (matches("おこってるかお")) return {"😠", "😡", "💢"};
  if (matches("びっくりしたかお")) return {"😮", "😲", "😳"};
  if (matches("ねむそうなかお")) return {"😴", "🥱", "💤"};
  if (matches("おいわいのくらっかー") ||
      (emoji_requested && (matches("おいわい") || matches("おめでとう"))))
    return {"🎉", "🎊", "🥳"};
  if (matches("はくしゅする") || (emoji_requested && matches("はくしゅ")))
    return {"👏", "🙌"};
  if (matches("ぐっどさいん") ||
      (emoji_requested && (matches("りょうかい") || matches("いいね"))))
    return {"👍", "👌", "🙆"};
  if (emoji_requested && (matches("ありがとう") || matches("おねがい")))
    return {"🙏", "😊", "🙇"};
  if (emoji_requested && matches("はーと")) return {"❤️", "💕", "💖"};
  if (emoji_requested && matches("ねこ")) return {"🐱", "😺", "🐈"};
  if (emoji_requested && matches("いぬ")) return {"🐶", "🐕", "🐾"};
  return {};
}

}  // namespace mozc::engine

#endif  // MOZC_ENGINE_FUMIORI_SHORTCUTS_H_
