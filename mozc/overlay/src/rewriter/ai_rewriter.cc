#include "rewriter/ai_rewriter.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <deque>
#include <fstream>
#include <map>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <sys/stat.h>
#include <thread>
#include <utility>
#include <vector>

#include "base/util.h"
#include "converter/attribute.h"
#include "converter/candidate.h"
#include "converter/segments.h"
#include "dictionary/dictionary_interface.h"
#include "rewriter/ai_ranker_client.h"
#include "rewriter/fumiori_input_settings.h"
#include "rewriter/typo_corrector.h"

namespace mozc {

namespace ai_ranker {
struct LiveRankJob {
  std::vector<BatchSegmentInput> input;
  std::wstring pipe_name;
  std::shared_ptr<std::atomic<bool>> ready =
      std::make_shared<std::atomic<bool>>(false);
  std::unique_ptr<Segments> ranked_segments;
  std::vector<size_t> indices;
  std::string preceding_text;
  std::string trailing_text;
};
}  // namespace ai_ranker

AiRewriter::AiRewriter(std::wstring pipe_name)
    : AiRewriter(nullptr, std::move(pipe_name)) {}

AiRewriter::AiRewriter(const dictionary::DictionaryInterface* dictionary,
                       std::wstring pipe_name)
    : dictionary_(dictionary), pipe_name_(std::move(pipe_name)) {
#ifdef _WIN32
  if (pipe_name_ == L"\\\\.\\pipe\\ai_ime_ranker") {
    if (const wchar_t* override = _wgetenv(L"YAMATANA_RANKER_PIPE")) {
      const std::wstring candidate(override);
      if (candidate.starts_with(L"\\\\.\\pipe\\") && candidate.size() > 9) {
        pipe_name_ = candidate;
      }
    }
  }
#endif
}

namespace {

using Clock = std::chrono::steady_clock;

bool RankPreparedBatch(const std::wstring& pipe_name, bool live,
                       const std::vector<ai_ranker::BatchSegmentInput>& batch,
                       const std::vector<size_t>& batch_segment_indices,
                       const std::string& preceding_text,
                       const std::string& trailing_text, Segments* segments);

// The converter owns the current revision. The queue holds weak references
// so keystrokes that supersede a waiting revision discard its work.
class LiveRankWorker {
 public:
  LiveRankWorker() : worker_([this] { Run(); }) {}
  ~LiveRankWorker() {
    {
      std::lock_guard lock(mutex_);
      stopping_ = true;
    }
    condition_.notify_one();
    worker_.join();
  }

  void Enqueue(const std::shared_ptr<ai_ranker::LiveRankJob>& job) {
    {
      std::lock_guard lock(mutex_);
      std::erase_if(queue_, [](const auto& entry) { return entry.expired(); });
      queue_.push_back(job);
    }
    condition_.notify_one();
  }

 private:
  void Run() {
    for (;;) {
      std::shared_ptr<ai_ranker::LiveRankJob> job;
      {
        std::unique_lock lock(mutex_);
        condition_.wait(lock, [this] { return stopping_ || !queue_.empty(); });
        if (stopping_) return;
        job = queue_.front().lock();
        queue_.pop_front();
      }
      if (!job) continue;
      // Same ranking and retry policy as Space, on a private snapshot.
      // The worker never accesses the mutable editor composition.
      RankPreparedBatch(job->pipe_name, true, job->input, job->indices,
                        job->preceding_text, job->trailing_text,
                        job->ranked_segments.get());
      job->ready->store(true);
    }
  }

  std::mutex mutex_;
  std::condition_variable condition_;
  std::deque<std::weak_ptr<ai_ranker::LiveRankJob>> queue_;
  bool stopping_ = false;
  std::thread worker_;
};

constexpr size_t kMaxAiCandidateSurfaceLimit = 10;
constexpr size_t kNormalCandidateSurfaceLimit = 9;
constexpr size_t kSupplementalCandidateSurfaceLimit = 1;
constexpr size_t kMinInternalPhraseContextChars = 4;
constexpr double kBatchHighConfidence = 0.65;
constexpr double kRetryMinimumConfidence = 0.55;

int RemainingBudgetMs(const Clock::time_point& deadline) {
  const auto now = Clock::now();
  if (now >= deadline) return 0;
  return static_cast<int>(
      std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now)
          .count());
}

bool IsRerankableSegment(const converter::Segment& segment) {
  // Never overwrite segments whose boundaries were explicitly fixed/resized
  // by the user, or whose rank-1 candidate comes from the user dictionary.
  if (segment.segment_type() != converter::Segment::FREE) {
    return false;
  }
  if (segment.candidates_size() > 0 &&
      (segment.candidate(0).attributes &
       converter::Attribute::USER_DICTIONARY)) {
    return false;
  }
  return true;
}

bool SegmentContainsSurface(const converter::Segment& segment,
                            absl::string_view value) {
  for (size_t i = 0; i < segment.candidates_size(); ++i) {
    if (segment.candidate(i).value == value) return true;
  }
  return false;
}

// Lightweight mtime-cached loader for %LOCALAPPDATA%\YamatanaAIIME\user_dictionary.json
// so words added from Fumiori's modern Dictionary UI appear immediately in both
// live conversion and explicit conversion without restarting Mozc.
class LocalUserDictionaryCache {
 public:
  std::vector<std::string> Lookup(absl::string_view reading) {
    RefreshIfNeeded();
    std::lock_guard<std::mutex> lock(mutex_);
    const auto it = entries_.find(std::string(reading));
    if (it == entries_.end()) return {};
    return it->second;
  }

 private:
  static std::string ResolvePath() {
    if (const char* override_path = std::getenv("YAMATANA_USER_DICT_PATH")) {
      if (override_path[0] != '\0') return std::string(override_path);
    }
#ifdef _WIN32
    if (const char* local_app_data = std::getenv("LOCALAPPDATA")) {
      if (local_app_data[0] != '\0') {
        return std::string(local_app_data) +
               "\\YamatanaAIIME\\user_dictionary.json";
      }
    }
#endif
    return {};
  }

  static bool ReadJsonStringField(const std::string& content, size_t start,
                                  size_t end, const char* key,
                                  std::string* out) {
    const std::string needle = std::string("\"") + key + "\"";
    const size_t pos = content.find(needle, start);
    if (pos == std::string::npos || pos >= end) return false;
    const size_t colon = content.find(':', pos + needle.size());
    if (colon == std::string::npos || colon >= end) return false;
    const size_t q1 = content.find('"', colon + 1);
    if (q1 == std::string::npos || q1 >= end) return false;
    std::string decoded;
    for (size_t i = q1 + 1; i < end; ++i) {
      const char c = content[i];
      if (c == '\\' && i + 1 < end) {
        const char next = content[++i];
        if (next == '"' || next == '\\' || next == '/') {
          decoded.push_back(next);
        } else if (next == 'n') {
          decoded.push_back('\n');
        } else if (next == 't') {
          decoded.push_back('\t');
        } else if (next == 'u' && i + 4 < end) {
          unsigned int cp = 0;
          bool ok = true;
          for (int k = 1; k <= 4; ++k) {
            const char h = content[i + k];
            cp <<= 4;
            if (h >= '0' && h <= '9') cp |= (h - '0');
            else if (h >= 'a' && h <= 'f') cp |= (h - 'a' + 10);
            else if (h >= 'A' && h <= 'F') cp |= (h - 'A' + 10);
            else { ok = false; break; }
          }
          if (ok) {
            i += 4;
            if (cp < 0x80) {
              decoded.push_back(static_cast<char>(cp));
            } else if (cp < 0x800) {
              decoded.push_back(static_cast<char>(0xC0 | (cp >> 6)));
              decoded.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
            } else {
              decoded.push_back(static_cast<char>(0xE0 | (cp >> 12)));
              decoded.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
              decoded.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
            }
          }
        }
      } else if (c == '"') {
        *out = std::move(decoded);
        return true;
      } else {
        decoded.push_back(c);
      }
    }
    return false;
  }

  void RefreshIfNeeded() {
    const auto now = Clock::now();
    {
      std::lock_guard<std::mutex> lock(mutex_);
      if (checked_once_ &&
          std::chrono::duration_cast<std::chrono::milliseconds>(
              now - last_checked_)
                  .count() < 500) {
        return;
      }
      last_checked_ = now;
      checked_once_ = true;
    }
    const std::string path = ResolvePath();
    if (path.empty()) return;
    struct stat st {};
    if (stat(path.c_str(), &st) != 0) {
      std::lock_guard<std::mutex> lock(mutex_);
      if (!entries_.empty()) {
        entries_.clear();
        last_mtime_ = 0;
        last_size_ = 0;
      }
      return;
    }
    {
      std::lock_guard<std::mutex> lock(mutex_);
      if (path == last_path_ && st.st_mtime == last_mtime_ &&
          static_cast<size_t>(st.st_size) == last_size_) {
        return;
      }
    }
    std::ifstream in(path, std::ios::binary);
    if (!in.is_open()) return;
    std::ostringstream ss;
    ss << in.rdbuf();
    const std::string content = ss.str();
    std::map<std::string, std::vector<std::string>> parsed;
    const size_t entries_pos = content.find("\"entries\"");
    if (entries_pos != std::string::npos) {
      size_t cursor = content.find('[', entries_pos);
      while (cursor != std::string::npos && cursor < content.size()) {
        const size_t obj_start = content.find('{', cursor);
        if (obj_start == std::string::npos) break;
        const size_t obj_end = content.find('}', obj_start + 1);
        if (obj_end == std::string::npos) break;
        std::string reading;
        std::string word;
        if (ReadJsonStringField(content, obj_start, obj_end, "reading",
                                &reading) &&
            ReadJsonStringField(content, obj_start, obj_end, "word", &word) &&
            !reading.empty() && !word.empty()) {
          auto& bucket = parsed[reading];
          if (std::find(bucket.begin(), bucket.end(), word) == bucket.end()) {
            bucket.push_back(word);
          }
        }
        cursor = obj_end + 1;
      }
    }
    std::lock_guard<std::mutex> lock(mutex_);
    entries_ = std::move(parsed);
    last_path_ = path;
    last_mtime_ = st.st_mtime;
    last_size_ = static_cast<size_t>(st.st_size);
  }

  std::mutex mutex_;
  bool checked_once_ = false;
  Clock::time_point last_checked_{};
  std::string last_path_;
  time_t last_mtime_ = 0;
  size_t last_size_ = 0;
  std::map<std::string, std::vector<std::string>> entries_;
};

LocalUserDictionaryCache& SharedUserDictionary() {
  static LocalUserDictionaryCache* const cache = new LocalUserDictionaryCache();
  return *cache;
}

bool ApplyLocalUserDictionary(Segments* segments) {
  if (segments == nullptr) return false;
  bool modified = false;
  for (size_t i = 0; i < segments->conversion_segments_size(); ++i) {
    converter::Segment* segment = segments->mutable_conversion_segment(i);
    if (segment == nullptr || segment->candidates_size() == 0) continue;
    const std::vector<std::string> words =
        SharedUserDictionary().Lookup(segment->key());
    if (words.empty()) continue;
    // Insert highest-priority user word at rank 0 (or move existing candidate).
    for (auto it = words.rbegin(); it != words.rend(); ++it) {
      const std::string& word = *it;
      int existing = -1;
      for (size_t c = 0; c < segment->candidates_size(); ++c) {
        if (segment->candidate(c).value == word) {
          existing = static_cast<int>(c);
          break;
        }
      }
      if (existing == 0) {
        segment->mutable_candidate(0)->attributes |=
            converter::Attribute::USER_DICTIONARY;
        continue;
      }
      if (existing > 0) {
        segment->move_candidate(existing, 0);
        segment->mutable_candidate(0)->attributes |=
            converter::Attribute::USER_DICTIONARY;
        modified = true;
      } else {
        converter::Candidate* cand = segment->insert_candidate(0);
        *cand = segment->candidate(1);
        cand->key = std::string(segment->key());
        cand->content_key = cand->key;
        cand->value = word;
        cand->content_value = word;
        cand->attributes |= converter::Attribute::USER_DICTIONARY;
        modified = true;
      }
    }
  }
  return modified;
}

bool SegmentHasWidthOrAsciiAlternative(const converter::Segment& segment) {
  for (size_t i = 0; i < segment.candidates_size() && i < 10; ++i) {
    const absl::string_view v = segment.candidate(i).value;
    if (Util::ContainsScriptType(v, Util::ALPHABET) ||
        Util::ContainsScriptType(v, Util::NUMBER)) {
      return true;
    }
  }
  return false;
}

// These are deliberately small, high-value supplements.  Mozc's dictionary
// remains the source of truth for ordinary words; this table only repairs
// numeric/abbreviation spans that the converter commonly splits before the
// AI rewriter gets a chance to compare them as one phrase.
struct SupplementalSurfaceSpec {
  const char* reading;
  const char* surface;
};

const std::vector<SupplementalSurfaceSpec>& SupplementalSurfaceSpecs() {
  static const std::vector<SupplementalSurfaceSpec> kSpecs = {
      {"えーぴーあい", "API"},
      {"えーぴーあいれんけい", "API連携"},
      {"けんしん", "健診"},
      {"じゅうごにち", "15日"},
      {"にせんにじゅうろくねんど", "2026年度"},
      {"じゅっこ", "10個"},
      {"さんじ", "3時"},
      {"ごにん", "5人"},
      {"だいごい", "第5位"},
      {"いちい", "1位"},
  };
  return kSpecs;
}

std::vector<std::string> SupplementalSurfacesForReading(
    absl::string_view reading) {
  std::vector<std::string> result;
  size_t longest_bytes = 0;
  const char* selected_surface = nullptr;
  for (const SupplementalSurfaceSpec& spec : SupplementalSurfaceSpecs()) {
    const absl::string_view key(spec.reading);
    if (reading.size() < key.size() ||
        reading.substr(0, key.size()) != key || key.size() <= longest_bytes) {
      continue;
    }
    longest_bytes = key.size();
    selected_surface = spec.surface;
  }
  if (selected_surface != nullptr) {
    result.emplace_back(selected_surface);
    result.back().append(reading.substr(longest_bytes).data(),
                         reading.substr(longest_bytes).size());
  }
  return result;
}

size_t SupplementalPrefixChars(absl::string_view reading) {
  size_t longest_bytes = 0;
  for (const SupplementalSurfaceSpec& spec : SupplementalSurfaceSpecs()) {
    const absl::string_view key(spec.reading);
    if (reading.size() >= key.size() &&
        reading.substr(0, key.size()) == key) {
      longest_bytes = std::max(longest_bytes, key.size());
    }
  }
  if (longest_bytes == 0) return 0;
  return Util::CharsLen(reading.substr(0, longest_bytes));
}

void AddSupplementalCandidates(converter::Segment* segment) {
  if (segment == nullptr || segment->candidates_size() == 0) return;
  const std::vector<std::string> supplements =
      SupplementalSurfacesForReading(segment->key());
  for (const std::string& value : supplements) {
    if (SegmentContainsSurface(*segment, value)) continue;
    converter::Candidate* candidate = segment->add_candidate();
    *candidate = segment->candidate(0);
    candidate->key = std::string(segment->key());
    candidate->content_key = candidate->key;
    candidate->value = value;
    candidate->content_value = value;
    candidate->attributes |= converter::Attribute::SUPPLEMENTAL_MODEL |
                             converter::Attribute::NO_LEARNING;
    candidate->cost += 100000;
    candidate->wcost += 100000;
  }
}

std::string SegmentTopSurface(const converter::Segment& segment) {
  if (segment.candidates_size() > 0) {
    return std::string(segment.candidate(0).value);
  }
  return std::string(segment.key());
}

std::string FullReading(const Segments& segments) {
  std::string reading;
  for (const converter::Segment& segment : segments.conversion_segments()) {
    reading.append(segment.key().data(), segment.key().size());
  }
  return reading;
}

std::string ContextBeforeSegment(const Segments& segments, size_t index,
                                 absl::string_view document_prefix) {
  std::string context(document_prefix);
  for (size_t i = 0; i < index; ++i) {
    context.append(SegmentTopSurface(segments.conversion_segment(i)));
  }
  return context;
}

std::string ContextAfterSegment(const Segments& segments, size_t index,
                                absl::string_view document_suffix) {
  std::string context;
  for (size_t i = index + 1; i < segments.conversion_segments_size(); ++i) {
    context.append(SegmentTopSurface(segments.conversion_segment(i)));
  }
  context.append(document_suffix.data(), document_suffix.size());
  return context;
}

bool ParseCandidateId(absl::string_view id, size_t candidate_count,
                      size_t* index) {
  if (index == nullptr || id.size() < 2 || id[0] != 'c') return false;
  size_t parsed = 0;
  for (size_t pos = 1; pos < id.size(); ++pos) {
    const char c = id[pos];
    if (c < '0' || c > '9') return false;
    parsed = parsed * 10 + static_cast<size_t>(c - '0');
    if (parsed >= candidate_count) return false;
  }
  *index = parsed;
  return true;
}

std::vector<size_t> SelectDistinctCandidateSurfaces(
    const converter::Segment& segment) {
  std::vector<size_t> selected;
  std::vector<size_t> supplemental;
  std::vector<std::string> surfaces;
  selected.reserve(kMaxAiCandidateSurfaceLimit);
  supplemental.reserve(kSupplementalCandidateSurfaceLimit);
  surfaces.reserve(kMaxAiCandidateSurfaceLimit);
  for (size_t i = 0; i < segment.candidates_size(); ++i) {
    const std::string value(segment.candidate(i).value);
    if (std::find(surfaces.begin(), surfaces.end(), value) != surfaces.end()) {
      continue;
    }
    if (segment.candidate(i).attributes &
        converter::Attribute::SUPPLEMENTAL_MODEL) {
      supplemental.push_back(i);
      continue;
    }
    if (surfaces.size() < kNormalCandidateSurfaceLimit) {
      selected.push_back(i);
      surfaces.push_back(value);
    }
  }

  // Reserve one slot for a high-value numeric/abbreviation supplement when
  // one exists, but fill all ten slots with ordinary candidates otherwise.
  if (!supplemental.empty() && selected.size() >= kMaxAiCandidateSurfaceLimit) {
    selected.pop_back();
    surfaces.pop_back();
  }
  for (const size_t index : supplemental) {
    if (selected.size() >= kMaxAiCandidateSurfaceLimit ||
        selected.size() >= kNormalCandidateSurfaceLimit +
                                kSupplementalCandidateSurfaceLimit) {
      break;
    }
    const std::string value(segment.candidate(index).value);
    if (std::find(surfaces.begin(), surfaces.end(), value) != surfaces.end()) {
      continue;
    }
    selected.push_back(index);
    surfaces.push_back(value);
  }

  // If no supplement was present, or a duplicate supplement did not consume
  // the reserved slot, use the remaining ordinary candidates up to ten.
  for (size_t i = 0; i < segment.candidates_size() &&
                     selected.size() < kMaxAiCandidateSurfaceLimit; ++i) {
    const std::string value(segment.candidate(i).value);
    if (segment.candidate(i).attributes &
            converter::Attribute::SUPPLEMENTAL_MODEL ||
        std::find(surfaces.begin(), surfaces.end(), value) != surfaces.end()) {
      continue;
    }
    selected.push_back(i);
    surfaces.push_back(value);
  }
  return selected;
}

size_t SharedCandidateContextChars(absl::string_view left,
                                   absl::string_view right) {
  const std::vector<std::string> left_chars =
      Util::SplitStringToUtf8Chars(left);
  const std::vector<std::string> right_chars =
      Util::SplitStringToUtf8Chars(right);
  const size_t limit = std::min(left_chars.size(), right_chars.size());
  size_t prefix = 0;
  while (prefix < limit && left_chars[prefix] == right_chars[prefix]) {
    ++prefix;
  }
  size_t suffix = 0;
  while (suffix < limit - prefix &&
         left_chars[left_chars.size() - 1 - suffix] ==
             right_chars[right_chars.size() - 1 - suffix]) {
    ++suffix;
  }
  return prefix + suffix;
}

struct SharedCandidateAffixes {
  std::string prefix;
  std::string suffix;
  size_t prefix_chars = 0;
  size_t suffix_chars = 0;
};

std::string JoinUtf8Chars(const std::vector<std::string>& chars, size_t begin,
                          size_t count) {
  std::string result;
  for (size_t i = begin; i < begin + count && i < chars.size(); ++i) {
    result.append(chars[i]);
  }
  return result;
}

SharedCandidateAffixes SharedCandidateAffixesForSegment(
    const converter::Segment& segment,
    const std::vector<size_t>& selected_indices) {
  SharedCandidateAffixes result;
  if (selected_indices.size() < 2) return result;

  std::vector<std::vector<std::string>> candidate_chars;
  candidate_chars.reserve(selected_indices.size());
  for (const size_t index : selected_indices) {
    if (index >= segment.candidates_size()) return {};
    candidate_chars.push_back(
        Util::SplitStringToUtf8Chars(segment.candidate(index).value));
  }

  const size_t shortest = std::min_element(
      candidate_chars.begin(), candidate_chars.end(),
      [](const auto& left, const auto& right) {
        return left.size() < right.size();
      })->size();
  size_t prefix_chars = shortest;
  for (size_t position = 0; position < prefix_chars; ++position) {
    for (size_t candidate = 1; candidate < candidate_chars.size();
         ++candidate) {
      if (candidate_chars[0][position] != candidate_chars[candidate][position]) {
        prefix_chars = position;
        break;
      }
    }
    if (prefix_chars != shortest && prefix_chars == position) break;
  }

  size_t suffix_chars = shortest - prefix_chars;
  for (size_t position = 0; position < suffix_chars; ++position) {
    for (size_t candidate = 1; candidate < candidate_chars.size();
         ++candidate) {
      if (candidate_chars[0][candidate_chars[0].size() - 1 - position] !=
          candidate_chars[candidate][candidate_chars[candidate].size() - 1 -
                                    position]) {
        suffix_chars = position;
        break;
      }
    }
    if (suffix_chars != shortest - prefix_chars && suffix_chars == position) {
      break;
    }
  }

  if (prefix_chars + suffix_chars < kMinInternalPhraseContextChars) {
    return {};
  }
  result.prefix_chars = prefix_chars;
  result.suffix_chars = suffix_chars;
  result.prefix = JoinUtf8Chars(candidate_chars[0], 0, prefix_chars);
  result.suffix = JoinUtf8Chars(candidate_chars[0],
                                candidate_chars[0].size() - suffix_chars,
                                suffix_chars);
  return result;
}

std::string CandidateFocusText(absl::string_view value,
                               const SharedCandidateAffixes& affixes) {
  if (affixes.prefix_chars == 0 && affixes.suffix_chars == 0) {
    return std::string(value);
  }
  const std::vector<std::string> chars = Util::SplitStringToUtf8Chars(value);
  if (chars.size() <= affixes.prefix_chars + affixes.suffix_chars) {
    return std::string(value);
  }
  return JoinUtf8Chars(chars, affixes.prefix_chars,
                       chars.size() - affixes.prefix_chars - affixes.suffix_chars);
}

std::string AppendIfNotAlreadyAtEnd(std::string base,
                                    absl::string_view suffix) {
  if (suffix.empty() ||
      (base.size() >= suffix.size() &&
       base.compare(base.size() - suffix.size(), suffix.size(), suffix) == 0)) {
    return base;
  }
  base.append(suffix.data(), suffix.size());
  return base;
}

std::string RawAsciiForSegment(const Segments& segments, size_t index,
                               const composer::ComposerData& composer) {
  const auto& segment = segments.conversion_segment(index);
  size_t start = 0;
  for (size_t i = 0; i < index; ++i) {
    start += segments.conversion_segment(i).key_len();
  }
  std::string actual;
  Util::Utf8SubString(composer.GetQueryForConversion(), start, segment.key_len(),
                      &actual);
  if (actual != segment.key()) return {};
  std::string raw = composer.GetRawSubString(start, segment.key_len());
  if (raw.size() > 512 || !std::all_of(raw.begin(), raw.end(),
          [](unsigned char ch) { return ch >= 0x20 && ch <= 0x7e; })) return {};
  return raw;
}

bool AddAmbiguousLatinCandidate(std::string raw, converter::Segment* segment) {
  if (raw.size() < 2 || raw.size() > 5 || segment->candidates_size() == 0) return false;
  std::string lower = raw;
  Util::LowerString(&lower);
  constexpr std::string_view kAlternatives[] = {
      "ai", "ui", "app", "make", "take", "code", "data", "log", "run", "test",
  };
  if (std::find(std::begin(kAlternatives), std::end(kAlternatives), lower) ==
      std::end(kAlternatives)) return false;
  if (lower == "ai") raw = "AI";
  if (lower == "ui") raw = "UI";
  for (const auto* candidate : segment->candidates()) {
    if (candidate->value == raw) return false;
  }
  const int index = static_cast<int>(std::min<size_t>(4, segment->candidates_size()));
  auto* candidate = segment->insert_candidate(index);
  candidate->key = candidate->content_key = segment->key();
  candidate->value = candidate->content_value = raw;
  candidate->attributes = converter::Attribute::ENGLISH |
                          converter::Attribute::NO_LEARNING |
                          converter::Attribute::NO_VARIANTS_EXPANSION;
  return true;
}

ai_ranker::BatchSegmentInput BuildBatchSegmentInput(
    const Segments& segments, size_t index, absl::string_view document_prefix,
    absl::string_view document_suffix,
    const composer::ComposerData* composer = nullptr) {
  const converter::Segment& segment = segments.conversion_segment(index);
  const std::vector<size_t> selected_indices =
      SelectDistinctCandidateSurfaces(segment);
  const SharedCandidateAffixes affixes =
      SharedCandidateAffixesForSegment(segment, selected_indices);

  std::string preceding = ContextBeforeSegment(segments, index, document_prefix);
  preceding = AppendIfNotAlreadyAtEnd(std::move(preceding), affixes.prefix);
  std::string following = affixes.suffix;
  following.append(ContextAfterSegment(segments, index, document_suffix));

  std::vector<ai_ranker::CandidateInput> input;
  input.reserve(selected_indices.size());
  for (const size_t candidate_index : selected_indices) {
    const converter::Candidate& candidate = segment.candidate(candidate_index);
    input.push_back({"c" + std::to_string(candidate_index),
                     CandidateFocusText(candidate.value, affixes),
                     static_cast<int>(input.size() + 1), candidate.value,
                     (candidate.attributes & converter::Attribute::TYPING_CORRECTION) != 0});
  }
  ai_ranker::BatchSegmentInput result{
      "s" + std::to_string(index), std::move(preceding), std::move(following),
      std::string(segment.key()), std::move(input)};
  if (segments.conversion_segments_size() <= 24) {
    result.document_preceding_text = document_prefix;
    result.document_following_text = document_suffix;
    for (const auto& item : segments.conversion_segments()) {
      result.composition_readings.emplace_back(item.key());
    }
  }
  if (composer != nullptr) {
    result.raw_ascii = RawAsciiForSegment(segments, index, *composer);
  }
  return result;
}

std::vector<ai_ranker::BatchSegmentInput> BuildUserFeedbackBatch(
    const ConversionRequest& request, const Segments& segments) {
  std::string base_preceding(request.context().preceding_text());
  if (base_preceding.empty()) {
    base_preceding = segments.history_value();
  }
  std::string base_following(request.context().following_text());
  std::vector<ai_ranker::BatchSegmentInput> feedback;
  for (size_t index = 0; index < segments.conversion_segments_size(); ++index) {
    const converter::Segment& segment = segments.conversion_segment(index);
    if (segment.candidates_size() < 2) continue;
    const converter::Candidate& committed = segment.candidate(0);
    // If the user committed a candidate OTHER than an AI-promoted RERANKED
    // candidate, treat this as an explicit human override and teach the AI.
    if (committed.attributes & converter::Attribute::RERANKED) continue;
    std::string rejected_value;
    for (size_t c = 1; c < segment.candidates_size(); ++c) {
      if (segment.candidate(c).attributes & converter::Attribute::RERANKED) {
        rejected_value = std::string(segment.candidate(c).value);
        break;
      }
    }
    if (rejected_value.empty() || rejected_value == committed.value) continue;
    std::vector<ai_ranker::CandidateInput> pair = {
        {"c0", std::string(committed.value), 1},
        {"c1", std::move(rejected_value), 2},
    };
    feedback.push_back({
        "fb" + std::to_string(index),
        ContextBeforeSegment(segments, index, base_preceding),
        ContextAfterSegment(segments, index, base_following),
        std::string(segment.key().data(), segment.key().size()),
        std::move(pair),
    });
  }
  return feedback;
}

bool HasCandidateInternalPhraseContext(const converter::Segment& segment) {
  if (segment.candidates_size() < 2) return false;
  const std::vector<size_t> selected =
      SelectDistinctCandidateSurfaces(segment);
  if (selected.size() < 2) return false;
  const std::string baseline(segment.candidate(selected[0]).value);
  for (size_t position = 1; position < selected.size(); ++position) {
    if (SharedCandidateContextChars(
            baseline, segment.candidate(selected[position]).value) >=
        kMinInternalPhraseContextChars) {
      return true;
    }
  }
  return false;
}

void MarkRerankedCandidate(converter::Candidate* candidate) {
  if (candidate == nullptr) return;
  candidate->attributes |= converter::Attribute::RERANKED;
  // The renderer displays descriptions in its side column. Keep the original
  // description, but give an AI-promoted winner a compact chain badge so
  // multiple promoted segments read as one conversion streak.
  if (candidate->description.find("CHAIN") == std::string::npos) {
    if (!candidate->description.empty()) {
      candidate->description.append("  ");
    }
    candidate->description.append("CHAIN +1");
  }
}

bool ApplySelectedPermutation(
    converter::Segment* segment,
    const std::vector<ai_ranker::RankedCandidate>& ranked,
    const std::vector<size_t>& selected_indices) {
  if (segment == nullptr || ranked.size() != selected_indices.size()) {
    return false;
  }
  const size_t candidate_count = segment->candidates_size();
  std::vector<size_t> desired;
  desired.reserve(candidate_count);
  std::vector<bool> seen(candidate_count, false);
  for (size_t rank = 0; rank < ranked.size(); ++rank) {
    const std::string& id = ranked[rank].id;
    size_t index = 0;
    if (!ParseCandidateId(id, candidate_count, &index)) return false;
    if (seen[index] || ranked[rank].rank != static_cast<int>(rank + 1)) {
      return false;
    }
    if (std::find(selected_indices.begin(), selected_indices.end(), index) ==
        selected_indices.end()) {
      return false;
    }
    seen[index] = true;
    desired.push_back(index);
  }
  for (size_t index : selected_indices) {
    if (index >= candidate_count || !seen[index]) return false;
  }
  // Ranked representatives go first.  Duplicate surfaces and candidates below
  // the neural comparison window retain their original relative order.
  for (size_t i = 0; i < candidate_count; ++i) {
    if (!seen[i]) desired.push_back(i);
  }

  const bool top_promoted = !desired.empty() && desired[0] != 0;
  std::vector<size_t> current_ids(candidate_count);
  for (size_t i = 0; i < candidate_count; ++i) current_ids[i] = i;
  std::vector<std::pair<int, int>> moves;
  moves.reserve(candidate_count);
  for (size_t target = 0; target < candidate_count; ++target) {
    const auto current_it =
        std::find(current_ids.begin() + target, current_ids.end(),
                  desired[target]);
    if (current_it == current_ids.end()) return false;
    const size_t current = static_cast<size_t>(
        std::distance(current_ids.begin(), current_it));
    if (current != target) {
      moves.emplace_back(static_cast<int>(current),
                         static_cast<int>(target));
      const size_t moved = current_ids[current];
      current_ids.erase(current_ids.begin() + current);
      current_ids.insert(current_ids.begin() + target, moved);
    }
  }
  if (moves.empty()) return false;
  for (const auto [current, target] : moves) {
    segment->move_candidate(current, target);
  }
  if (top_promoted) {
    MarkRerankedCandidate(segment->mutable_candidate(0));
  }
  return true;
}

std::optional<size_t> EligibleWinner(
    const converter::Segment* segment,
    const ai_ranker::BatchSegmentResult& result, double minimum_confidence) {
  if (segment == nullptr || result.confidence < minimum_confidence) {
    return std::nullopt;
  }
  size_t winner_index = 0;
  if (!ParseCandidateId(result.winner_id, segment->candidates_size(),
                        &winner_index) || winner_index == 0) {
    return std::nullopt;
  }
  if ((segment->candidate(winner_index).attributes &
       converter::Attribute::TYPING_CORRECTION) &&
      (!fumiori::GetInputSettings().typo_auto_commit_live ||
       result.confidence < 0.9)) {
    return std::nullopt;
  }
  return winner_index;
}

bool ApplyWinner(converter::Segment* segment,
                 const ai_ranker::BatchSegmentResult& result,
                 double minimum_confidence) {
  const auto winner = EligibleWinner(segment, result, minimum_confidence);
  if (!winner) return false;
  segment->move_candidate(static_cast<int>(*winner), 0);
  MarkRerankedCandidate(segment->mutable_candidate(0));
  return true;
}

bool ApplyBatchOrder(converter::Segment* segment,
                     const ai_ranker::BatchSegmentResult& result,
                     double minimum_confidence, bool allow_promotion = true) {
  if (result.candidate_order.empty()) {
    return allow_promotion && ApplyWinner(segment, result, minimum_confidence);
  }
  const std::string first = "c" + std::to_string(
      allow_promotion ? EligibleWinner(segment, result, minimum_confidence).value_or(0)
                      : 0);
  if (std::find(result.candidate_order.begin(), result.candidate_order.end(), first) ==
      result.candidate_order.end()) {
    return false;
  }
  std::vector<ai_ranker::RankedCandidate> order{{first, 0.0, 1}};
  for (const auto& id : result.candidate_order) {
    if (id != first) order.push_back({id, 0.0, static_cast<int>(order.size() + 1)});
  }
  return ApplySelectedPermutation(segment, order, SelectDistinctCandidateSurfaces(*segment));
}

bool RankPreparedBatch(const std::wstring& pipe_name, bool live,
                       const std::vector<ai_ranker::BatchSegmentInput>& batch,
                       const std::vector<size_t>& batch_segment_indices,
                       const std::string& preceding_text,
                       const std::string& trailing_text, Segments* segments) {
  const auto deadline = Clock::now() +
      std::chrono::milliseconds(ai_ranker::kDefaultTimeoutMs);
  ai_ranker::Client client(pipe_name);
  auto rank = [&](const std::vector<ai_ranker::BatchSegmentInput>& input,
                  std::vector<ai_ranker::BatchSegmentResult>* output) {
    const int budget = RemainingBudgetMs(deadline);
    if (budget <= 0) return false;
    // Keep realtime transport/telemetry separate, not the ranking policy.
    return live ? client.RankRealtimeBatch(input, budget, output)
                : client.RankBatch(input, budget, output);
  };
  std::vector<ai_ranker::BatchSegmentResult> initial_results;
  if (!rank(batch, &initial_results)) {
    return false;
  }

  std::vector<size_t> retry_indices;
  retry_indices.reserve(batch.size());
  bool any_reordered = false;
  for (size_t batch_index = 0; batch_index < batch.size(); ++batch_index) {
    const auto result_it = std::find_if(
        initial_results.begin(), initial_results.end(), [&](const auto& result) {
          return result.id == batch[batch_index].id;
        });
    auto* segment = segments->mutable_conversion_segment(batch_segment_indices[batch_index]);
    if (result_it != initial_results.end()) {
      segment->set_correction_score_gap(result_it->score_gap);
    }
    if (result_it == initial_results.end() || result_it->confidence < kBatchHighConfidence) {
      retry_indices.push_back(batch_index);
      continue;
    }
    any_reordered =
        ApplyBatchOrder(segment, *result_it, kBatchHighConfidence) || any_reordered;
  }

  // Only uncertain segments pay for a second pass.  They are rebuilt in
  // composition order so each later retry can see earlier winners.
  for (const size_t batch_index : retry_indices) {
    const size_t segment_index = batch_segment_indices[batch_index];
    converter::Segment* segment =
        segments->mutable_conversion_segment(segment_index);
    if (segment == nullptr) continue;
    const std::vector<size_t> selected_indices =
        SelectDistinctCandidateSurfaces(*segment);
    if (selected_indices.size() < 2) continue;
    const std::vector<ai_ranker::BatchSegmentInput> retry = {
        BuildBatchSegmentInput(*segments, segment_index, preceding_text,
                               trailing_text)};
    std::vector<ai_ranker::BatchSegmentResult> retry_results;
    if (rank(retry, &retry_results) &&
        retry_results.size() == 1) {
      if (retry_results[0].score_gap) {
        segment->set_correction_score_gap(retry_results[0].score_gap);
      }
      any_reordered =
          ApplyBatchOrder(segment, retry_results[0], kRetryMinimumConfidence) || any_reordered;
    } else {
      const auto initial = std::find_if(
          initial_results.begin(), initial_results.end(),
          [&](const auto& result) { return result.id == batch[batch_index].id; });
      if (initial != initial_results.end()) {
        any_reordered =
            ApplyBatchOrder(segment, *initial, kBatchHighConfidence) || any_reordered;
      }
    }
  }

  return any_reordered;
}

}  // namespace

int AiRewriter::capability(const ConversionRequest& request) const {
  // The realtime decoder invokes the conversion rewriters even though its
  // result is used for prediction. Other low-cost predictor paths skip AI.
  if (request.options().skip_slow_rewriters &&
      !request.options().used_in_predictor_realtime_conversion) {
    return RewriterInterface::NOT_AVAILABLE;
  }
  return RewriterInterface::CONVERSION | RewriterInterface::PREDICTION;
}

std::optional<RewriterInterface::ResizeSegmentsRequest>
AiRewriter::CheckResizeSegmentsRequest(const ConversionRequest& request,
                                       const Segments& segments) const {
  if (request.options().skip_slow_rewriters ||
      request.options().used_in_predictor_realtime_conversion ||
      segments.resized()) {
    return std::nullopt;
  }
  const size_t count = segments.conversion_segments_size();
  if (count == 0 || count > 6 || dictionary_ == nullptr) {
    return std::nullopt;
  }

  // Boundary repair used to issue a separate AI request before the final
  // rerank.  That made one Space operation pay for multiple synchronous model
  // calls.  Keep deterministic supplemental-prefix resizing below, but leave
  // semantic boundary decisions to Mozc so the AI path stays one batch request
  // per conversion.
  const std::string reading = FullReading(segments);
  const size_t supplemental_prefix_chars = SupplementalPrefixChars(reading);
  if (supplemental_prefix_chars > 0 && supplemental_prefix_chars <= 12) {
    ResizeSegmentsRequest resize_request = {.segment_index = 0};
    resize_request.segment_sizes[0] =
        static_cast<uint8_t>(supplemental_prefix_chars);
    return resize_request;
  }
  return std::nullopt;
}

bool AiRewriter::Rewrite(const ConversionRequest& request,
                         Segments* segments) const {
  if (segments == nullptr || segments->conversion_segments_size() == 0) {
    return false;
  }

  // Immediately inject any user-registered words from Fumiori's local user
  // dictionary so newly added entries work in 0 ms without restarting Mozc.
  bool user_dict_applied = ApplyLocalUserDictionary(segments);
  const auto flags = fumiori::GetInputSettings();
  const bool add_latin = flags.auto_english_phrase &&
      request.context().input_field_type() == commands::Context::NORMAL;
  if ((add_latin || (dictionary_ != nullptr && flags.typo_correction)) &&
      !segments->resized() &&
      request.request_type() == ConversionRequest::CONVERSION &&
      request.composer().GetInputMode() == transliteration::HIRAGANA &&
      request.composer().GetCursor() == request.composer().GetLength()) {
    const size_t count = segments->conversion_segments_size();
    // Candidate preparation is identical for live and explicit conversion.
    for (size_t index = 0; index < count; ++index) {
      auto* segment = segments->mutable_conversion_segment(index);
      const std::string raw = RawAsciiForSegment(*segments, index, request.composer());
      if (dictionary_ != nullptr && flags.typo_correction) {
        user_dict_applied |= fumiori::AddJapaneseTypingCorrections(
            raw, segment->key(), *dictionary_, flags.typo_auto_commit_live, segment);
      }
      if (add_latin) {
        user_dict_applied |= AddAmbiguousLatinCandidate(raw, segment);
      }
    }
  }

  const bool live = request.options().used_in_predictor_realtime_conversion &&
                    request.options().skip_slow_rewriters;
  if (request.options().skip_slow_rewriters && !live) {
    return user_dict_applied;
  }

  if (segments->resized()) {
    const int index = request.options().fumiori_correction_segment;
    if (index < 0 || static_cast<size_t>(index) >= segments->conversion_segments_size() ||
        request.incognito_mode()) {
      return user_dict_applied;
    }
    auto* segment = segments->mutable_conversion_segment(index);
    if (segment->segment_type() == converter::Segment::FIXED_VALUE ||
        segment->candidates_size() < 2) {
      return user_dict_applied;
    }
    const auto batch = BuildBatchSegmentInput(
        *segments, index, request.context().preceding_text().empty()
                              ? segments->history_value()
                              : request.context().preceding_text(),
        request.context().following_text(), &request.composer());
    if (batch.candidates.size() < 2) return user_dict_applied;
    std::vector<ai_ranker::BatchSegmentResult> results;
    ai_ranker::Client client(pipe_name_);
    return (client.RankBatch({batch}, 120, &results) && results.size() == 1 &&
            ApplyBatchOrder(segment, results.front(), kBatchHighConfidence, false)) ||
           user_dict_applied;
  }

  std::string preceding_text(request.context().preceding_text());
  if (preceding_text.empty()) {
    preceding_text = segments->history_value();
  }
  const std::string trailing_text(request.context().following_text());
  const bool has_in_composition_context =
      !trailing_text.empty() || segments->conversion_segments_size() > 1;
  const bool has_internal_phrase_context =
      segments->conversion_segments_size() == 1 &&
      (HasCandidateInternalPhraseContext(segments->conversion_segment(0)) ||
       SegmentHasWidthOrAsciiAlternative(segments->conversion_segment(0)));
  // Preserve the conservative single-word/no-context behavior, but do not
  // disable AI for an entire sentence just because nothing was committed
  // before the current composition.  Later conversion segments, competing
  // whole-phrase surfaces, or modeless width/ASCII alternatives provide real
  // signals even when the host application exposes no surrounding document
  // text.
  if (!live && preceding_text.empty() &&
      !has_in_composition_context && !has_internal_phrase_context) {
    return user_dict_applied;
  }

  size_t rerankable_segments = 0;
  for (size_t i = 0; i < segments->conversion_segments_size(); ++i) {
    const converter::Segment& seg = segments->conversion_segment(i);
    if (IsRerankableSegment(seg) && seg.candidates_size() >= 2) {
      ++rerankable_segments;
    }
  }
  if (rerankable_segments == 0) {
    return user_dict_applied;
  }

  std::vector<ai_ranker::BatchSegmentInput> batch;
  std::vector<size_t> batch_segment_indices;
  batch.reserve(rerankable_segments);
  batch_segment_indices.reserve(rerankable_segments);
  for (size_t index = 0; index < segments->conversion_segments_size();
       ++index) {
    converter::Segment* segment = segments->mutable_conversion_segment(index);
    if (segment == nullptr || !IsRerankableSegment(*segment)) {
      continue;
    }
    if (segment->candidates_size() < 2) {
      continue;
    }

    AddSupplementalCandidates(segment);

    const std::vector<size_t> selected_indices =
        SelectDistinctCandidateSurfaces(*segment);
    if (selected_indices.size() < 2) continue;
    batch.push_back(BuildBatchSegmentInput(*segments, index, preceding_text,
                                           trailing_text, &request.composer()));
    batch_segment_indices.push_back(index);
  }

  if (batch.empty()) return user_dict_applied;
  constexpr size_t kMaxExplicitBatchSegs = 24;
  if (batch.size() > kMaxExplicitBatchSegs) {
    const size_t drop = batch.size() - kMaxExplicitBatchSegs;
    batch.erase(batch.begin(), batch.begin() + drop);
    batch_segment_indices.erase(batch_segment_indices.begin(),
                                batch_segment_indices.begin() + drop);
  }

  if (live) {
    if (auto* state = request.options().fumiori_live_rank; state != nullptr) {
      if (!state->job) {
        auto job = std::make_shared<ai_ranker::LiveRankJob>();
        job->input = std::move(batch);
        job->indices = std::move(batch_segment_indices);
        job->preceding_text = preceding_text;
        job->trailing_text = trailing_text;
        job->pipe_name = pipe_name_;
        job->ranked_segments = std::make_unique<Segments>(*segments);
        state->ready = job->ready;
        state->job = job;
        static LiveRankWorker worker;
        worker.Enqueue(job);
        return user_dict_applied;
      }
      if (!state->ready->load() || state->job->input != batch ||
          state->job->indices != batch_segment_indices) {
        return user_dict_applied;
      }
      // Apply only the validated winner from the snapshot. Keep the current
      // decoder's other candidates, attributes and history intact.
      bool changed = false;
      for (size_t i = 0; i < batch.size(); ++i) {
        const size_t index = batch_segment_indices[i];
        auto* segment = segments->mutable_conversion_segment(index);
        const auto& ranked = state->job->ranked_segments->conversion_segment(index);
        if (!IsRerankableSegment(*segment) || ranked.candidates_size() == 0) continue;
        const auto& winner = ranked.candidate(0);
        if (winner.value == segment->candidate(0).value) continue;
        for (const auto& candidate : batch[i].candidates) {
          size_t candidate_index = 0;
          if (candidate.surface != winner.value ||
              !ParseCandidateId(candidate.id, segment->candidates_size(),
                                &candidate_index)) continue;
          if ((segment->candidate(candidate_index).attributes &
               converter::Attribute::TYPING_CORRECTION) &&
              !fumiori::GetInputSettings().typo_auto_commit_live) break;
          segment->move_candidate(static_cast<int>(candidate_index), 0);
          MarkRerankedCandidate(segment->mutable_candidate(0));
          changed = true;
          break;
        }
      }
      state->adopted |= changed;
      return changed || user_dict_applied;
    }
  }
  return RankPreparedBatch(pipe_name_, live, batch, batch_segment_indices,
                           preceding_text, trailing_text, segments) ||
         user_dict_applied;
}

void AiRewriter::Finish(const ConversionRequest& request,
                        const Segments& segments) const {
  ai_ranker::Client client(pipe_name_);

  // Report any explicit human correction (where the user overrode an
  // AI-promoted candidate) so the ranker learns immediately and never
  // repeats the mistake.
  const std::vector<ai_ranker::BatchSegmentInput> feedback =
      BuildUserFeedbackBatch(request, segments);
  if (!feedback.empty()) {
    client.SendFeedbackBatch(feedback, 25);
  }
}

}  // namespace mozc
