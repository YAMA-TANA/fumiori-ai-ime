#ifndef MOZC_REWRITER_AI_RANKER_CLIENT_H_
#define MOZC_REWRITER_AI_RANKER_CLIENT_H_

#include <optional>
#include <string>
#include <vector>

namespace mozc {
namespace ai_ranker {

// The entire explicit conversion path is intentionally bounded.  If the AI
// does not answer within this budget, Mozc keeps its original candidate order.
constexpr int kDefaultTimeoutMs = 400;

// A request candidate is deliberately a copy of Mozc's existing value.  The
// ranker can only return one of these IDs; it cannot create a replacement.
struct CandidateInput {
  std::string id;
  std::string value;
  int original_rank = 0;
  std::string surface = {};
  bool typing_correction = false;
  std::optional<int> cost = std::nullopt;
  std::optional<int> wcost = std::nullopt;
  bool operator==(const CandidateInput&) const = default;
};

struct RankedCandidate {
  std::string id;
  double score = 0.0;
  int rank = 0;
};

struct BatchSegmentInput {
  std::string id;
  std::string preceding_text;
  std::string following_text;
  std::string reading;
  std::vector<CandidateInput> candidates;
  std::string raw_ascii = {};
  std::string document_preceding_text = {};
  std::string document_following_text = {};
  std::vector<std::string> composition_readings = {};
  bool operator==(const BatchSegmentInput&) const = default;
};

struct BatchSegmentResult {
  std::string id;
  std::string winner_id;
  double confidence = 0.0;
  std::optional<int> score_gap;
  std::vector<std::string> candidate_order;
};

struct PathSegmentInput {
  std::string reading;
  std::string surface;
  std::vector<std::string> candidates = {};
};

struct PathCandidateInput {
  std::string id;
  int cost = 0;
  std::vector<PathSegmentInput> segments;
};

class Client {
 public:
  explicit Client(std::wstring pipe_name);

  // Returns whether a server pipe becomes available within the short probe
  // budget.  This does not connect to the pipe or start inference.
  bool IsAvailable(int timeout_ms) const;

  // Returns false on every transport, deadline, or schema error.  |ranked|
  // is not modified on failure, so callers can preserve Mozc's ordering.
  bool Rank(const std::string& preceding_text, const std::string& reading,
            const std::vector<CandidateInput>& candidates, int timeout_ms,
            std::vector<RankedCandidate>* ranked) const;

  // Overload that also forwards the text after the conversion point so the
  // ranker can disambiguate phrases such as 「庭には美しい●が咲く」.
  bool Rank(const std::string& preceding_text, const std::string& following_text,
            const std::string& reading,
            const std::vector<CandidateInput>& candidates, int timeout_ms,
            std::vector<RankedCandidate>* ranked) const;

  // Rank all conversion segments in one compact request.  The response only
  // contains one winner, confidence and an optional score gap per segment.
  bool RankBatch(const std::vector<BatchSegmentInput>& segments,
                 int timeout_ms,
                 std::vector<BatchSegmentResult>* results) const;

  // Realtime ranking uses the same model on cold and warm candidate caches.
  bool RankRealtimeBatch(const std::vector<BatchSegmentInput>& segments,
                         int timeout_ms,
                         std::vector<BatchSegmentResult>* results) const;

  // Notifies the ranker of an explicit human correction on commit so the AI
  // respects the user's chosen surface on future conversions.
  bool SendFeedbackBatch(const std::vector<BatchSegmentInput>& segments,
                         int timeout_ms) const;

  // Queues only context-encoder work.  Waits for the server's fast receipt
  // acknowledgment, never for the background model inference.
  bool PrefetchContextBatch(const std::vector<BatchSegmentInput>& segments,
                            int timeout_ms) const;

  // Sends only candidate-encoder work for the current conversion range.
  bool PrefetchCandidateBatch(const std::vector<BatchSegmentInput>& segments,
                              int timeout_ms) const;

  // Compatibility entry point for older ranker binaries.  New Mozc code
  // always uses the split methods above.
  bool PrefetchBatch(const std::vector<BatchSegmentInput>& segments,
                     int timeout_ms) const;

  // Scores competing Mozc segmentation paths (path 0 = Mozc 1-best) and
  // returns the winning path id when path 0 exhibits a broken segmentation.
  bool RankPaths(const std::string& preceding_text,
                 const std::string& following_text,
                 const std::vector<PathCandidateInput>& paths, int timeout_ms,
                 std::string* winner_id) const;

 private:
  std::wstring pipe_name_;
};

}  // namespace ai_ranker
}  // namespace mozc

#endif  // MOZC_REWRITER_AI_RANKER_CLIENT_H_
