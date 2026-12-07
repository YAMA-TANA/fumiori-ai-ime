#include "rewriter/ai_ranker_client.h"

#ifdef _WIN32

#include <windows.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <cstdint>
#include <map>
#include <mutex>
#include <regex>
#include <set>
#include <sstream>
#include <utility>

namespace mozc {
namespace ai_ranker {
namespace {

constexpr size_t kMaxResponseBytes = 262144;
constexpr size_t kMaxRequestBytes = 2097152;
constexpr size_t kMaxCandidates = 512;
constexpr size_t kMaxSegments = 24;
constexpr size_t kMaxCandidatesPerSegment = 20;

bool EscapeJson(const std::string& value, std::string* out) {
  if (out == nullptr) return false;
  out->clear();
  out->reserve(value.size() + 8);
  for (const unsigned char c : value) {
    switch (c) {
      case '\\': *out += "\\\\"; break;
      case '"': *out += "\\\""; break;
      case '\n': *out += "\\n"; break;
      case '\r': *out += "\\r"; break;
      case '\t': *out += "\\t"; break;
      default:
        if (c < 0x20) return false;
        out->push_back(static_cast<char>(c));
    }
  }
  return true;
}

bool SafeId(const std::string& id) {
  if (id.empty() || id.size() > 128) return false;
  for (const unsigned char c : id) {
    if (!((c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') ||
          (c >= '0' && c <= '9') || c == '_' || c == '.' || c == ':' ||
          c == '-')) {
      return false;
    }
  }
  return true;
}

DWORD RemainingMs(ULONGLONG deadline) {
  const ULONGLONG now = GetTickCount64();
  if (now >= deadline) return 0;
  return static_cast<DWORD>(std::min<ULONGLONG>(deadline - now, INFINITE - 1));
}

bool WaitForPipeUntil(const std::wstring& pipe_name, ULONGLONG deadline) {
  while (const DWORD remaining_ms = RemainingMs(deadline)) {
    // Use short slices so a server that closes one pipe instance and creates
    // the next one cannot make the client fail with ERROR_FILE_NOT_FOUND.
    const DWORD slice_ms = std::min<DWORD>(remaining_ms, 50);
    if (WaitNamedPipeW(pipe_name.c_str(), slice_ms)) return true;
    const DWORD error = GetLastError();
    if (error != ERROR_FILE_NOT_FOUND && error != ERROR_PIPE_BUSY &&
        error != ERROR_SEM_TIMEOUT) {
      return false;
    }
    if (error == ERROR_FILE_NOT_FOUND) Sleep(1);
  }
  return false;
}

HANDLE OpenPipeUntil(const std::wstring& pipe_name, ULONGLONG deadline) {
  while (WaitForPipeUntil(pipe_name, deadline)) {
    HANDLE pipe =
        CreateFileW(pipe_name.c_str(), GENERIC_READ | GENERIC_WRITE, 0,
                    nullptr, OPEN_EXISTING, FILE_FLAG_OVERLAPPED, nullptr);
    if (pipe != INVALID_HANDLE_VALUE) return pipe;
    const DWORD error = GetLastError();
    if (error != ERROR_FILE_NOT_FOUND && error != ERROR_PIPE_BUSY) break;
  }
  return INVALID_HANDLE_VALUE;
}

void CancelAndClose(HANDLE pipe, OVERLAPPED* overlapped) {
  // Keep stack OVERLAPPED storage alive until kernel cancellation completes.
  CancelIoEx(pipe, overlapped);
  WaitForSingleObject(overlapped->hEvent, INFINITE);
  CloseHandle(overlapped->hEvent);
}

bool WriteDeadline(HANDLE pipe, const std::string& payload,
                   ULONGLONG deadline) {
  DWORD offset = 0;
  while (offset < payload.size()) {
    OVERLAPPED overlapped{};
    overlapped.hEvent = CreateEventW(nullptr, TRUE, FALSE, nullptr);
    if (!overlapped.hEvent) return false;
    DWORD written = 0;
    const BOOL ok = WriteFile(pipe, payload.data() + offset,
                              static_cast<DWORD>(payload.size() - offset),
                              &written, &overlapped);
    const bool pending = !ok && GetLastError() == ERROR_IO_PENDING;
    if (!ok && !pending) {
      CloseHandle(overlapped.hEvent);
      return false;
    }
    if (pending &&
        (RemainingMs(deadline) == 0 ||
         WaitForSingleObject(overlapped.hEvent, RemainingMs(deadline)) !=
             WAIT_OBJECT_0)) {
      CancelAndClose(pipe, &overlapped);
      return false;
    }
    const bool result =
        GetOverlappedResult(pipe, &overlapped, &written, FALSE) != FALSE;
    CloseHandle(overlapped.hEvent);
    if (!result || written == 0 || written > payload.size() - offset) {
      return false;
    }
    offset += written;
  }
  return true;
}

bool ReadDeadline(HANDLE pipe, std::string* output, ULONGLONG deadline) {
  if (output == nullptr) return false;
  output->clear();
  while (output->size() < kMaxResponseBytes) {
    OVERLAPPED overlapped{};
    overlapped.hEvent = CreateEventW(nullptr, TRUE, FALSE, nullptr);
    if (!overlapped.hEvent) return false;
    char buffer[4096];
    DWORD read = 0;
    const BOOL ok = ReadFile(pipe, buffer, sizeof(buffer), &read, &overlapped);
    const bool pending = !ok && GetLastError() == ERROR_IO_PENDING;
    if (!ok && !pending) {
      CloseHandle(overlapped.hEvent);
      return false;
    }
    if (pending &&
        (RemainingMs(deadline) == 0 ||
         WaitForSingleObject(overlapped.hEvent, RemainingMs(deadline)) !=
             WAIT_OBJECT_0)) {
      CancelAndClose(pipe, &overlapped);
      return false;
    }
    const bool result =
        GetOverlappedResult(pipe, &overlapped, &read, FALSE) != FALSE;
    CloseHandle(overlapped.hEvent);
    if (!result || read == 0) return false;
    output->append(buffer, buffer + read);
    const size_t newline = output->find('\n');
    if (newline != std::string::npos) return newline + 1 == output->size();
  }
  return false;
}

class PersistentPipeSlot {
 public:
  ~PersistentPipeSlot() { CloseLocked(); }

  bool Exchange(const std::wstring& pipe_name, const std::string& payload,
                int timeout_ms, std::string* response) {
    if (response == nullptr || timeout_ms <= 0) {
      return false;
    }
    const ULONGLONG deadline =
        GetTickCount64() + static_cast<ULONGLONG>(timeout_ms);
    std::lock_guard<std::mutex> lock(mutex_);
    if (pipe_name != pipe_name_) {
      CloseLocked();
      pipe_name_ = pipe_name;
    }
    for (int attempt = 0; attempt < 2; ++attempt) {
      if (handle_ == INVALID_HANDLE_VALUE) {
        handle_ = OpenPipeUntil(pipe_name_, deadline);
        if (handle_ == INVALID_HANDLE_VALUE) return false;
      }
      if (WriteDeadline(handle_, payload, deadline) &&
          ReadDeadline(handle_, response, deadline)) {
        return true;
      }
      CloseLocked();
      if (RemainingMs(deadline) == 0) return false;
    }
    return false;
  }

 private:
  void CloseLocked() {
    if (handle_ != INVALID_HANDLE_VALUE) {
      CloseHandle(handle_);
      handle_ = INVALID_HANDLE_VALUE;
    }
  }

  std::mutex mutex_;
  std::wstring pipe_name_;
  HANDLE handle_ = INVALID_HANDLE_VALUE;
};

PersistentPipeSlot& SharedPipeSlot() {
  static PersistentPipeSlot* const slot = new PersistentPipeSlot();
  return *slot;
}

bool ExchangePayload(const std::wstring& pipe_name, const std::string& payload,
                     int timeout_ms, std::string* response) {
  return SharedPipeSlot().Exchange(pipe_name, payload, timeout_ms, response);
}

PersistentPipeSlot& RealtimePipeSlot() {
  static PersistentPipeSlot* const slot = new PersistentPipeSlot();
  return *slot;
}

bool ParseResponse(const std::string& response, const std::string& request_id,
                   const std::set<std::string>& allowed,
                   std::vector<RankedCandidate>* output) {
  if (output == nullptr || response.empty() || response.back() != '\n') {
    return false;
  }
  const std::string body = response.substr(0, response.size() - 1);
  const std::string prefix =
      "{\"request_id\":\"" + request_id + "\",\"candidates\":[";
  if (body.size() < prefix.size() + 2 ||
      body.compare(0, prefix.size(), prefix) != 0 ||
      body.substr(body.size() - 2) != "]}") {
    return false;
  }
  const std::string list =
      body.substr(prefix.size(), body.size() - prefix.size() - 2);
  // Strict JSON number grammar; reject NaN/Infinity, '+', and leading zeroes.
  static const std::regex item(
      "\\{\"id\":\"([A-Za-z0-9_.:-]+)\",\"score\":(-?(?:0|[1-9][0-9]*)(?:\\.[0-9]+)?(?:[eE][+-]?[0-9]+)?),\"rank\":([1-9][0-9]*)\\}");
  std::vector<RankedCandidate> parsed;
  size_t cursor = 0;
  while (cursor < list.size()) {
    std::smatch match;
    const std::string tail = list.substr(cursor);
    if (!std::regex_search(tail, match, item,
                           std::regex_constants::match_continuous)) {
      return false;
    }
    RankedCandidate candidate;
    candidate.id = match[1].str();
    try {
      candidate.score = std::stod(match[2].str());
      candidate.rank = std::stoi(match[3].str());
    } catch (...) {
      return false;
    }
    if (!std::isfinite(candidate.score) || !allowed.count(candidate.id) ||
        candidate.rank != static_cast<int>(parsed.size()) + 1 ||
        std::any_of(parsed.begin(), parsed.end(), [&](const auto& item) {
          return item.id == candidate.id;
        })) {
      return false;
    }
    parsed.push_back(std::move(candidate));
    cursor += static_cast<size_t>(match.length());
    if (cursor < list.size()) {
      if (list[cursor] != ',') return false;
      ++cursor;
    }
  }
  if (parsed.size() != allowed.size()) return false;
  *output = std::move(parsed);
  return true;
}

bool ParseBatchResponse(
    const std::string& response, const std::string& request_id,
    const std::map<std::string, std::set<std::string>>& allowed,
    std::vector<BatchSegmentResult>* output) {
  if (output == nullptr || response.empty() || response.back() != '\n') {
    return false;
  }
  const std::string body = response.substr(0, response.size() - 1);
  const std::string prefix =
      "{\"request_id\":\"" + request_id + "\",\"segments\":[";
  if (body.size() < prefix.size() + 2 ||
      body.compare(0, prefix.size(), prefix) != 0 ||
      body.substr(body.size() - 2) != "]}") {
    return false;
  }
  const std::string list =
      body.substr(prefix.size(), body.size() - prefix.size() - 2);
  static const std::regex item(
      "\\{\\\"id\\\":\\\"([A-Za-z0-9_.:-]+)\\\","
      "\\\"winner_id\\\":\\\"([A-Za-z0-9_.:-]+)\\\","
      "\\\"confidence\\\":((?:0|1)(?:\\.[0-9]+)?)"
      "(?:,\\\"score_gap\\\":([0-9]{1,10}))?"
      R"rx((?:,"candidate_order":\[("[A-Za-z0-9_.:-]+"(?:,"[A-Za-z0-9_.:-]+")*)\])?\})rx");
  std::set<std::string> seen;
  std::vector<BatchSegmentResult> parsed;
  size_t cursor = 0;
  while (cursor < list.size()) {
    std::smatch match;
    const std::string tail = list.substr(cursor);
    if (!std::regex_search(tail, match, item,
                           std::regex_constants::match_continuous)) {
      return false;
    }
    const std::string segment_id = match[1].str();
    const std::string winner_id = match[2].str();
    double confidence = 0.0;
    std::optional<int> score_gap;
    try {
      confidence = std::stod(match[3].str());
      if (match[4].matched) score_gap = std::stoi(match[4].str());
    } catch (...) {
      return false;
    }
    const auto allowed_it = allowed.find(segment_id);
    if (allowed_it == allowed.end() || !seen.insert(segment_id).second ||
        !allowed_it->second.count(winner_id) || !std::isfinite(confidence) ||
        confidence < 0.0 || confidence > 1.0 ||
        (score_gap && (*score_gap > 1000000000 ||
                       !request_id.starts_with("focus-")))) {
      return false;
    }
    std::vector<std::string> candidate_order;
    if (match[5].matched) {
      if (!request_id.starts_with("focus-")) return false;
      std::istringstream order(match[5].str());
      std::set<std::string> ordered_ids;
      std::string quoted;
      while (std::getline(order, quoted, ',')) {
        const std::string id = quoted.substr(1, quoted.size() - 2);
        if (!allowed_it->second.count(id) || !ordered_ids.insert(id).second) {
          return false;
        }
        candidate_order.push_back(id);
      }
      if (ordered_ids != allowed_it->second) return false;
    }
    parsed.push_back({segment_id, winner_id, confidence, score_gap,
                      std::move(candidate_order)});
    cursor += static_cast<size_t>(match.length());
    if (cursor < list.size()) {
      if (list[cursor] != ',') return false;
      ++cursor;
    }
  }
  if (parsed.size() != allowed.size()) return false;
  *output = std::move(parsed);
  return true;
}

std::string NextRequestId() {
  static std::atomic<uint64_t> sequence{0};
  std::ostringstream id;
  id << "mozc-" << ++sequence;
  return id.str();
}

bool BuildBatchPayload(
    const std::vector<BatchSegmentInput>& segments,
    const char* inference_trigger, std::string* request_id,
    std::string* payload,
    std::map<std::string, std::set<std::string>>* allowed) {
  if (inference_trigger == nullptr || request_id == nullptr ||
      payload == nullptr || allowed == nullptr || segments.empty() ||
      segments.size() > kMaxSegments) {
    return false;
  }

  *request_id = NextRequestId();
  // Older rankers echo the request ID and omit the optional score gap.
  if (std::strcmp(inference_trigger, "explicit") == 0 ||
      std::strcmp(inference_trigger, "realtime") == 0) {
    request_id->insert(0, "focus-");
  }
  allowed->clear();
  std::ostringstream json;
  json << "{\"request_id\":\"" << *request_id
       << "\",\"inference_trigger\":\"" << inference_trigger << '"';
  const auto& composition = segments.front();
  if (!composition.composition_readings.empty()) {
    std::string escaped;
    if (!EscapeJson(composition.document_preceding_text, &escaped)) return false;
    json << ",\"composition\":{\"preceding_text\":\"" << escaped;
    if (!EscapeJson(composition.document_following_text, &escaped)) return false;
    json << "\",\"following_text\":\"" << escaped << "\",\"readings\":[";
    for (size_t i = 0; i < composition.composition_readings.size(); ++i) {
      if (!EscapeJson(composition.composition_readings[i], &escaped)) return false;
      if (i != 0) json << ',';
      json << '"' << escaped << '"';
    }
    json << "]}";
  }
  json << ",\"segments\":[";
  for (size_t segment_index = 0; segment_index < segments.size();
       ++segment_index) {
    const BatchSegmentInput& segment = segments[segment_index];
    if (!SafeId(segment.id) || segment.id.empty() ||
        !allowed->emplace(segment.id, std::set<std::string>()).second ||
        segment.candidates.empty() ||
        segment.candidates.size() > kMaxCandidatesPerSegment ||
        segment.preceding_text.size() > 32768 ||
        segment.following_text.size() > 32768 || segment.reading.size() > 512) {
      return false;
    }
    std::string escaped;
    if (segment_index) json << ',';
    json << "{\"id\":\"" << segment.id << "\",\"preceding_text\":";
    if (!EscapeJson(segment.preceding_text, &escaped)) return false;
    json << '\"' << escaped << "\",\"following_text\":";
    if (!EscapeJson(segment.following_text, &escaped)) return false;
    json << '\"' << escaped << "\",\"read\":";
    if (!EscapeJson(segment.reading, &escaped)) return false;
    json << '\"' << escaped << '"';
    if (!segment.raw_ascii.empty()) {
      if (!EscapeJson(segment.raw_ascii, &escaped)) return false;
      json << ",\"raw_ascii\":\"" << escaped << '"';
    }
    json << ",\"candidates\":[";
    for (size_t candidate_index = 0;
         candidate_index < segment.candidates.size(); ++candidate_index) {
      const CandidateInput& candidate = segment.candidates[candidate_index];
      if (!SafeId(candidate.id) || candidate.value.size() > 4096 ||
          candidate.original_rank != static_cast<int>(candidate_index) + 1 ||
          !(*allowed)[segment.id].insert(candidate.id).second) {
        return false;
      }
      std::string escaped_id;
      std::string escaped_value;
      if (!EscapeJson(candidate.id, &escaped_id) ||
          !EscapeJson(candidate.value, &escaped_value)) {
        return false;
      }
      if (candidate_index) json << ',';
      json << "{\"id\":\"" << escaped_id << "\",\"text\":\""
           << escaped_value << "\",\"rank\":"
           << candidate.original_rank;
      if (!candidate.surface.empty() && candidate.surface != candidate.value) {
        if (!EscapeJson(candidate.surface, &escaped)) return false;
        json << ",\"surface\":\"" << escaped << '"';
      }
      if (candidate.typing_correction) json << ",\"typing_correction\":true";
      if (candidate.cost.has_value()) json << ",\"cost\":" << *candidate.cost;
      if (candidate.wcost.has_value()) json << ",\"wcost\":" << *candidate.wcost;
      json << '}';
    }
    json << "]}";
  }
  json << "]}\n";
  *payload = json.str();
  return payload->size() <= kMaxRequestBytes;
}

bool SendBatchRequest(const std::wstring& pipe_name,
                      const std::vector<BatchSegmentInput>& segments,
                      const char* inference_trigger, int timeout_ms,
                      std::vector<BatchSegmentResult>* results) {
  if (results == nullptr || timeout_ms <= 0) return false;
  std::string request_id;
  std::string payload;
  std::map<std::string, std::set<std::string>> allowed;
  if (!BuildBatchPayload(segments, inference_trigger, &request_id, &payload,
                         &allowed)) {
    return false;
  }
  const int budget_ms = std::min(timeout_ms, 3000);
  std::string response;
  if (std::strcmp(inference_trigger, "realtime") != 0) {
    return ExchangePayload(pipe_name, payload, budget_ms, &response) &&
           ParseBatchResponse(response, request_id, allowed, results);
  }
  const auto started = GetTickCount64();
  const bool received =
      RealtimePipeSlot().Exchange(pipe_name, payload, budget_ms, &response);
  const bool valid = received &&
      ParseBatchResponse(response, request_id, allowed, results);
  wchar_t enabled[2] = {};
  if (GetEnvironmentVariableW(L"YAMATANA_LIVE_METRICS", enabled, 2) == 1 &&
      enabled[0] == L'1') {
    const auto elapsed = GetTickCount64() - started;
    const wchar_t* status = valid ? L"response" :
        (!received && elapsed >= static_cast<ULONGLONG>(budget_ms) ?
         L"timeout" : L"error");
    wchar_t message[160];
    swprintf_s(message, L"[Fumiori live] ipc_status=%ls ipc_ms=%llu\n",
               status, elapsed);
    OutputDebugStringW(message);
  }
  return valid;
}

bool SendPrefetchRequest(const std::wstring& pipe_name,
                         const std::vector<BatchSegmentInput>& segments,
                         const char* inference_trigger, int timeout_ms) {
  if (timeout_ms <= 0) return false;
  // The server queues prefetch asynchronously and immediately acknowledges
  // it. Closing a Windows named pipe right after WriteFile can discard the
  // request before the server's ReadFile runs. Read the acknowledgment first.
  std::vector<BatchSegmentResult> acknowledged;
  return SendBatchRequest(pipe_name, segments, inference_trigger,
                          std::min(timeout_ms, 100), &acknowledged);
}

}  // namespace

Client::Client(std::wstring pipe_name) : pipe_name_(std::move(pipe_name)) {}

bool Client::IsAvailable(int timeout_ms) const {
  if (timeout_ms <= 0) return false;
  return WaitForPipeUntil(
      pipe_name_, GetTickCount64() + static_cast<ULONGLONG>(timeout_ms));
}

bool Client::Rank(const std::string& preceding_text, const std::string& reading,
                  const std::vector<CandidateInput>& candidates,
                  int timeout_ms,
                  std::vector<RankedCandidate>* ranked) const {
  return Rank(preceding_text, std::string(), reading, candidates, timeout_ms,
              ranked);
}

bool Client::Rank(const std::string& preceding_text,
                  const std::string& following_text,
                  const std::string& reading,
                  const std::vector<CandidateInput>& candidates,
                  int timeout_ms,
                  std::vector<RankedCandidate>* ranked) const {
  if (ranked == nullptr || candidates.empty() ||
      candidates.size() > kMaxCandidates ||
      timeout_ms <= 0 || preceding_text.size() > 32768 ||
      following_text.size() > 32768 || reading.size() > 512) {
    return false;
  }
  // Keep a defensive upper bound for callers while honoring the conversion
  // deadline supplied by AiRewriter.
  constexpr int kMaxTimeoutMs = 3000;
  const int budget_ms = std::min(timeout_ms, kMaxTimeoutMs);
  const std::string request_id = NextRequestId();
  std::ostringstream json;
  std::string escaped;
  if (!EscapeJson(preceding_text, &escaped)) return false;
  json << "{\"request_id\":\"" << request_id
       << "\",\"inference_trigger\":\"explicit"
       << "\",\"preceding_text\":\"" << escaped
       << "\",\"following_text\":";
  if (!EscapeJson(following_text, &escaped)) return false;
  json << "\"" << escaped << "\",\"read\":";
  if (!EscapeJson(reading, &escaped)) return false;
  json << "\"" << escaped << "\",\"candidates\":[";
  std::set<std::string> allowed;
  for (size_t i = 0; i < candidates.size(); ++i) {
    const CandidateInput& candidate = candidates[i];
    if (!SafeId(candidate.id) || candidate.value.size() > 4096 ||
        candidate.original_rank != static_cast<int>(i) + 1 ||
        !allowed.insert(candidate.id).second) {
      return false;
    }
    std::string escaped_id;
    std::string escaped_value;
    if (!EscapeJson(candidate.id, &escaped_id) ||
        !EscapeJson(candidate.value, &escaped_value)) {
      return false;
    }
    if (i) json << ',';
    json << "{\"id\":\"" << escaped_id << "\",\"text\":\""
         << escaped_value << "\",\"rank\":" << candidate.original_rank
         << '}';
  }
  json << "]}\n";
  const std::string payload = json.str();
  if (payload.size() > kMaxRequestBytes) return false;

  std::string response;
  if (!ExchangePayload(pipe_name_, payload, budget_ms, &response)) return false;
  return ParseResponse(response, request_id, allowed, ranked);
}

bool Client::RankBatch(const std::vector<BatchSegmentInput>& segments,
                       int timeout_ms,
                       std::vector<BatchSegmentResult>* results) const {
  return SendBatchRequest(pipe_name_, segments, "explicit", timeout_ms,
                          results);
}

bool Client::RankRealtimeBatch(const std::vector<BatchSegmentInput>& segments,
                               int timeout_ms,
                               std::vector<BatchSegmentResult>* results) const {
  return SendBatchRequest(pipe_name_, segments, "realtime", timeout_ms,
                          results);
}

bool Client::SendFeedbackBatch(const std::vector<BatchSegmentInput>& segments,
                               int timeout_ms) const {
  return SendPrefetchRequest(pipe_name_, segments, "feedback", timeout_ms);
}

bool Client::PrefetchContextBatch(
    const std::vector<BatchSegmentInput>& segments, int timeout_ms) const {
  return SendPrefetchRequest(pipe_name_, segments, "context_prefetch",
                             timeout_ms);
}

bool Client::PrefetchCandidateBatch(
    const std::vector<BatchSegmentInput>& segments, int timeout_ms) const {
  return SendPrefetchRequest(pipe_name_, segments, "candidate_prefetch",
                             timeout_ms);
}

bool Client::PrefetchBatch(const std::vector<BatchSegmentInput>& segments,
                           int timeout_ms) const {
  return PrefetchContextBatch(segments, timeout_ms) &&
         PrefetchCandidateBatch(segments, timeout_ms);
}

bool Client::RankPaths(const std::string& preceding_text,
                       const std::string& following_text,
                       const std::vector<PathCandidateInput>& paths,
                       int timeout_ms, std::string* winner_id) const {
  if (winner_id == nullptr || paths.size() < 2 || paths.size() > 14) {
    return false;
  }
  static std::atomic<uint64_t> counter{0};
  const std::string request_id =
      "paths-" + std::to_string(++counter);
  std::string esc_prec, esc_foll;
  if (!EscapeJson(preceding_text, &esc_prec) ||
      !EscapeJson(following_text, &esc_foll)) {
    return false;
  }
  std::set<std::string> allowed;
  std::ostringstream out;
  out << "{\"command\":\"rank_paths\",\"request_id\":\"" << request_id
      << "\",\"preceding_text\":\"" << esc_prec
      << "\",\"following_text\":\"" << esc_foll << "\",\"paths\":[";
  for (size_t i = 0; i < paths.size(); ++i) {
    const auto& p = paths[i];
    if (!SafeId(p.id) || p.segments.empty() || p.segments.size() > kMaxSegments) {
      return false;
    }
    if (!allowed.insert(p.id).second) return false;
    if (i > 0) out << ",";
    out << "{\"id\":\"" << p.id << "\",\"cost\":" << p.cost << ",\"segments\":[";
    for (size_t j = 0; j < p.segments.size(); ++j) {
      std::string er, es;
      if (!EscapeJson(p.segments[j].reading, &er) ||
          !EscapeJson(p.segments[j].surface, &es)) {
        return false;
      }
      if (j > 0) out << ",";
      out << "{\"read\":\"" << er << "\",\"text\":\"" << es << "\"";
      if (!p.segments[j].candidates.empty()) {
        out << ",\"cands\":[";
        for (size_t k = 0; k < p.segments[j].candidates.size() && k < 4; ++k) {
          std::string ec;
          if (!EscapeJson(p.segments[j].candidates[k], &ec)) return false;
          if (k > 0) out << ",";
          out << "\"" << ec << "\"";
        }
        out << "]";
      }
      out << "}";
    }
    out << "]}";
  }
  out << "]}\n";
  const std::string payload = out.str();
  if (payload.size() > kMaxRequestBytes) return false;

  const int budget = timeout_ms > 0 ? timeout_ms : 60;
  std::string response;
  if (!ExchangePayload(pipe_name_, payload, budget, &response)) {
    return false;
  }
  if (response.empty() || response.back() != '\n') return false;
  const std::string needle = "\"winner_id\":\"";
  const size_t pos = response.find(needle);
  if (pos == std::string::npos) return false;
  const size_t start = pos + needle.size();
  const size_t end = response.find('"', start);
  if (end == std::string::npos) return false;
  const std::string parsed = response.substr(start, end - start);
  if (!allowed.count(parsed)) return false;
  *winner_id = parsed;
  return true;
}

}  // namespace ai_ranker
}  // namespace mozc

#else

namespace mozc {
namespace ai_ranker {
Client::Client(std::wstring) {}
bool Client::IsAvailable(int) const { return false; }
bool Client::Rank(const std::string&, const std::string&,
                  const std::vector<CandidateInput>&, int,
                  std::vector<RankedCandidate>*) const {
  return false;
}
bool Client::Rank(const std::string&, const std::string&,
                  const std::string&, const std::vector<CandidateInput>&, int,
                  std::vector<RankedCandidate>*) const {
  return false;
}
bool Client::RankBatch(const std::vector<BatchSegmentInput>&, int,
                       std::vector<BatchSegmentResult>*) const {
  return false;
}
bool Client::RankRealtimeBatch(const std::vector<BatchSegmentInput>&, int,
                               std::vector<BatchSegmentResult>*) const {
  return false;
}
bool Client::SendFeedbackBatch(const std::vector<BatchSegmentInput>&,
                               int) const {
  return false;
}
bool Client::PrefetchContextBatch(const std::vector<BatchSegmentInput>&,
                                  int) const {
  return false;
}
bool Client::PrefetchCandidateBatch(const std::vector<BatchSegmentInput>&,
                                    int) const {
  return false;
}
bool Client::PrefetchBatch(const std::vector<BatchSegmentInput>&, int) const {
  return false;
}
bool Client::RankPaths(const std::string&, const std::string&,
                       const std::vector<PathCandidateInput>&, int,
                       std::string*) const {
  return false;
}
}  // namespace ai_ranker
}  // namespace mozc

#endif
