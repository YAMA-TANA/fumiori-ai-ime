namespace mozc {
TEST(AiRewriterTest, RepairSpans275) {
  CompoundDictionary dictionary;
  AiRewriter rewriter(&dictionary, L"unused-ai-ime-pipe");
  const ConversionRequest req;
  for (const auto& pair : std::vector<std::pair<std::string,std::string>>{
      {"しゅそ","りょうたん"}, {"にせん","じゅうよねん"},
      {"えぬえいち","けー"}, {"いいん","かいふくしゅせき"}}) {
    Segments segments;
    for (auto key : {pair.first, pair.second}) {
      auto* seg = segments.add_segment();
      seg->set_key(key);
      seg->add_candidate()->value = key;
    }
    auto resize = rewriter.CheckResizeSegmentsRequest(req, segments);
    ASSERT_TRUE(resize.has_value());
    EXPECT_EQ(resize->segment_sizes[0], (pair.first.size()+pair.second.size())/3);
    segments.set_resized(true);
    EXPECT_FALSE(rewriter.CheckResizeSegmentsRequest(req, segments).has_value());
  }
}
}
namespace mozc {
TEST(AiRewriterTest, RepairCandidateList275) {
  const std::wstring pipe_name = L"\\\\.\\pipe\\fumiori275_supplement_test";
  FakeRankerServer server(pipe_name, "c1");
  ASSERT_TRUE(server.valid());
  AiRewriter rewriter(pipe_name);
  Segments segments;
  auto* segment = segments.add_segment();
  segment->set_key("えぬえいちけーの");
  auto* top = segment->add_candidate();
  top->key = std::string(segment->key());
  top->value = "エヌエイチケーの";
  commands::Context context;
  context.set_preceding_text("今日の");
  auto request = ConversionRequestBuilder().SetContext(context).Build();
  rewriter.Rewrite(request, &segments);
  ASSERT_EQ(segment->candidates_size(), 2);
  EXPECT_EQ(segment->candidate(0).value, "NHKの");
  EXPECT_EQ(segment->candidate(1).value, "エヌエイチケーの");
}
TEST(AiRewriterTest, RepairProtectsDictionary275) {
  CompoundDictionary dictionary;
  AiRewriter rewriter(&dictionary, L"unused-ai-ime-pipe");
  Segments segments;
  auto* one = segments.add_segment();
  one->set_key("しゅそ");
  one->add_candidate()->attributes |= converter::Attribute::USER_DICTIONARY;
  segments.add_segment()->set_key("りょうたん");
  EXPECT_FALSE(rewriter.CheckResizeSegmentsRequest(ConversionRequest(), segments));
}
}

namespace mozc {
TEST(AiRewriterTest, CounterMustNotSplitInsideCompound275) {
  CompoundDictionary dictionary;
  AiRewriter rewriter(&dictionary, L"unused-ai-ime-pipe");
  Segments segments;
  for (const auto* key : {"だい","ろく","かいへい"}) {
    auto* s = segments.add_segment();
    s->set_key(key);
    s->add_candidate()->value = key;
  }
  EXPECT_FALSE(rewriter.CheckResizeSegmentsRequest(ConversionRequest(), segments));
}
}
