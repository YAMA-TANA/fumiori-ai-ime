#include "rewriter/ai_ranker_client.cc"
#include <cassert>
#include <chrono>
#include <iostream>

int wmain(int argc, wchar_t** argv) {
  using namespace mozc::ai_ranker;
  const std::string id = "focus-mozc-42";
  std::string order;
  std::map<std::string, std::set<std::string>> allowed;
  for (int i=0; i<20; ++i) {
    auto c = "c" + std::to_string(i);
    allowed["s0"].insert(c);
    order += (i ? ",\"" : "\"") + c + "\"";
  }
  std::vector<BatchSegmentResult> rows;
  auto parse = [&](std::string_view ids, std::string_view gap="42") {
    const std::string reply = "{\"request_id\":\"" + id +
      "\",\"segments\":[{\"id\":\"s0\",\"winner_id\":\"c0\",\"confidence\":0.65,\"score_gap\":" +
      std::string(gap) + ",\"candidate_order\":[" + std::string(ids) + "]}]}\n";
    return ParseBatchResponse(reply, id, allowed, &rows);
  };
  assert(parse(order) && rows[0].candidate_order.size()==20);
  assert(!parse(order.substr(5)) && !parse("\"c1\"," + order.substr(5)));
  assert(!parse("\"xx\"," + order.substr(5)) && !parse(order,"1000000001"));
  assert(!parse(order,"-1") && !parse(order,"NaN"));
  auto start = std::chrono::steady_clock::now();
  for(int i=0;i<10000;++i) assert(parse(order));
  std::cout << std::chrono::duration<double,std::micro>(
    std::chrono::steady_clock::now()-start).count()/10000 << " us/parse\n";
  if(argc==2) {
    Client client(argv[1]);
    BatchSegmentInput s{"s0","川に架かる","","はし",{{"c0","箸",1},{"c1","橋",2}}};
    for(int i=0;i<5;++i) {
      if(!client.RankRealtimeBatch({s},1000,&rows) || rows.size()!=1) return 2;
      std::cout << "winner " << rows[0].winner_id << "\n";
    }
    if(rows[0].winner_id!="c1") return 3;
  }
}
