from pathlib import Path
from ranker.repairs import LEX,TAILS,COUNTERS
p=Path('mozc/overlay/src/rewriter/ai_rewriter.cc')
s=p.read_text('utf8')
begin='// BEGIN GENERATED REPAIRS'
end='// END GENERATED REPAIRS'
rows=''.join(f'    {{"{key}", "{word}", {str(kind!="term").lower()}}},\n' for key,entries in LEX.items() for word,kind,tags in entries)
tails=', '.join('"'+t+'"' for t in TAILS)
checks=''
for key,entries in LEX.items():
    for word,kind,tags in entries:
        if kind=='term':
            evidence=' || '.join(f'left.find("{tag}") != absl::string_view::npos' for tag in tags)
            checks+=f'  if (StartsWithToken(reading, "{key}") && StartsWithToken(value, "{word}")) return {evidence};\n'
block=begin+'''
bool RelevantAddition(absl::string_view reading, absl::string_view value,
                      absl::string_view left) {
  if (left.size() > 48) left.remove_prefix(left.size() - 48);
'''+checks+'''  return true;
}

bool RepairTail(absl::string_view tail) {
  static constexpr const char* tails[] = {'''+tails+'''};
  for (const auto* t : tails) if (tail == t) return true;
  return false;
}

std::vector<std::string> RepairWords(absl::string_view reading, bool merge) {
  struct Word { const char* key; const char* value; bool join; };
  static constexpr Word words[] = {
'''+rows+'''  };
  std::vector<std::string> found;
  for (const auto& w : words) {
    if (merge && !w.join) continue;
    const absl::string_view k(w.key);
    if (!StartsWithToken(reading, k)) continue;
    const auto tail = reading.substr(k.size());
    if (RepairTail(tail)) found.emplace_back(std::string(w.value) + std::string(tail));
  }
  return found;
}
'''+end+'\n'
s=s[:s.index(begin)]+block+s[s.index(end)+len(end)+1:]
a=s.index('      // BEGIN COUNTERS')+len('      // BEGIN COUNTERS')
b=s.index('      // END COUNTERS',a)
s=s[:a]+'\n'+''.join(f'      {{"{key}", "{value}", true, true}},\n' for key,value in COUNTERS.items())+s[b:]
p.write_text(s,'utf8')
p=Path('data/supplemental_surfaces.txt')
p.write_text('\n'.join(dict.fromkeys(p.read_text('utf8').splitlines()+[w for entries in LEX.values() for w,_,_ in entries]))+'\n','utf8')
