"""Compare exact NFC matches, without feeding reference answers to the IME."""
import csv,json,unicodedata
from pathlib import Path
from collections import Counter
import sys
sys.stdout.reconfigure(encoding='utf8')
lab=Path('../outputs/fumiori-v260-deep-bench/selection_lab')
dataset=json.loads((lab/'speed-input.json').read_text('utf8'))
def load(label):
    data=[json.loads(l) for l in open('build/'+label+'.jsonl',encoding='utf8')]
    assert [d['id'] for d in data]==[r['id'] for r in dataset]
    return data
old,new=map(load,sys.argv[1:3])
totals=Counter()
rows=[]
for row,a,b in zip(dataset,old,new):
    before,after=a['ok'],b['ok']
    category='改善' if after>before else '悪化' if before>after else '正解維持' if after else '誤答継続'
    totals[row['name'],category]+=1
    readings=lambda r:' | '.join('/'.join(s[0] for s in req) for req in r['events'][:1])
    rows.append([row['id'],row['name'],category,row['args'][1],row['args'][0],a['out'],b['out'],' / '.join(row['gold']),readings(a),readings(b)])
for group in ('space','hard','fresh'):
    print(group,{cat:totals[group,cat] for cat in ('正解維持','改善','悪化','誤答継続')})
print(sum(r['ok'] for r in old),sum(r['ok'] for r in new))
with open('comparison.csv','w',encoding='utf-8-sig',newline='') as f:
    w=csv.writer(f)
    w.writerow(['ID','問題群','判定','文脈','入力','旧出力','新出力','正解例','旧文節（初回）','新文節（初回）'])
    w.writerows(rows)
