"""Replay the existing romaji benchmark in an isolated native Mozc session."""
import collections,json,os,re,subprocess,sys,tempfile,threading,time,unicodedata,uuid
from pathlib import Path

root=Path.cwd()
label=sys.argv[1]
source=Path(sys.argv[2]).resolve()
binary=Path(sys.argv[3]).resolve()
lab=Path('../outputs/fumiori-v260-deep-bench/selection_lab')
sys.path.insert(0,str(source))
sys.stdout.reconfigure(encoding='utf8')
temp=tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
os.environ.update(LOCALAPPDATA=temp.name,HF_HUB_OFFLINE='1',FUMIORI_CPU130_TRIAL='1',
    FUMIORI_CPU130_OVERLAP='shared',FUMIORI_MORPH_SUFFIX='1',YAMATANA_LIVE_CONVERSION='0',
    YAMATANA_RANKER_PIPE=r'\\.\pipe\ime280-'+uuid.uuid4().hex)
from ranker.ranker import _windows_pipe_server
from ranker.onnx_dual_encoder_ranker import OnnxDualEncoderIMEReranker
from ranker.parallel import ParallelScorer
from romaji_bench import ROMAJI_MAP,HIRAGANA_TABLE
if len(sys.argv) > 4:
    items = []
    for line in Path(sys.argv[4]).read_text('utf-8-sig').splitlines():
        if not line or line.startswith('#'):
            continue
        left,reading,gold=line.split('\t')
        items.append(dict(id='check-'+str(len(items)+1), args=[reading,left],
                          name='examples',gold=[gold]))
else:
    items=json.loads((lab/'speed-input.json').read_text('utf8'))
m=OnnxDualEncoderIMEReranker(settings=dict(compute_mode='cpu',user_correction_priority=False,context_chars=128),
    model_path=source/'models/onnx/dual-encoder-v2-130m-int8.onnx',candidate_store_path=Path(temp.name)/'bench.db')
p=ParallelScorer(source/'models/gpt')
assert p.loaded.result(100)
m.parallel=p
events=[]
original=m.rank_batch
committing=False
def trace(req):
    # Reproduce the saved benchmark: first candidate until Space.
    if not committing:
        return dict(request_id=req['request_id'],segments=[
            dict(id=s['id'],winner_id=s['candidates'][0]['id'],confidence=0.)
            for s in req['segments']])
    ans=original(req)
    events.append([(s['read'],[c.get('surface') or c['text'] for c in s['candidates']]) for s in req['segments']])
    return ans
m.rank_batch=trace
pipe=os.environ['YAMATANA_RANKER_PIPE']
threading.Thread(target=_windows_pipe_server,args=(pipe,m,False),daemon=True).start()
time.sleep(.5)
counts=collections.Counter()
def norm(s):return unicodedata.normalize('NFC',s)
with open('build/'+label+'.stderr','wb') as err, open('build/'+label+'.jsonl','w',encoding='utf8') as output, subprocess.Popen(
    [str(binary),'--test','--dictionary=oss','--profile='+temp.name+'/mozc'],stdin=subprocess.PIPE,
    stdout=subprocess.PIPE,stderr=err,encoding='utf8',creationflags=subprocess.CREATE_NO_WINDOW) as proc:
    def send(*lines):
        proc.stdin.write('\n'.join(lines)+'\n')
        proc.stdin.flush()
    def read():
        lines=[]
        while True:
            line=proc.stdout.readline()
            if not line or line.startswith('ERROR:'):raise RuntimeError((proc.poll(),lines,line))
            if not line.strip():
                value=re.search(r'^value: (".*")$', ''.join(lines),re.M)
                return json.loads(value[1]) if value else ''
            lines.append(line)
    send('SET_CONFIG\tincognito_mode\ttrue','SET_CONFIG\tuse_realtime_conversion\tfalse')
    try:
        for index,row in enumerate(items):
            reading,left=row['args'][:2]
            send('RESET_CONTEXT','SEND_KEY\tON')
            events.clear()
            text=[]
            def context():
                return 'context.preceding_text='+json.dumps(left+''.join(text),ensure_ascii=False)
            def commit():
                global committing
                committing=True
                send('SEND_KEY_WITH_OPTION\tSpace\t'+context(),'SHOW_OUTPUT')
                read()
                send('SEND_KEY_WITH_OPTION\tEnter\t'+context(),'SHOW_RESULT')
                text.append(read())
                committing=False
            pending=False
            for ch in ''.join(ROMAJI_MAP.get(t,t) for t in norm(reading).translate(HIRAGANA_TABLE)):
                if ord(ch)>127:
                    if pending:commit()
                    pending=False
                    text.append(ch)
                else:
                    send('SEND_KEY_WITH_OPTION\t'+ch+'\t'+context(),'SHOW_RESULT')
                    text.append(read())
                    pending=True
            if pending:commit()
            result=''.join(text)
            correct=norm(result) in set(map(norm,row['gold']))
            counts[row['name']]+=correct
            print(json.dumps(dict(id=row['id'],out=result,ok=correct,events=events),ensure_ascii=False),file=output,flush=True)
            if index%100==0:print(index,counts,len(events),result,flush=True)
    finally:
        proc.stdin.close()
        try:proc.wait(timeout=5)
        except subprocess.TimeoutExpired:proc.kill()
print(counts,sum(counts.values()),{k:v for k,v in m.cache_stats().items() if 'parallel' in k})
p.pool.shutdown()
m.candidate_store.close()
