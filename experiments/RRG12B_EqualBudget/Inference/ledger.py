"""No network. Exact rank partition, durable reservations and replay."""
import hashlib,json,os,re,zipfile,io,time
from collections import Counter
from pathlib import Path
from preflight import ROOT,need,sha,CFG,SPECS,plan,read,LOCK
CAP=842
PLAN_HASH='2603677bde682bf5eb796695fd95a9b70f83030667f542fc88ac4b9083b5c04e'
RUNTIME_HASH='85154f31097f206b4a026187ad84705522406ad917f565bb37ac4ba4908e6dad'
def canonical(o):return json.dumps(o,sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False)
def strict(s):
    def uniq(pairs):
        d=dict(pairs);need(len(pairs)==len(d),'duplicate keys');return d
    def bad(_):raise ValueError('non-finite JSON')
    return json.loads(s,object_pairs_hook=uniq,parse_constant=bad)
def fsha(q):
    h=hashlib.sha256()
    with q.open('rb') as f:
        for b in iter(lambda:f.read(4194304),b''):h.update(b)
    return h.hexdigest()
def durable(q,obj,mode='xb'):
    with q.open(mode) as f:
        f.write((canonical(obj)+'\n').encode());f.flush();os.fsync(f.fileno())
    if mode=='xb' and os.name=='posix':
        fd=os.open(q.parent,os.O_RDONLY)
        try:os.fsync(fd)
        finally:os.close(fd)
def load(q):return strict(q.read_bytes())
def rows(b):
    need(b.endswith(b'\n'),'partial journal')
    return [strict(i) for i in b.splitlines()]
def verify_files():
    p=ROOT/'MANIFEST.sha256'; names=set()
    for line in p.read_text().splitlines():
        h,k=line.split('  ',1);q=ROOT/k
        need(k not in names and q.is_file() and q.resolve()==q and q.is_relative_to(ROOT) and fsha(q)==h,'manifest '+k)
        names.add(k)
    actual={str(i.relative_to(ROOT)) for i in ROOT.rglob('*') if i.is_file() and '__pycache__' not in i.parts}
    need(names|{p.name}==actual,'unexpected or missing package files, keep output outside package')
    return fsha(p)
def validate(jobs,meta):
    need(len(jobs)==meta['cap']==CAP,'budget')
    need(meta['cpu_lock']==LOCK and meta['prior_lock']==CFG['prior_lock'],'input lock')
    keys=set();digests=set();expected=[];controls=[]
    for ds,(n,nf,nc,k,*_) in SPECS.items():
        plan(ds)
        pending=read(ds,'pending','rank id')
        controls+=read(ds,'controls','id overview local payload')
        expected.extend((ds,i['id'],int(i['rank'])) for i in pending)
        part=[{a:v for a,v in j.items() if a not in ('seq','dataset')} for j in jobs if j['dataset']==ds]
        need(sha(''.join(canonical(i)+'\n' for i in part).encode())==meta[ds]['prepared_sha256'],'prepared digest '+ds)
        need(meta[ds]['K']==k==meta[ds]['matched']+n,'partition')
    for i,(j,ref) in enumerate(zip(jobs,expected,strict=True),1):
        need(set(j)==set('seq dataset id rank overview local payload'.split()),'unexpected job fields')
        need(j['seq']==i and (j['dataset'],j['id'],j['rank'])==ref,'different ranking')
        need(all(re.fullmatch('[0-9a-f]{64}',j[s]) for s in ('payload','overview','local')),'digest')
        keys.add(j['id']);digests.add(j['payload'])
    need(len(keys)==len(digests)==CAP and len(controls)==467 and not any(t['id'] in keys or t['payload'] in digests for t in controls),'repeated task or control')
def frozen():
    need(fsha(ROOT/'lock.json')==PLAN_HASH and fsha(ROOT/'runtime.json')==RUNTIME_HASH,'lock drift')
    meta=load(ROOT/'lock.json');b=(ROOT/'jobs.jsonl').read_bytes()
    need(sha(b)==meta['jobs_sha256'],'job table changed')
    jobs=rows(b);validate(jobs,meta)
    rt=load(ROOT/'runtime.json')
    need(rt['revision']==CFG['revision'] and rt['model']==CFG['model'] and rt['model_identity_sha256']==fsha(ROOT/'weights.json'),'runtime drift')
    return jobs
def body(blob,j):
    need(sha(blob)==j['payload'],'request mismatch '+str(j['seq']))
    req=strict(blob)
    need(canonical(req).encode()==blob,'wire serialization')
    return req
def parsed(status,text):
    need(status==200 and len(text.encode())<32768 and 'base64,' not in text,'unexpected HTTP response')
    v=strict(text)
    need(v['model']==CFG['model'] and v['object']=='chat.completion' and re.fullmatch('[a-zA-Z0-9_.-]{1,150}',v['id']),'response identity')
    need(len(v['choices'])==1,'choice count')
    pick=v['choices'][0];msg=pick['message']
    need(pick['index']==0 and pick['finish_reason']=='stop' and msg['role']=='assistant' and not msg.get('refusal') and not msg.get('tool_calls'),'incomplete response')
    result=strict(msg['content'])
    need(isinstance(result,dict) and set(result)=={'answer'} and result['answer'] in ('yes','no','unsure'),'invalid answer')
    return result['answer'],v['id']
def once(q,record):
    need(q.parent.is_dir() and not q.is_symlink(),'unsafe once marker')
    durable(q,record)
def run_list(jobs,out,prepare,post):
    # A reservation may precede a transport failure. Never resend an uncertain request.
    need(0<len(jobs)<=CAP,'budget')
    need([j['seq'] for j in jobs]==list(range(1,1+len(jobs))) and len(set(j['payload'] for j in jobs))==len(jobs),'order or duplicate')
    a=out/'ATTEMPTS.jsonl';b=out/'RESPONSES.jsonl'
    for f in (a,b):
        with f.open('xb') as h:h.flush();os.fsync(h.fileno())
    received=set()
    for j in jobs:
        req=prepare(j)
        need(sha(canonical(req).encode())==j['payload'],'payload changed')
        record=dict(**j,reserved_ns=time.time_ns())
        durable(a,record,'ab')
        begin=time.monotonic();status,text=post(req)
        r=dict(seq=j['seq'],attempt_sha256=sha(canonical(record).encode()),http_status=status,
               response_sha256=sha(text.encode()),elapsed_s=round(time.monotonic()-begin,6))
        try:
            _,rid=parsed(status,text);need(rid not in received,'duplicate response ID')
        except Exception:
            durable(b,dict(**r,valid=False),'ab')
            raise
        received.add(rid);durable(b,dict(**r,valid=True,response_text=text),'ab')
        if j['seq']==1 or j['seq']%50==0:print('valid',j['seq'],flush=True)
def replay(jobs,attempts,responses):
    need(len(jobs)==len(attempts)==len(responses),'incomplete evidence')
    values=[];seen=set()
    for j,a,r in zip(jobs,attempts,responses,strict=True):
        need(set(a)==set(j)|{'reserved_ns'} and all(a[k]==v for k,v in j.items()) and type(a['reserved_ns'])==int,'job/attempt mismatch')
        need(r['seq']==a['seq'] and r['valid'] is True and r['attempt_sha256']==sha(canonical(a).encode()),'attempt link')
        need(sha(r['response_text'].encode())==r['response_sha256'],'body digest')
        answer,rid=parsed(r['http_status'],r['response_text'])
        need(rid not in seen,'response reuse');seen.add(rid)
        values.append(dict(**j,key=j['id']+'|S-V',answer=answer,valid=True,response_id=rid,attempt_sha256=r['attempt_sha256']))
    return values
def final_data(jobs,readbytes):
    a=readbytes('ATTEMPTS.jsonl');r=readbytes('RESPONSES.jsonl')
    vals=replay(jobs,rows(a),rows(r));need(len(vals)==CAP,'partial replay')
    answers=''.join(canonical(v)+'\n' for v in vals).encode()
    counts={ds:dict(Counter(v['answer'] for v in vals if v['dataset']==ds)) for ds in SPECS}
    return answers,dict(status='RRG12B_LOCKED_NO_GT',attempts=CAP,valid=CAP,retries=0,control_calls=0,
            smoke_included=True,answers_by_dataset=counts,plan_sha256=PLAN_HASH,runtime_sha256=RUNTIME_HASH,
            answers_sha256=sha(answers),attempts_sha256=sha(a),responses_sha256=sha(r))
def verify_zip(q):
    need(Path(str(q)+'.sha256').read_text().split()==[fsha(q),q.name],'result ZIP sha256')
    with zipfile.ZipFile(q) as z:
        need(len(z.infolist())<=20 and all(i.file_size<=40000000 for i in z.infolist()),'archive size')
        need(z.testzip() is None and len(z.namelist())==len(set(z.namelist())),'ZIP CRC or duplicate')
        orig=z.read('RESULT_SHA256SUMS').decode().splitlines()
        names=set()
        for line in orig:
            h,n=line.split('  ',1)
            need(n not in names and Path(n).name==n and sha(z.read(n))==h,'member digest');names.add(n)
        need(set(z.namelist())==names|{'RESULT_SHA256SUMS'},'roster')
        s=strict(z.read('SUMMARY.json'))
        need(s['manifest_sha256']==verify_files() and s['status']=='RRG12B_LOCKED_NO_GT','different package or not a complete run')
        need(names==set('SUMMARY.json CPU.json PROBE.json ONCE.json WORKER_ONCE.json GPU.json LAUNCH.json RELEASE.json ATTEMPTS.jsonl RESPONSES.jsonl SV_ANSWERS.jsonl PREDICTION_LOCK.json'.split()),'receipt roster')
        need(s['plan_sha256']==PLAN_HASH and s['reservations']==s['response_entries']==s['max_calls']==CAP and s['retries']==0 and s['read_gt'] is False,'run summary')
        cpu,probe,gate,worker,launch,release=[strict(z.read(n+'.json')) for n in ('CPU','PROBE','ONCE','WORKER_ONCE','LAUNCH','RELEASE')]
        need(cpu['manifest_sha256']==probe['manifest_sha256']==gate['manifest_sha256']==s['manifest_sha256'] and cpu['plan']==gate['plan']==PLAN_HASH,'stage/plan drift')
        need(cpu['payloads']==probe['payloads']==gate['cap']==CAP and probe['uid']==64211 and probe['weight_files']==14 and probe['unreadable_paths']==13,'preflight')
        need(cpu['counts']=={ds:dict(images=v[1],controls=v[2],payloads=v[0]) for ds,v in SPECS.items()},'CPU coverage')
        need(gate['cpu_sha256']==sha(z.read('CPU.json')) and gate['probe_sha256']==sha(z.read('PROBE.json')) and worker['gate']==sha(z.read('ONCE.json')),'run receipt links')
        need(launch['command']==load(ROOT/'runtime.json')['actual_launch_command'] and release['pid']==launch['pid'] and release['stopped'] is True and release['started'] is True,'launch or release')
        ans,lock=final_data(frozen(),z.read)
        need(ans==z.read('SV_ANSWERS.jsonl') and lock==strict(z.read('PREDICTION_LOCK.json')),'replay mismatch')
        return lock
