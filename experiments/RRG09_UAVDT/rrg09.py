#!/usr/bin/env python3
"""Frozen RRG09 execution. No downloads, no training, no automatic retry.
Inference loads only inference/ and frozen/. Evaluation is a separate command.
"""
from __future__ import annotations
import argparse, base64, contextlib, csv, hashlib, importlib.metadata, io, json, math
from http import client as http_client
import os, shutil, signal, socket, subprocess, sys, time, zipfile
from collections import Counter, defaultdict
from pathlib import Path

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'frozen'))
from e2_core import parse, visual_action, canonical, digest, strict_load
MODEL='qwen3vl_8b';REV='0c351dd01ed87e9c1b53cbc748cba10e6187ff3b'
CAP=1858;LOGICAL=2299;CACHE=441;FRAMES=1000
HOST='127.0.0.1';PORT=8000
DATA_SHA='e82675c938e4e6bd65b4533dba2fb6a028e3e60bd3577cc2f3031504bd585b08'
def require(ok,msg):
    if not ok:raise ValueError(msg)
def sha(b):return hashlib.sha256(b).hexdigest()
def fsha(p,algorithm='sha256'):
    h=hashlib.new(algorithm)
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(4<<20),b''):h.update(b)
    return h.hexdigest()
def readj(p):return strict_load(Path(p).read_text())
def readl(p):
    with Path(p).open() as f:return [strict_load(l) for l in f if l.strip()]
def readc(p):
    with Path(p).open(newline='',encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def ix(rows,k='key'):
    d={r[k]:r for r in rows};require(len(d)==len(rows),'duplicate '+k);return d
def writej(p,x):
    p=Path(p);require(not p.exists(),'refuse overwrite '+str(p))
    with p.open('x',encoding='utf-8') as f:json.dump(x,f,ensure_ascii=False,indent=2,allow_nan=False);f.write('\n')
def writel(p,rows):
    with Path(p).open('x',encoding='utf-8') as f:
        for r in rows:f.write(canonical(r)+'\n')
def writec(p,rows):
    require(bool(rows),'empty CSV')
    with Path(p).open('x',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def append(p,x):
    with Path(p).open('a',encoding='utf-8') as f:
        f.write(canonical(x)+'\n');f.flush();os.fsync(f.fileno())
@contextlib.contextmanager
def exclusive(run):
    p=run/'WRITER.lock';fd=os.open(p,os.O_CREAT|os.O_EXCL|os.O_WRONLY,0o600)
    try:
        os.write(fd,str(os.getpid()).encode());os.close(fd);yield
    finally:p.unlink()
def verify_files(scope='inference'):
    # Only verify inference inputs/code here; evaluation labels are never opened by prepare/run.
    lines=(ROOT/'PACKAGE_SHA256SUMS').read_text().splitlines()
    seen=set()
    for line in lines:
        h,n=line.split('  ',1);p=(ROOT/n).resolve()
        require(p.is_relative_to(ROOT) and n not in seen,'manifest path/duplicate');seen.add(n)
        if scope=='inference' and n.startswith('evaluation_only/'):continue
        require(p.is_file() and fsha(p)==h,'package hash '+n)
    for p in ['rrg09.py','inference/frames.jsonl','inference/selection.jsonl','inference/new_tasks.jsonl','inference/cache.jsonl','inference/historical_view_hashes.jsonl','inference/original_visual_contract.json','frozen/FROZEN_S_CONTRACT.json','frozen/OFFICIAL_MODEL_METADATA.json']:
        require(p in seen,'missing manifest entry '+p)
    return fsha(ROOT/'PACKAGE_SHA256SUMS')
def manifest_hash(name):
    matches=[l.split('  ',1)[0] for l in (ROOT/'PACKAGE_SHA256SUMS').read_text().splitlines() if l.split('  ',1)[1]==name]
    require(len(matches)==1,'missing/duplicate manifest entry '+name)
    return matches[0]
def load_inputs():
    frames=ix(readl(ROOT/'inference/frames.jsonl'),'image_id')
    select=readl(ROOT/'inference/selection.jsonl');ss=ix(select)
    new=readl(ROOT/'inference/new_tasks.jsonl');nn=ix(new)
    cache=ix(readl(ROOT/'inference/cache.jsonl'))
    refs=ix(readl(ROOT/'inference/historical_view_hashes.jsonl'),'id')
    require(len(frames)==FRAMES and len(ss)==LOGICAL and len(nn)==CAP and len(cache)==CACHE,'frozen counts')
    require([r['rank'] for r in select]==list(range(1,LOGICAL+1)),'selection order')
    require(not(set(nn)&set(cache)) and set(nn)|set(cache)==set(ss),'cache/new partition')
    require([r['key'] for r in select if r['mode']=='NEW']==[r['key'] for r in new],'new order')
    for r in select:
        require(r['key']==r['id']+'|S-V' and r['image_id'] in frames,'selection identity')
        fr=frames[r['image_id']]
        require(r['image_sha256']==fr['file_sha256'] and r['image_rgb_sha256']==fr['rgb_sha256'] and r['image_name']==fr['image_name'] and (r['image_width'],r['image_height'])==(fr['width'],fr['height']),'selection image')
    for k,r in nn.items():require(ss[k]['mode']=='NEW' and (r['id'],r['rank'])==(ss[k]['id'],ss[k]['rank']),'task binding')
    hc=readj(ROOT/'inference/original_visual_contract.json')
    for k,r in cache.items():
        require(ss[k]['mode']=='CACHE' and r['attempt']['key']==r['result']['key']==k and r['attempt']['contract_sha']==digest(hc),'cache binding')
        require(validate_result(r['attempt'],r['result'])['valid'],'old cache format')
    require(set(refs)<={x['id'] for x in select},'view reference domain')
    return frames,select,new,cache,refs
def validate_result(attempt,result):
    require(result['key']==attempt['key'] and result['attempt_sha']==digest(attempt) and result['http_status']==200,'response binding')
    b=strict_load(result['response_text']);require(b['model']==MODEL and len(b['choices'])==1,'response model or cardinality')
    c=b['choices'][0]
    require(result['raw']==c['message'].get('content') and result['finish_reason']==c.get('finish_reason') and result.get('usage')==b.get('usage') and result.get('response_id')==b.get('id'),'raw vs envelope')
    p=parse('S-V',result['raw'],result['finish_reason'])
    require(p==result['parsed'],'parser drift')
    return p
def request_from_views(blobs):
    c=readj(ROOT/'frozen/FROZEN_S_CONTRACT.json')
    p=c['prompt_schema']['S-V']
    return {'model':MODEL,'messages':[{'role':'user','content':[{'type':'image_url','image_url':{'url':'data:image/jpeg;base64,'+base64.b64encode(b).decode()}} for b in blobs]+[{'type':'text','text':p['prompt']}]}],'temperature':c['temperature'],'max_tokens':c['max_tokens'],'response_format':{'type':'json_schema','json_schema':{'name':'classsplit_e2_s_v','strict':True,'schema':p['schema']}}}
def raw_views(im,q):
    # Literal raw-only historical Code3 geometry; compared to the original render on ALL 2299 on server.
    from PIL import Image,ImageDraw
    require(im.mode=='RGB','RGB required')
    W,H=im.size;x,y,r=map(float,q)
    require(all(math.isfinite(v) for v in (x,y,r)) and r>0 and x-r>=0 and y-r>=0 and x+r<=W and y+r<=H,'query geometry')
    k=min(1.,1280/max(W,H));ow,oh=max(1,round(W*k)),max(1,round(H*k))
    base=im.resize((ow,oh),Image.Resampling.BICUBIC)
    win=[int(max(x-2*r,0)),int(max(y-2*r,0)),int(min(x+2*r,W)),int(min(y+2*r,H))]
    crop=im.crop(tuple(win));s=640/max(crop.size);lw,lh=max(1,round(crop.width*s)),max(1,round(crop.height*s))
    require(win[0]<=x-r and win[1]<=y-r and win[2]>=x+r and win[3]>=y+r,'clipped query')
    out=[]
    for view,ww,scale,marker in [(base,[0,0,W,H],k,max(2,round(3*max(base.size)/1280))),(crop.resize((lw,lh),Image.Resampling.BICUBIC),win,s,3)]:
        xx=(x-ww[0])*scale;yy=(y-ww[1])*scale
        ImageDraw.Draw(view).ellipse([xx-r*scale,yy-r*scale,xx+r*scale,yy+r*scale],outline=(255,0,0),width=marker)
        buf=io.BytesIO();view.convert('RGB').save(buf,format='JPEG',quality=90);out.append(buf.getvalue())
    return out
def historical_exact(im,q,views):
    # Original archived rendering and request construction, not a reimplementation on server.
    from code3.core import render
    from code3.runners import build_request
    from run_e2_train_reference import make_request
    vv=render(im,q);item={'views':{}}
    data=[]
    for k in ('overview_marked','local_raw_marked'):
        b,m=vv[k];require(sha(b)==m['sha256'],'frozen render SHA');p=views/(m['sha256']+'.jpg')
        if not p.exists():p.write_bytes(b)
        require(fsha(p)==m['sha256'],'view file SHA');item['views'][k]=m;data.append(b)
    req=make_request(build_request(item,'R00',MODEL,views.parent),'S-V')
    require(data==raw_views(im,q) and req==request_from_views(data),'raw-only adapter/payload mismatch')
    return req,[sha(b) for b in data]
def file_for_frame(root,r):
    # explicit flat frozen names or exact official relative member; reject ambiguity with different bytes.
    paths=[root/r['image_name'],root/r['image_member']]
    if r['image_member'].startswith('UAV-benchmark-M/'):paths.append(root/r['image_member'].split('/',1)[1])
    hits=list(dict.fromkeys(p.resolve() for p in paths if p.is_file() and p.resolve().is_relative_to(root.resolve())))
    require(hits,'missing original frame '+r['image_id'])
    for p in hits:require(fsha(p)==r['file_sha256'],'original file SHA '+r['image_id'])
    return hits[0].read_bytes()
def verify_image(data,r):
    from PIL import Image
    require(sha(data)==r['file_sha256'],'raw file SHA '+r['image_id'])
    with Image.open(io.BytesIO(data)) as x:
        im=x.convert('RGB');require(im.size==(r['width'],r['height']) and sha(im.tobytes())==r['rgb_sha256'],'RGB/dimensions '+r['image_id']);return im
def prepare(args):
    package=verify_files();frames,sel,new,cache,refs=load_inputs()
    import PIL
    require(PIL.__version__=='13.0.0','historical Pillow 13.0.0 required, no install')
    # Actual frozen code import precondition.
    import cv2
    run=args.run.resolve();run.mkdir(parents=True,exist_ok=False)
    (run/'views').mkdir();audit=[];prepared=[];byframe=defaultdict(list)
    for x in sel:byframe[x['image_id']].append(x)
    z=None
    try:
        if args.data_zip:
            require(fsha(args.data_zip)==DATA_SHA,'official data ZIP SHA')
            z=zipfile.ZipFile(args.data_zip);require(len(set(z.namelist()))==len(z.namelist()),'official ZIP duplicate')
        for j,(i,r) in enumerate(frames.items(),1):
            b=z.read(r['image_member']) if z else file_for_frame(args.images_dir.resolve(),r)
            im=verify_image(b,r);audit.append({'image_id':i,'file_sha256':r['file_sha256'],'rgb_sha256':r['rgb_sha256'],'width':r['width'],'height':r['height']})
            for x in byframe[i]:
                k=x['key'];request,shas=historical_exact(im,[x['cx'],x['cy'],x['radius']],run/'views')
                ph=digest(request)
                if x['id'] in refs:require(shas==refs[x['id']]['image_shas'],'historical U view byte mismatch '+k)
                if k in cache:require(shas==cache[k]['attempt']['image_shas'] and ph==cache[k]['attempt']['payload_sha'],'historical S-V full payload mismatch '+k)
                prepared.append({'key':k,'rank':x['rank'],'mode':x['mode'],'image_shas':shas,'payload_sha':ph})
            if j%100==0:print('verified original frames',j,'/',FRAMES,flush=True)
        require(len(audit)==FRAMES and len(prepared)==LOGICAL,'preflight counts')
        prepared.sort(key=lambda r:r['rank'])
        require([x['key'] for x in prepared]==[x['key'] for x in sel],'preflight roster')
        writel(run/'FRAME_AUDIT.jsonl',audit);writel(run/'PREPARED_REQUESTS.jsonl',prepared)
        record={'status':'CPU_PREFLIGHT_PASS','package_sha256':package,'verified_frames':FRAMES,'rendered_exact':LOGICAL,'historical_sv_payloads_verified':CACHE,'historical_U_view_checks':len(refs),'new_requests_planned':CAP,'prepared_requests_sha256':fsha(run/'PREPARED_REQUESTS.jsonl'),'frame_audit_sha256':fsha(run/'FRAME_AUDIT.jsonl'),'source_type':'verified_official_zip' if z else 'verified_existing_images','pillow_version':PIL.__version__,'opencv_version':cv2.__version__,'new_VLM_requests':0}
        writej(run/'PREFLIGHT.json',record);print(json.dumps(record,indent=2))
    except BaseException as e:
        writej(run/'PREPARE_FAILURE.json',{'error':str(e),'verified_frames':len(audit),'prepared_count':len(prepared),'new_VLM_requests':0});raise
    finally:
        if z:z.close()
def prepared_for_run(run):
    pack=verify_files();frames,sel,new,cache,refs=load_inputs();p=readj(run/'PREFLIGHT.json')
    require(p['status']=='CPU_PREFLIGHT_PASS' and p['package_sha256']==pack and p['verified_frames']==FRAMES and p['rendered_exact']==LOGICAL and p['historical_sv_payloads_verified']==CACHE and p['new_requests_planned']==CAP and p['historical_U_view_checks']==len(refs),'preflight status')
    require(fsha(run/'PREPARED_REQUESTS.jsonl')==p['prepared_requests_sha256'] and fsha(run/'FRAME_AUDIT.jsonl')==p['frame_audit_sha256'],'prepared SHA')
    pp=ix(readl(run/'PREPARED_REQUESTS.jsonl'));ff=ix(readl(run/'FRAME_AUDIT.jsonl'),'image_id')
    require(len(pp)==LOGICAL and set(pp)=={x['key'] for x in sel} and set(ff)==set(frames),'prepared roster')
    for i,r in frames.items():require(ff[i]['file_sha256']==r['file_sha256'] and ff[i]['rgb_sha256']==r['rgb_sha256'] and (ff[i]['width'],ff[i]['height'])==(r['width'],r['height']),'frame audit')
    for x in sel:
        row=pp[x['key']]
        require((row['rank'],row['mode'])==(x['rank'],x['mode']),'prepared route')
        request=load_request(run,row)
        if x['key'] in cache:
            h=cache[x['key']]['attempt'];require(h['payload_sha']==row['payload_sha'] and h['image_shas']==row['image_shas'],'prepared cache mismatch')
        if x['id'] in refs:require(row['image_shas']==refs[x['id']]['image_shas'],'prepared view reference mismatch')
    return sel,new,cache,pp
def load_request(run,row):
    hs=row['image_shas'];require(len(hs)==2 and all(len(h)==64 and all(c in '0123456789abcdef' for c in h) for h in hs),'image SHA strings')
    b=[(run/'views'/(h+'.jpg')).read_bytes() for h in hs]
    require([sha(x) for x in b]==hs,'view bytes changed')
    req=request_from_views(b);require(digest(req)==row['payload_sha'],'payload changed');return req
def verify_model(path,metadata=None):
    meta=metadata or readj(ROOT/'frozen/OFFICIAL_MODEL_METADATA.json')
    require(meta['resolved_revision']==REV and meta['repo_id']=='Qwen/Qwen3-VL-8B-Instruct','weight manifest identity')
    files={}
    for n,m in sorted(meta['files'].items()):
        require(Path(n).name==n,'unsafe file')
        f=path/n;require(f.is_file() and f.stat().st_size==m['size_bytes'],'missing/wrong size model file '+n)
        if m['official_lfs_sha256']:
            h=fsha(f);require(h==m['official_lfs_sha256'],'model weight SHA '+n)
            files[n]={'sha256':h,'size_bytes':f.stat().st_size}
        else:
            b=f.read_bytes();git=hashlib.sha1(('blob '+str(len(b))+'\0').encode()+b).hexdigest()
            require(git==m['official_git_blob_oid'],'official support-file git SHA '+n)
            files[n]={'sha256':sha(b),'official_git_blob_oid':git,'size_bytes':len(b)}
    shards={n for n in files if n.endswith('.safetensors')}
    require(len(shards)==4 and set(readj(path/'model.safetensors.index.json')['weight_map'].values())==shards,'weight index')
    require(set(p.name for p in path.glob('*.safetensors'))==shards,'extra model weights')
    require('Qwen3VLForConditionalGeneration' in readj(path/'config.json')['architectures'],'architecture')
    # Extra alternate configuration/model files could alter resolution; reject known sensitive alternatives.
    for n in ('adapter_config.json','adapter_model.safetensors','pytorch_model.bin','chat_template.jinja','processor_config.json','model.bin'):
        require(not (path/n).exists(),'unverified alternate model artifact '+n)
    return {'repo_id':meta['repo_id'],'revision':REV,'model_dir':str(path.resolve()),'files':files}
def cmdout(cmd):
    return subprocess.check_output(cmd,text=True,stderr=subprocess.STDOUT,timeout=20)
def gpu_check(index):
    out=cmdout(['nvidia-smi','--query-gpu=index,uuid,name,memory.total,memory.free,utilization.gpu','--format=csv,noheader,nounits'])
    rr=[x.strip().split(',') for x in out.splitlines() if x.strip()]
    rows=[list(map(str.strip,x)) for x in rr];m=[x for x in rows if x[0]==str(index)]
    require(len(m)==1,'GPU not found');m=m[0]
    proc=cmdout(['nvidia-smi','--query-compute-apps=gpu_uuid,pid,used_gpu_memory','--format=csv,noheader,nounits'])
    require(not any(l.split(',')[0].strip()==m[1] for l in proc.splitlines() if l.strip()),'selected GPU has other compute jobs; preserve them')
    total,free,util=int(m[3]),int(m[4]),int(m[5])
    require(free>=math.ceil(.9*total) and free>=22000 and util<=5,'insufficient idle GPU resources for original unquantized model')
    return {'index':int(m[0]),'uuid':m[1],'name':m[2],'total_MiB':total,'free_MiB':free,'util_pct':util,'query':out,'compute_query':proc}
def free_port():
    with socket.socket() as s:
        s.setsockopt(socket.SOL_SOCKET,socket.SO_REUSEADDR,1)
        s.bind((HOST,PORT))
def http(method,path,body=None,timeout=180):
    # No redirects, proxies, authentication, paid endpoints, or network retry.
    c=http_client.HTTPConnection(HOST,PORT,timeout=timeout)
    try:
        wire=canonical(body).encode() if body is not None else None
        c.request(method,path,body=wire,headers={'Content-Type':'application/json'} if wire else {})
        r=c.getresponse();return r.status,r.read().decode('utf-8',errors='replace')
    finally:c.close()
def launch_cmd(model_dir):
    exe=Path(sys.executable).parent/'vllm';require(exe.is_file(),'existing vLLM executable missing')
    old=readj(ROOT/'frozen/UAVDT_ACTUAL_LAUNCH.json')
    cmd=list(old['actual_launch_command']);cmd[:2]=[sys.executable,str(exe)];cmd[3]=str(model_dir.resolve())
    # EXACT UAVDT runtime defaults, including generation config auto, NOT later Phase1B config=vllm.
    require(cmd[2]=='serve' and cmd[4:]==old['actual_launch_command'][4:],'launch flags changed')
    return cmd
def own_listener(proc):
    # Linux server: ensure the actual loopback listener is held by the newly created group.
    inodes=set()
    for l in Path('/proc/net/tcp').read_text().splitlines()[1:]:
        x=l.split()
        if x[1]==f'0100007F:{PORT:04X}' and x[3]=='0A':inodes.add(x[9])
    require(bool(inodes),'task loopback listener not found')
    holders=set()
    for d in Path('/proc').iterdir():
        if not d.name.isdigit():continue
        try:
            if os.getpgid(int(d.name))!=proc.pid:continue
            for f in (d/'fd').iterdir():
                try:
                    v=os.readlink(f)
                    if v.startswith('socket:[') and v[8:-1] in inodes:holders.add(v[8:-1])
                except OSError:pass
        except (OSError,ProcessLookupError):pass
    require(inodes<=holders,'port listener not owned by launched process group')

def stop_owned(proc):
    if proc is None:return {'started':False,'stopped':True}
    forced=False
    def alive():
        proc.poll()
        try:os.killpg(proc.pid,0);return True
        except ProcessLookupError:return False
    try:os.killpg(proc.pid,signal.SIGTERM)
    except ProcessLookupError:pass
    deadline=time.monotonic()+45
    while alive() and time.monotonic()<deadline:time.sleep(.5)
    if alive():
        forced=True
        try:os.killpg(proc.pid,signal.SIGKILL)
        except ProcessLookupError:pass
        deadline=time.monotonic()+10
        while alive() and time.monotonic()<deadline:time.sleep(.5)
    proc.poll()
    return {'started':True,'pid':proc.pid,'exit_code':proc.returncode,'forced_task_owned_kill':forced,'stopped':not alive()}

def make_result(attempt,status,raw_body,latency):
    result={'key':attempt['key'],'attempt_sha':digest(attempt),'http_status':status,'response_text':raw_body,'latency_s':latency}
    if status!=200:return result
    body=strict_load(raw_body);require(body['model']==MODEL and len(body['choices'])==1,'response envelope')
    ch=body['choices'][0];result.update(raw=ch['message'].get('content'),finish_reason=ch.get('finish_reason'),response_id=body.get('id'),usage=body.get('usage'))
    result['parsed']=parse('S-V',result['raw'],result['finish_reason']);validate_result(attempt,result);return result
def infer(args):
    require(args.confirm_execute=='RRG09_1858','explicit execution switch missing')
    run=args.run.resolve()
    with exclusive(run):
        for n in ('ATTEMPTS.jsonl','RESULTS.jsonl','RUN_STATUS.json','RUN_CONTRACT.json','INFERENCE_FAILURE.json','MODEL_IDENTITY.json','SERVER_LAUNCH.json'):
            require(not (run/n).exists(),'prior execution or failure; do not re-run '+n)
        sel,new,cache,pp=prepared_for_run(run)
        require(importlib.metadata.version('vllm')=='0.12.0','historical vLLM version required')
        model=args.model_dir.resolve();proc=None;attempts=0;responses=0;valid=0;failed=None;resources={}
        try:
            # Model bytes verified BEFORE any GPU service launch.
            ident=verify_model(model);writej(run/'MODEL_IDENTITY.json',ident)
            before=gpu_check(args.gpu_index);free_port();writej(run/'GPU_BEFORE.json',before)
            cmd=launch_cmd(model)
            env=os.environ.copy();allowed=readj(ROOT/'frozen/UAVDT_ACTUAL_LAUNCH.json')['actual_launch_environment_allowlist'];allowed['CUDA_VISIBLE_DEVICES']=str(args.gpu_index);env.update(allowed)
            for k in ('VLLM_USE_V1','VLLM_ATTENTION_BACKEND','VLLM_USE_MODELSCOPE','HF_ENDPOINT','PYTHONPATH','VLLM_CONFIG_ROOT'):
                require(not env.get(k),'unreviewed environment override '+k)
            writej(run/'RUN_CONTRACT.json',{'package_sha256':fsha(ROOT/'PACKAGE_SHA256SUMS'),'preflight_sha256':fsha(run/'PREFLIGHT.json'),'model_identity_sha256':fsha(run/'MODEL_IDENTITY.json'),'max_new_attempts':CAP,'logical_requests':LOGICAL,'cache':CACHE,'model':MODEL,'revision':REV,'endpoint':'http://127.0.0.1:8000/v1','historical_sampling':'UAVDT actual command default generation_config auto','actual_launch_command':cmd,'environment_allowlist':allowed,'vllm_version':'0.12.0','path_migration_only':True})
            contract_sha=digest(readj(run/'RUN_CONTRACT.json'))
            with (run/'SERVER.log').open('x') as log:
                proc=subprocess.Popen(cmd,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                writej(run/'SERVER_LAUNCH.json',{'pid':proc.pid,'actual_launch_command':cmd,'environment_allowlist':allowed,'model_identity_sha256':fsha(run/'MODEL_IDENTITY.json'),'start_unix':time.time(),'task_owned':True})
                for _ in range(180):
                    require(proc.poll() is None,'task vLLM exited before ready')
                    try:
                        st,body=http('GET','/v1/models',timeout=3)
                        if st==200:
                            ids=[x.get('id') for x in strict_load(body).get('data',[])]
                            require(ids==[MODEL],'server model list mismatch');break
                    except (ConnectionError,OSError,http_client.HTTPException):pass
                    time.sleep(3)
                else:raise RuntimeError('health timeout')
                own_listener(proc)
                writej(run/'HEALTH.json',{'status':200,'response':strict_load(body),'server_pid':proc.pid})
                for task in new:
                    require(proc.poll() is None and attempts<CAP,'service stopped or cap')
                    k=task['key'];row=pp[k];req=load_request(run,row)
                    a={'key':k,'rank':task['rank'],'payload_sha':row['payload_sha'],'image_shas':row['image_shas'],'contract_sha':contract_sha,'at_unix':time.time()}
                    append(run/'ATTEMPTS.jsonl',a);attempts+=1;start=time.monotonic()
                    status,body=http('POST','/v1/chat/completions',req)
                    # Preserve raw outcome even on non-200/malformed envelope.
                    try:r=make_result(a,status,body,time.monotonic()-start)
                    except BaseException:
                        append(run/'RESULTS.jsonl',{'key':k,'attempt_sha':digest(a),'http_status':status,'response_text':body,'latency_s':time.monotonic()-start,'failure':'invalid response envelope'})
                        responses+=1;raise
                    append(run/'RESULTS.jsonl',r);responses+=1
                    require(status==200,'HTTP failure; no retry')
                    valid+=int(r['parsed']['valid'])
                    if attempts==1:require(r['parsed']['valid'],'first budgeted smoke invalid; stop')
                    if attempts%25==0 or attempts==CAP:print('new requests',attempts,'/',CAP,flush=True)
            require(attempts==responses==CAP,'incomplete ledger')
        except BaseException as e:
            failed=repr(e);writej(run/'INFERENCE_FAILURE.json',{'error':failed,'actual_attempts':attempts,'recorded_responses':responses,'automatic_retry':False})
        finally:
            resources=stop_owned(proc)
            try:resources['gpu_after']=cmdout(['nvidia-smi','--query-gpu=index,uuid,memory.total,memory.free,utilization.gpu','--format=csv,noheader,nounits'])
            except Exception as e:resources['gpu_after_error']=str(e)
            writej(run/'RESOURCE_RELEASE.json',resources)
            writej(run/'RUN_STATUS.json',{'status':'COMPLETE' if failed is None and attempts==responses==CAP and resources['stopped'] else 'PARTIAL_OR_BLOCKED','actual_attempts':attempts,'recorded_responses':responses,'schema_valid':valid,'cache_count':CACHE,'logical_planned':LOGICAL,'new_retry_count':0,'other_processes_stopped':False,'error':failed,'resource_release':resources})
        require(failed is None and attempts==responses==CAP and resources['stopped'],'run incomplete; preserve evidence; do not retry')
    print('Complete; evaluate once using separate command.')
def action_for(base,answer,selected):
    require(base in ('PASS','NONPASS','CONFIRM'),'invalid base action')
    if base!='PASS' or not selected:return base
    require(answer in ('yes','no','unsure','invalid'),'missing answer')
    return visual_action(answer)
def group_metrics(rows,methods):
    import numpy as np
    group=sorted({x['group'] for x in rows});require(len(group)==20,'group count')
    inds={g:i for i,g in enumerate(group)};labs=('positive','negative','unresolved')
    den=np.zeros((len(group),3),int);counts={m:np.zeros_like(den) for m in methods}
    for x in rows:
        g=inds[x['group']];l=labs.index(x['label']);den[g,l]+=1
        for m in methods:counts[m][g,l]+=int(x[m]=='PASS')
    require(tuple(map(int,den.sum(axis=0)))==(3273,14101,6626),'denominators')
    draws=np.random.default_rng(0).integers(0,len(group),(2000,len(group)))
    bootden=den[draws].sum(axis=1)[:,:2];require(np.all(bootden>0),'group bootstrap denominator')
    met=[];gs=[];loo=[];cis=[]
    for m in methods:
        ps,ns,us=map(int,counts[m].sum(axis=0));d=counts[m]-counts['D1']
        pt,ng,un=map(int,-d.sum(axis=0));delta=100*d.sum(axis=0)/den.sum(axis=0)
        interval=np.quantile(100*d[draws].sum(axis=1)[:,:2]/bootden,[.025,.975],axis=0).T
        (pl,ph),(nl,nh)=map(list,interval)
        gate_count=bool(pt>=31 and ng<=423);gate_stats=bool(ph<0 and nl>=-3)
        a=Counter(x[m] for x in rows);logical={'D1':0,'M1':0,'ORIGINAL':2299,'M1_RISK_SV':2299,'U':2400,'S':4800,'U-wide':4800}[m]
        met.append({'method':m,'positive_pass':ps,'negative_pass':ns,'unresolved_pass':us,'positive_withdrawn_vs_D1':pt,'negative_lost_vs_D1':ng,'unresolved_withdrawn_vs_D1':un,'positive_pass_pct':100*ps/3273,'negative_pass_pct':100*ns/14101,'delta_positive_pp_vs_D1':float(delta[0]),'delta_negative_pp_vs_D1':float(delta[1]),'positive_ci_low':float(pl),'positive_ci_high':float(ph),'negative_ci_low':float(nl),'negative_ci_high':float(nh),'positive_groups_with_net_reduction':int((d[:,0]<0).sum()),'PASS':a['PASS'],'NONPASS':a['NONPASS'],'CONFIRM':a['CONFIRM'],'logical_requests':logical,'new_actual_requests':CAP if m=='M1_RISK_SV' else 0,'numeric_gate':gate_count,'group_gate':gate_stats,'narrow_budget_gate':logical<=2400,'all_reference_gates_narrow':gate_count and gate_stats and logical<=2400})
        for i,g in enumerate(group):
            p,n,u=map(int,den[i]);dp,dn,du=map(int,-d[i])
            gs.append({'method':m,'group':g,'positive_n':p,'negative_n':n,'unresolved_n':u,'positive_pass':int(counts[m][i,0]),'negative_pass':int(counts[m][i,1]),'unresolved_pass':int(counts[m][i,2]),'positive_withdrawn':dp,'negative_lost':dn,'unresolved_withdrawn':du})
            require(3273-p>0 and 14101-n>0,'leave group denominator')
            loo.append({'method':m,'omitted_group':g,'positive_corrections':pt-dp,'negative_losses':ng-dn,'positive_delta_pp':-100*(pt-dp)/(3273-p),'negative_delta_pp':-100*(ng-dn)/(14101-n)})
        if m=='M1_RISK_SV':
            for comp in ('M1','ORIGINAL','D1','U','S','U-wide'):
                pair=counts[m]-counts[comp];ci=np.quantile(100*pair[draws].sum(axis=1)[:,:2]/bootden,[.025,.975],axis=0).T
                cis.append({'method':m,'reference':comp,'positive_delta_pp':float(100*pair[:,0].sum()/3273),'negative_delta_pp':float(100*pair[:,1].sum()/14101),'positive_ci_low':float(ci[0,0]),'positive_ci_high':float(ci[0,1]),'negative_ci_low':float(ci[1,0]),'negative_ci_high':float(ci[1,1])})
    return met,gs,loo,cis
def freeze_actions(sel,new,cache,attempts,results,pp,contract):
    allowed={x['key'] for x in new}
    require(len(attempts)==len(results)==CAP and set(attempts)==set(results)==allowed,'incomplete/extraneous request ledger')
    require(list(attempts)==[x['key'] for x in new] and list(results)==[x['key'] for x in new],'ledger order')
    ans={}
    for k,a in attempts.items():
        row=pp[k];require(a['contract_sha']==digest(contract) and a['payload_sha']==row['payload_sha'] and a['image_shas']==row['image_shas'] and a['rank']==row['rank'],'new ledger binding')
        parsed=validate_result(a,results[k]);ans[k]=parsed['answers']['answer']
    require(results[new[0]['key']]['parsed']['valid'],'smoke invalid')
    for k,v in cache.items():
        require(pp[k]['payload_sha']==v['attempt']['payload_sha'] and pp[k]['image_shas']==v['attempt']['image_shas'],'cache payload binding')
        ans[k]=validate_result(v['attempt'],v['result'])['answers']['answer']
    require(set(ans)=={x['key'] for x in sel} and len(ans)==LOGICAL,'combined answers')
    return ans
def evaluate(args):
    run=args.run.resolve();pack=verify_files(scope='inference')
    require(not (run/'INFERENCE_FAILURE.json').exists() and not (run/'WRITER.lock').exists(),'incomplete or active run; no definitive evaluation')
    status=readj(run/'RUN_STATUS.json');require(status['status']=='COMPLETE' and status['actual_attempts']==status['recorded_responses']==CAP and status['new_retry_count']==0 and status['resource_release']['stopped'],'run status incomplete')
    contract=readj(run/'RUN_CONTRACT.json');require(contract['package_sha256']==pack and contract['preflight_sha256']==fsha(run/'PREFLIGHT.json') and contract['model_identity_sha256']==fsha(run/'MODEL_IDENTITY.json') and contract['max_new_attempts']==CAP and contract['logical_requests']==LOGICAL and contract['cache']==CACHE and contract['model']==MODEL and contract['revision']==REV and contract['vllm_version']=='0.12.0','run lock')
    p=readj(run/'PREFLIGHT.json');require(p['status']=='CPU_PREFLIGHT_PASS' and p['package_sha256']==pack and p['verified_frames']==FRAMES and p['rendered_exact']==LOGICAL and p['historical_sv_payloads_verified']==CACHE and p['prepared_requests_sha256']==fsha(run/'PREPARED_REQUESTS.jsonl') and p['frame_audit_sha256']==fsha(run/'FRAME_AUDIT.jsonl'),'preflight identity')
    ident=readj(run/'MODEL_IDENTITY.json');meta=readj(ROOT/'frozen/OFFICIAL_MODEL_METADATA.json')
    require(ident['revision']==REV and set(ident['files'])==set(meta['files']),'model manifest roster')
    for n,m in meta['files'].items():
        x=ident['files'][n];require(x['size_bytes']==m['size_bytes'] and (x['sha256']==m['official_lfs_sha256'] if m['official_lfs_sha256'] else x['official_git_blob_oid']==m['official_git_blob_oid']),'model evidence '+n)
    launch=readj(run/'SERVER_LAUNCH.json');old=readj(ROOT/'frozen/UAVDT_ACTUAL_LAUNCH.json')
    require(launch['task_owned'] and launch['actual_launch_command']==contract['actual_launch_command'] and launch['actual_launch_command'][4:]==old['actual_launch_command'][4:] and launch['model_identity_sha256']==contract['model_identity_sha256'],'launch flags/evidence')
    frames,sel,new,cache,refs=load_inputs()
    pp=ix(readl(run/'PREPARED_REQUESTS.jsonl'));ff=ix(readl(run/'FRAME_AUDIT.jsonl'),'image_id')
    require(set(ff)==set(frames) and all(ff[i]['file_sha256']==f['file_sha256'] and ff[i]['rgb_sha256']==f['rgb_sha256'] and (ff[i]['width'],ff[i]['height'])==(f['width'],f['height']) for i,f in frames.items()),'frame evidence')
    require(set(pp)=={x['key'] for x in sel} and all((pp[x['key']]['rank'],pp[x['key']]['mode'])==(x['rank'],x['mode']) for x in sel) and all(pp[x['key']]['image_shas']==refs[x['id']]['image_shas'] for x in sel if x['id'] in refs),'prepared roster/refs')
    att=ix(readl(run/'ATTEMPTS.jsonl'));res=ix(readl(run/'RESULTS.jsonl'))
    ans=freeze_actions(sel,new,cache,att,res,pp,contract)
    out=run/'evaluation';out.mkdir(exist_ok=False)
    # Only baseline actions/identity loaded; labels remain separate until candidate actions frozen.
    require(fsha(ROOT/'evaluation_only/baseline_actions.csv')==manifest_hash('evaluation_only/baseline_actions.csv'),'baseline file SHA')
    base=ix(readc(ROOT/'evaluation_only/baseline_actions.csv'),'id');sset={x['id'] for x in sel};require(len(base)==24000 and sset<=set(base),'baseline domain')
    predictions=[]
    for i,x in sorted(base.items()):
        k=i+'|S-V';a=ans.get(k,'NOT_QUERIED')
        require(i not in sset or (x['M1']==x['D1']=='PASS'),'selected non-PASS')
        action=action_for(x['M1'],a,i in sset)
        require(x['D1']=='PASS' or action==x['D1'],'D1 nonPASS recovered')
        require(x['M1']=='PASS' or action==x['M1'],'M1 nonPASS recovered')
        predictions.append({**x,'selected':int(i in sset),'origin':'NEW' if k in att else 'CACHE' if k in cache else 'NOT_QUERIED','SV_answer':a,'M1_RISK_SV':action})
    writec(out/'PREDICTIONS_NO_LABELS.csv',predictions)
    pred_sha=fsha(out/'PREDICTIONS_NO_LABELS.csv')
    writej(out/'PREDICTION_LOCK.json',{'prediction_sha256':pred_sha,'attempt_sha256':fsha(run/'ATTEMPTS.jsonl'),'result_sha256':fsha(run/'RESULTS.jsonl'),'selection_sha256':fsha(ROOT/'inference/selection.jsonl')})
    # Outcome join after freeze; never feed label to model.
    require(fsha(ROOT/'evaluation_only/labels.csv')==manifest_hash('evaluation_only/labels.csv'),'label file SHA')
    gt=ix(readc(ROOT/'evaluation_only/labels.csv'),'id');require(set(gt)==set(base),'label roster')
    rows=[]
    for x in predictions:
        l=gt[x['id']];require((x['group'],x['cohort'])==(l['group'],l['cohort']),'label identity')
        rows.append({**x,'label':l['label']})
    require(fsha(out/'PREDICTIONS_NO_LABELS.csv')==pred_sha,'prediction drift')
    methods=('D1','M1','ORIGINAL','U','S','U-wide','M1_RISK_SV')
    met,gs,loo,ci=group_metrics(rows,methods)
    metrics={m['method']:m for m in met}
    for k,value in [('D1',(122,10915)),('M1',(101,10847)),('ORIGINAL',(87,10742)),('U',(104,10480)),('S',(98,10444)),('U-wide',(101,10348))]:
        require((metrics[k]['positive_pass'],metrics[k]['negative_pass'])==value,'reference drift')
    old=metrics['ORIGINAL'];newm=metrics['M1_RISK_SV']
    paired=[];contrib=[];cohorts=[]
    for l in ('positive','negative','unresolved'):
        x=[z for z in rows if z['label']==l]
        counts=Counter((z['ORIGINAL'],z['M1_RISK_SV']) for z in x)
        for a in ('PASS','NONPASS','CONFIRM'):
            for b in ('PASS','NONPASS','CONFIRM'):paired.append({'label':l,'original_action':a,'new_action':b,'count':counts[a,b]})
        for origin in ('CACHE','NEW'):
            for sv in ('yes','no','unsure','invalid'):
                q=[z for z in x if z['origin']==origin and z['SV_answer']==sv]
                contrib.append({'label':l,'origin':origin,'answer':sv,'count':len(q),'withdrawn':sum(z['M1']=='PASS' and z['M1_RISK_SV']!='PASS' for z in q)})
    for c in ('original_200','new_800'):
        for m in methods:
            for l in ('positive','negative','unresolved'):
                q=[x for x in rows if x['cohort']==c and x['label']==l];cohorts.append({'cohort':c,'method':m,'label':l,'denominator':len(q),'pass_count':sum(z[m]=='PASS' for z in q)})
    writec(out/'PAIRED_ACTIONS.csv',rows);writec(out/'METRICS.csv',met);writec(out/'GROUP_COUNTS.csv',gs);writec(out/'LEAVE_ONE_GROUP.csv',loo);writec(out/'PAIRED_BOOTSTRAP.csv',ci);writec(out/'OLD_VS_NEW_TRANSITIONS.csv',paired);writec(out/'RESPONSE_ATTRIBUTION.csv',contrib);writec(out/'COHORT_METRICS.csv',cohorts)
    new_pos_gain=sum(x['label']=='positive' and x['ORIGINAL']=='PASS' and x['M1_RISK_SV']!='PASS' for x in rows)
    new_pos_loss=sum(x['label']=='positive' and x['ORIGINAL']!='PASS' and x['M1_RISK_SV']=='PASS' for x in rows)
    require(old['positive_pass']-newm['positive_pass']==new_pos_gain-new_pos_loss,'paired gain/loss')
    nres=list(res.values());tokens={k:(sum(x['usage'][k] for x in nres) if all(type((x.get('usage') or {}).get(k)) is int for x in nres) else None) for k in ('prompt_tokens','completion_tokens','total_tokens')}
    summary={'status':'COMPLETE_OBSERVED_PANEL_POST_HOC','primary':'M1_RISK_SV vs D1','independent_confirmation':False,'original_candidate_replaced':False,'reference_gates_pass':newm['all_reference_gates_narrow'],'strict_positive_improvement_vs_original':newm['positive_pass']<old['positive_pass'],'next_candidate_decision':'CONDITIONAL_GO_INDEPENDENT_QUALIFICATION_ONLY' if newm['all_reference_gates_narrow'] and newm['positive_pass']<old['positive_pass'] else 'NO_GO_ORIGINAL_REFERENCE_GATE_OR_COMPARISON_NOT_MET','primary_result':newm,'old_reference':old,'new_positive_withdrawals_vs_original':new_pos_gain,'lost_original_positive_withdrawals':new_pos_loss,'new_requests':CAP,'exact_cache_reused':CACHE,'logical_requests':LOGICAL,'new_retry_count':0,'new_GPU_detector_calls':0,'fit_calls':0,'new_latency_seconds_total':sum(x['latency_s'] for x in nres),'new_tokens':tokens,'new_parsed_valid':sum(x['parsed']['valid'] for x in nres),'prediction_sha256':pred_sha,'statistical_scope':'20 historical source sequences; paired bootstrap 2000 seed 0; not independent acquisition sites','scope_limit':'Any-vehicle partial-overlap prompt vs labeled car/truck/bus center endpoint; confirm is a withdrawal, not necessarily verified detection.'}
    writej(out/'SUMMARY.json',summary);print(json.dumps(summary,indent=2))
def export(args):
    run=args.run.resolve();out=args.zip.resolve()
    require(not out.exists() and not Path(str(out)+'.sha256').exists(),'output exists')
    require(run.is_dir() and not (run/'WRITER.lock').exists(),'run absent or active')
    files=[p for p in run.rglob('*') if p.is_file() and 'views' not in p.relative_to(run).parts and not p.is_symlink()]
    require(files,'nothing to return')
    with zipfile.ZipFile(out,'x',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        manifest=[]
        for p in sorted(files):
            n='run/'+p.relative_to(run).as_posix();z.write(p,n);manifest.append(fsha(p)+'  '+n)
        for p in (ROOT/'PROTOCOL.json',ROOT/'BUILD_STATUS.json',ROOT/'PACKAGE_SHA256SUMS'):
            n='execution_identity/'+p.name;z.write(p,n);manifest.append(fsha(p)+'  '+n)
        z.writestr('RESULT_SHA256SUMS','\n'.join(manifest)+'\n')
    with zipfile.ZipFile(out) as z:
        require(z.testzip() is None,'ZIP CRC')
        for l in z.read('RESULT_SHA256SUMS').decode().splitlines():
            h,n=l.split('  ',1);require(sha(z.read(n))==h,'ZIP member SHA')
    Path(str(out)+'.sha256').write_text(fsha(out)+'  '+out.name+'\n')
    print(out)
def main():
    ap=argparse.ArgumentParser();sub=ap.add_subparsers(dest='cmd',required=True)
    p=sub.add_parser('prepare');p.add_argument('--run',type=Path,required=True);g=p.add_mutually_exclusive_group(required=True);g.add_argument('--images-dir',type=Path);g.add_argument('--data-zip',type=Path)
    p=sub.add_parser('infer');p.add_argument('--run',type=Path,required=True);p.add_argument('--model-dir',type=Path,required=True);p.add_argument('--gpu-index',type=int,default=0);p.add_argument('--confirm-execute',required=True)
    p=sub.add_parser('evaluate');p.add_argument('--run',type=Path,required=True)
    p=sub.add_parser('export');p.add_argument('--run',type=Path,required=True);p.add_argument('--zip',type=Path,required=True)
    p=sub.add_parser('verify');p.add_argument('--scope',choices=['inference','evaluation'],default='evaluation')
    args=ap.parse_args()
    if args.cmd=='verify':
        print('manifest SHA:',verify_files(args.scope));_,s,n,c,v=load_inputs();print('verified selection/new/cache/U-view refs:',len(s),len(n),len(c),len(v));return
    {'prepare':prepare,'infer':infer,'evaluate':evaluate,'export':export}[args.cmd](args)
if __name__=='__main__':main()
