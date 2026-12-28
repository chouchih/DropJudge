"""Adapted RRG09 transport for the EVD union. No command entry point. See provenance."""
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
CAP=1592;LOGICAL=1592;CACHE=0;FRAMES=400
HOST='127.0.0.1';PORT=8000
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
def verify_image(data,r):
    from PIL import Image
    require(sha(data)==r['file_sha256'],'raw file SHA '+r['image_id'])
    with Image.open(io.BytesIO(data)) as x:
        im=x.convert('RGB');require(im.size==(r['width'],r['height']) and sha(im.tobytes())==r['rgb_sha256'],'RGB/dimensions '+r['image_id']);return im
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
    require(args.confirm_execute=='E5_1592' and args.approval_reference.strip(),'explicit owner approval and execution switch required')
    run=args.run.resolve()
    from e5 import prepared_for_run, fence
    fence()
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
            writej(run/'RUN_CONTRACT.json',{'package_sha256':fsha(ROOT/'PACKAGE_SHA256SUMS'),'preflight_sha256':fsha(run/'PREFLIGHT.json'),'model_identity_sha256':fsha(run/'MODEL_IDENTITY.json'),'max_new_attempts':CAP,'logical_requests':LOGICAL,'logical_per_arm':890,'two_arm_logical_total':1780,'unique_union':CAP,'e4_tasks_sha256':fsha(ROOT/'inputs/SV_UNION_TASKS.jsonl'),'cache':CACHE,'model':MODEL,'revision':REV,'endpoint':'http://127.0.0.1:8000/v1','historical_sampling':'UAVDT actual command default generation_config auto','actual_launch_command':cmd,'environment_allowlist':allowed,'vllm_version':'0.12.0','path_migration_only':True})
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
                    require(digest(req)==a['payload_sha'],'payload drift before HTTP')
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
    print('E5 responses complete. No GT read.')
