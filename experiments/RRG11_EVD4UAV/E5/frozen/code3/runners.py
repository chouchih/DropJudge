"""Explicitly authorized, local-only inference. No inference on import.
A durable attempt without a terminal record blocks resume (unknown server execution).
"""
from __future__ import annotations
import base64, os, time, contextlib
from pathlib import Path
from urllib.parse import urlsplit
from .core import *
from .prepare import load_plan, write_json


def local_url(url):
    u=urlsplit(url)
    if u.scheme!='http' or u.hostname not in ('127.0.0.1','localhost','::1') or u.username or u.password or u.query or u.fragment or u.path.rstrip('/')!='/v1' or u.port is None: raise ValueError('only explicit local http /v1 endpoint permitted')
    return url.rstrip('/')

def approval(run,mode):
    run=Path(run);a=strict_load((run/'OWNER_APPROVAL.json').read_text())
    if a.get('status')!='APPROVED_CODE3_TRAIN_ONLY' or a.get('preflight_sha')!=sha_file(run/'PREFLIGHT.json') or mode not in a.get('allowed_modes',[]) or not a.get('approval_reference') or a.get('revision')!=REVISION or a.get('weights_sha256')!=WEIGHTS_SHA:raise PermissionError('missing or mismatched separate inference approval')
    # Approval is an explicit operator record, not a cryptographic signature. Preserve actual authorizing message separately.
    cap=a.get('max_'+mode+'_total')
    if type(cap) is not int or cap<=0:raise PermissionError('explicit cumulative inference budget required')
    return a

@contextlib.contextmanager
def exclusive(run):
    path=Path(run)/'WRITER.lock';fd=os.open(path,os.O_CREAT|os.O_EXCL|os.O_WRONLY,0o600)
    try:
        os.write(fd,str(os.getpid()).encode());os.close(fd);yield
    finally: path.unlink()

def append(path,row):
    with open(path,'a',encoding='utf-8') as f:
        f.write(canonical(row)+'\n');f.flush();os.fsync(f.fileno())

def get_records(run,mode,expected,*,complete=False):
    run=Path(run); paths=[run/'records'/f'{mode}_{x}.jsonl' for x in ('attempts','results')]; lists=[read_rows(p) if p.exists() else [] for p in paths]
    maps=[]
    for ls in lists:
        m={r['key']:r for r in ls}
        if len(ls)!=len(m) or not set(m)<=expected:raise ValueError('duplicate or unexpected '+mode+' records')
        maps.append(m)
    attempts,results=maps
    if set(attempts)!=set(results):raise RuntimeError('incomplete/unknown prior attempt; no automatic retry; preserve for review')
    for k,v in results.items():
        if v['attempt_sha']!=digest(attempts[k]):raise ValueError('attempt/result mismatch')
        if attempts[k].get('preflight_sha')!=sha_file(run/'PREFLIGHT.json'):raise ValueError('attempt belongs to different plan')
    if complete and set(results)!=expected:raise ValueError('incomplete '+mode+' results')
    return results,paths,attempts

def build_request(item,arm,model,run):
    content=[];keys=view_keys(arm)
    for key in keys:
        v=item['views'][key];data=(Path(run)/'views'/(v['sha256']+'.jpg')).read_bytes()
        if sha_bytes(data)!=v['sha256']:raise ValueError('image payload hash mismatch')
        content.append({'type':'image_url','image_url':{'url':'data:image/jpeg;base64,'+base64.b64encode(data).decode()}})
    content.append({'type':'text','text':prompt(arm)})
    return {'model':model,'messages':[{'role':'user','content':content}],'temperature':0.0,'max_tokens':1024,'response_format':{'type':'json_schema','json_schema':{'name':'code3_'+arm.lower(),'strict':True,'schema':schema(arm)}}}

def vlm_tasks(plan):return {x['id']+'|'+arm:(x,arm) for x in plan for arm in ARMS}
def detector_tasks(plan):return {v['sha256']:v for x in plan for v in x['views'].values()}

def run_vlm(run,base_url,model,launch_record,limit=0):
    import requests
    run=Path(run);base_url=local_url(base_url)
    p,plan,_=load_plan(run,verify_images=True);a=approval(run,'vlm');launch_record=Path(launch_record)
    # Launch record is a provenance assertion to be audited, not a remote attestation.
    launch=strict_load(launch_record.read_text());
    if launch.get('model_revision')!=REVISION or launch.get('served_model_name')!=model or not launch.get('actual_launch_command') or sha_file(launch_record)!=a.get('vlm_launch_record_sha256'):raise ValueError('unverified VLM launch record')
    if limit<0:raise ValueError('negative limit')
    tasks=vlm_tasks(plan); pref=sha_file(run/'PREFLIGHT.json')
    with exclusive(run):
        done,paths,_=get_records(run,'vlm',set(tasks))
        if len(done)>=min(len(tasks),a['max_vlm_total']):return {'completed':len(done),'new_requests':0}
        s=requests.Session();s.trust_env=False
        health=s.get(base_url+'/models',timeout=10,allow_redirects=False);health.raise_for_status()
        if not any(m.get('id')==model for m in health.json().get('data',[])):raise ValueError('served model id not found')
        n=0; cap=min(len(tasks),a['max_vlm_total'])
        for key,(item,arm) in tasks.items():
            if key in done:continue
            if len(done)+n>=cap or (limit and n>=limit):break
            request=build_request(item,arm,model,run)
            attempt={'key':key,'preflight_sha':pref,'payload_sha':digest(request),'image_shas':[item['views'][k]['sha256'] for k in view_keys(arm)],'prompt_sha':digest({'prompt':prompt(arm),'schema':schema(arm)}),'model':model,'revision':REVISION,'launch_record_sha':sha_file(launch_record),'at_unix':time.time()}
            append(paths[0],attempt);t=time.perf_counter()
            resp=s.post(base_url+'/chat/completions',json=request,timeout=180,allow_redirects=False)
            # Any transport/non-200 failure leaves durable unresolved attempt; no retry or hidden fallback.
            if resp.status_code!=200:raise RuntimeError(f'HTTP {resp.status_code}; preserve unresolved attempt')
            body=strict_load(resp.text)
            if body.get('model')!=model:raise ValueError('response model id mismatch')
            choice=body['choices'][0];raw=choice['message'].get('content');finish=choice.get('finish_reason')
            if not isinstance(raw,str): raw=''
            result=parse_answer(arm,raw,item['views'],item['q']) if finish=='stop' else {'valid':False,'action':'CONFIRM','boxes':[],'reason':'non_stop_finish'}
            append(paths[1],{'key':key,'attempt_sha':digest(attempt),'raw':raw,'finish_reason':finish,'response_id':body.get('id'),'usage':body.get('usage'),'latency_s':time.perf_counter()-t,'parsed':result,'http_status':200})
            n+=1
    return {'completed':len(done)+n,'new_requests':n,'planned':len(tasks)}

def run_detector(run,weights,device,limit=0):
    run=Path(run);weights=Path(weights);p,plan,_=load_plan(run,verify_images=True);a=approval(run,'detector')
    if list((run/'records').glob('UNAUTHORIZED_*.json')):raise ValueError('unapproved anomaly; stop')
    if sha_file(weights)!=WEIGHTS_SHA:raise ValueError('wrong YOLO weight bytes')
    if limit<0:raise ValueError('negative limit')
    tasks=detector_tasks(plan);pref=sha_file(run/'PREFLIGHT.json')
    with exclusive(run):
        done,paths,_=get_records(run,'detector',set(tasks))
        for key,rec in done.items():detector_boxes(rec['raw_boxes'],tasks[key],[0,0,1])
        if len(done)>=min(len(tasks),a['max_detector_total']):return {'completed':len(done),'new_images':0}
        os.environ['YOLO_AUTOINSTALL']='false';os.environ['HF_HUB_OFFLINE']='1';os.environ['TRANSFORMERS_OFFLINE']='1'
        from ultralytics import YOLO, __version__ as ultralytics_version
        import torch
        model=YOLO(str(weights));names=model.names
        if set(names)!=set(range(10)):raise ValueError('expected 10-class source head')
        cfg={'imgsz':1280,'conf':0.001,'iou':0.6,'max_det':1000,'half':False,'device':device,'verbose':False,'stream':False,'save':False}
        n=0; cap=min(len(tasks),a['max_detector_total'])
        for key,meta in sorted(tasks.items()):
            if key in done:continue
            if len(done)+n>=cap or (limit and n>=limit):break
            attempt={'key':key,'preflight_sha':pref,'weights_sha256':WEIGHTS_SHA,'config':cfg,'ultralytics':ultralytics_version,'torch':torch.__version__,'class_names':names,'at_unix':time.time()}
            # Convert numeric dictionary keys for canonical JSON.
            attempt['class_names']={str(k):v for k,v in names.items()};append(paths[0],attempt);t=time.perf_counter()
            result=model.predict(source=str(run/'views'/(key+'.jpg')),**cfg)
            if len(result)!=1 or tuple(result[0].orig_shape)!=(meta['size'][1],meta['size'][0]):raise ValueError('detector image shape mismatch')
            b=result[0].boxes;raw=[]
            if b is not None:
                for xy,conf,cls in zip(b.xyxy.tolist(),b.conf.tolist(),b.cls.tolist()):
                    if int(cls)!=cls:raise ValueError('fractional class')
                    raw.append({'xyxy':xy,'confidence':conf,'class_id':int(cls)+1})
            # Preserve raw before geometry validation, including unauthorized anomalies.
            # NaN/Inf stored as repr in exception evidence, never normalized into a valid box.
            try: canonical(raw)
            except ValueError:
                write_json(run/'records'/('UNAUTHORIZED_'+key+'.json'),{'raw_repr':repr(raw),'attempt_sha':digest(attempt)});raise
            append(paths[1],{'key':key,'attempt_sha':digest(attempt),'raw_boxes':raw,'latency_s':time.perf_counter()-t})
            try: detector_boxes(raw,meta,[0,0,1])
            except ValueError:
                write_json(run/'records'/('UNAUTHORIZED_'+key+'.json'),{'raw_boxes':raw,'attempt_sha':digest(attempt)});raise
            n+=1
    return {'completed':len(done)+n,'new_images':n,'planned':len(tasks)}
