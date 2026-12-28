#!/usr/bin/env python3
"""E2 runner: only local Code3 VLM endpoint, exact frozen 150 IDs, 450 attempts total."""
from __future__ import annotations
import argparse, csv, json, os, sys, subprocess, time, traceback
from pathlib import Path
from contextlib import contextmanager
from collections import Counter
from e2_core import *

ROOT=Path(__file__).resolve().parent
REVISION='0c351dd01ed87e9c1b53cbc748cba10e6187ff3b'
MODEL='qwen3vl_8b'
CAP=450
CONTRACT_FIELDS=('model_revision','served_model_name','model_path','host','port','base_url','vllm_version','actual_launch_command','actual_launch_environment_allowlist')

def write_json(p,obj):
    p=Path(p);tmp=p.with_name(p.name+'.tmp');tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8');os.replace(tmp,p)
def write_rows(p,rows):Path(p).write_text(''.join(canonical(r)+'\n' for r in rows),encoding='utf-8')
def append(p,r):
    with open(p,'a',encoding='utf-8') as f:f.write(canonical(r)+'\n');f.flush();os.fsync(f.fileno())
@contextmanager
def lock(out):
    p=out/'WRITER.lock';fd=os.open(p,os.O_CREAT|os.O_EXCL|os.O_WRONLY,0o600)
    try:
        os.write(fd,str(os.getpid()).encode());os.close(fd);yield
    finally:p.unlink()

def write_once(p,obj):
    if p.exists():require(read_json(p)==obj,'run contract changed: '+str(p))
    else:write_json(p,obj)

def expected_keys(ids):return {k+'|'+a for k in ids for a in ARMS}

def read_ledger(out,ids,contract_sha=None):
    paths=[out/f'{s}.jsonl' for s in ('ATTEMPTS','RESULTS')]
    a,r=[by_id(read_rows(p),key='key') if p.exists() else {} for p in paths]
    require(set(a)<=expected_keys(ids) and set(r)<=set(a),'unknown task identity')
    require(len(a)<=CAP,'budget exceeded')
    require(set(a)==set(r),'unknown prior attempt: stop; no automatic retry')
    for k,x in r.items():
        require(x['attempt_sha']==digest(a[k]),'attempt-result binding mismatch')
        if contract_sha is not None:require(a[k]['contract_sha']==contract_sha,'attempt contract mismatch')
        require(x['http_status']==200,'previous failed attempt: no automatic resume')
        body=strict_load(x['response_text']);require(body['model']==MODEL and len(body['choices'])==1,'response envelope mismatch')
        c=body['choices'][0];require(c['message'].get('content')==x['raw'] and c.get('finish_reason')==x['finish_reason'] and body.get('usage')==x.get('usage') and body.get('id')==x.get('response_id'),'raw response/result mismatch')
        arm=k.rsplit('|',1)[1];require(x['parsed']==parse(arm,x['raw'],x['finish_reason']),'response parse changed')
    return a,r,paths

def make_request(old,arm):
    """Preserve original R00 image bytes and request settings; change only task prompt/schema."""
    from copy import deepcopy
    req=deepcopy(old);content=req['messages'][0]['content']
    require(req['model']==MODEL and req['temperature']==0.0 and req['max_tokens']==1024,'R00 request contract mismatch')
    require(len(req['messages'])==1 and req['messages'][0]['role']=='user' and [x['type'] for x in content]==['image_url','image_url','text'],'R00 content shape')
    content[-1]={'type':'text','text':prompt(arm)}
    req['response_format']={'type':'json_schema','json_schema':{'name':'classsplit_e2_'+arm.lower().replace('-','_'),'strict':True,'schema':schema(arm)}}
    return req

def check_approval():
    a=read_json(ROOT/'APPROVAL.json')
    require(a['status']=='E2_FULL_INFERENCE_APPROVED' and a['max_attempts']==450 and a['allowed_arms']==list(ARMS) and a['revision']==REVISION and all(a[x]==0 for x in ('new_yolo','training','paid_api')) and bool(a['authorization']),'authorization mismatch')
    return a

def actual_cache(run,out,hist,ids):
    """Reuse already-approved read-only CC reconciliation; no request or rendering."""
    cmd=[sys.executable,str(ROOT/'E2_CPU_CACHE_RECONCILIATION_20261210.py'),'--classsplit-root',str(ROOT/'classsplit'),'--code3-source',str(ROOT/'code3_original'),'--code3-run',str(run),'--summary-out',str(out/'LIVE_CACHE_SUMMARY.json'),'--points-out',str(out/'LIVE_R00_AUDIT.jsonl')]
    p=subprocess.run(cmd,capture_output=True,text=True)
    (out/'CACHE_RECONCILIATION.log').write_text(canonical({'command':cmd,'returncode':p.returncode})+'\n'+p.stdout+'\n'+p.stderr,encoding='utf-8')
    require(p.returncode==0,'historical cache mismatch or unavailable; do not re-infer')
    live=by_id(read_rows(out/'LIVE_R00_AUDIT.jsonl'));require(live==hist,'live historical R00 differs from approved CPU cache')
    require(read_json(out/'LIVE_CACHE_SUMMARY.json')==read_json(ROOT/'reference/E2_CPU_CACHE_RECONCILIATION.json'),'cache summary changed')
    sys.path.insert(0,str(ROOT/'code3_original'))
    from code3.prepare import load_plan
    from code3.runners import build_request
    _,plan,_=load_plan(run,verify_images=False);pm=by_id(plan)
    requests={}
    for k in ids:
        req=build_request(pm[k],'R00',MODEL,run)
        require(digest(req)==hist[k]['attempt']['payload_sha'],'live original request mismatch '+k)
        requests[k]=req
    return requests

def costs(a,r):
    out={}
    for arm in ARMS:
        ak=[k for k in a if k.endswith('|'+arm)];rs=[r[k] for k in ak if k in r and r[k]['http_status']==200]
        d={'logical_requests':150,'actual_attempts':len(ak),'http_200':len(rs),'latency_s_sum':sum(x['latency_s'] for x in rs),'valid_structured':sum(x['parsed']['valid'] for x in rs)}
        for f in ('prompt_tokens','completion_tokens','total_tokens'):
            vals=[(x.get('usage') or {}).get(f) for x in rs];d[f+'_sum']=sum(vals) if vals and all(type(x) is int for x in vals) else None
        vals=[((x.get('usage') or {}).get('prompt_tokens_details') or {}).get('image_tokens') for x in rs]
        d['visual_tokens_sum']=sum(vals) if vals and all(type(v) is int and v>=0 for v in vals) else None
        d['visual_tokens_source']='usage.prompt_tokens_details.image_tokens' if d['visual_tokens_sum'] is not None else 'not separately reported' 
        out[arm]=d
    out['U']={'new_actual_attempts':0,'historical_logical_requests':150,'source':'frozen R00 cache'}
    out['S_combined']={'logical_requests':300,'actual_attempts':out['S-H']['actual_attempts']+out['S-V']['actual_attempts'],'http_200':out['S-H']['http_200']+out['S-V']['http_200'],'latency_s_sum':out['S-H']['latency_s_sum']+out['S-V']['latency_s_sum']}
    out['total_new_attempts']=len(a);return out

def output_eval(out,refs,replay,hist,ids,records=None,attempts=None):
    rows=rows_for_evaluation(refs,replay,hist,ids,records)
    summary=summarize(rows,complete=records is not None)
    if records is not None:
        summary['costs']=costs(attempts,records)
        # Report per-group paired counts; no inference about independent test generalization.
        group=[]
        for gid in sorted({x['group_id'] for x in rows}):
            subset=[x for x in rows if x['group_id']==gid]
            for m in rows[0]['actions']:
                group.append({'group_id':gid,'method':m,'positive_n':sum(x['label']==1 for x in subset),'negative_n':sum(x['label']==0 for x in subset),'unsafe_pass':sum(x['label']==1 and x['actions'][m]=='PASS' for x in subset),'negative_pass':sum(x['label']==0 and x['actions'][m]=='PASS' for x in subset)})
        with open(out/'GROUP_METRICS.csv','w',newline='',encoding='utf-8') as f:w=csv.DictWriter(f,fieldnames=list(group[0]));w.writeheader();w.writerows(group)
        corrections=[]
        for r in rows:
            if not r['selected'] or r['label']!=1:continue
            for m in ('veto_only','QSVR_v3','U','J','S'):
                ans=r['visual'].get(m) or {};acted=r['actions'][m]!='PASS'
                reason='not_corrected' if not acted else 'detector_veto' if r['detector_veto'] else 'historical_P1_nonveto' if m=='QSVR_v3' else 'valid_yes' if 'yes' in ans.values() else 'uncertain_or_invalid'
                corrections.append({'id':r['id'],'group_id':r['group_id'],'method':m,'person_gt':r['person_gt'],'vehicle_gt':r['vehicle_gt'],'detector_veto':r['detector_veto'],'answers':ans,'action':r['actions'][m],'correction_source':reason,'vehicle_yes_nonveto':acted and not r['detector_veto'] and r['vehicle_gt'] and ans.get('vehicle')=='yes'})
        write_rows(out/'CORRECTION_ATTRIBUTION.jsonl',corrections)
        write_json(out/'CLASS_METRICS.json',summary['class_metrics']);write_json(out/'CALL_COSTS.json',summary['costs'])
    write_rows(out/'PAIRED_POINT_PREDICTIONS.jsonl',rows)
    write_json(out/'E2_RESULTS.json',summary)
    fields=['method','n_positive','n_negative','unsafe_pass','unsafe_miss_pct','negative_pass','negative_auto_pass_pct','corrected','negative_loss','negative_loss_pp','new_unsafe_pass']
    with open(out/'JOINT_METRICS.csv','w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');w.writeheader();w.writerows(summary['metrics'].values())
    write_json(out/'E2_STATUS.json',{'status':summary['status'],'candidate':summary.get('candidate'),'formal_external_confirmation':False,'actual_new_attempts':len(attempts or {}),'scope':summary['scope']})
    return summary

def run_inference(run,out,launch_record,refs,replay,hist,ids):
    import requests
    a=check_approval()
    require(not (out/'FAILURE.json').exists(),'previous failure is blocked; do not retry')
    if (out/'E2_STATUS.json').exists() and read_json(out/'E2_STATUS.json')['status'] in ('E2_TRAIN_GATE_PASSED_CANDIDATE_REVIEW_REQUIRED','E2_TRAIN_GATE_FAILED_STOP'):
        raise ValueError('already completed; no new requests')
    # Validate all known files before first request. No GT/detector fields go into requests.
    old_requests=actual_cache(run,out,hist,ids)
    from code3.runners import local_url
    historical=read_json(run/'ACTUAL_VLM_LAUNCH.json');launch=read_json(launch_record)
    require(all(k in historical and k in launch and historical[k]==launch[k] for k in CONTRACT_FIELDS),'current VLM launch differs from historical R00 contract')
    require(launch['model_revision']==REVISION and launch['served_model_name']==MODEL,'VLM launch identity mismatch')
    endpoint=local_url(launch['base_url'])
    contract={'scope':'Train only 150 fixed IDs','approval_sha':sha(ROOT/'APPROVAL.json'),'inputs_manifest_sha':sha(ROOT/'FROZEN_INPUTS.json'),'source_shas':{x:sha(ROOT/x) for x in ('run_e2.py','e2_core.py')},'historical_preflight_sha':sha(run/'PREFLIGHT.json'),'launch_sha':sha(launch_record),'model':MODEL,'revision':REVISION,'endpoint':endpoint,'ids_sha':sha(ROOT/'classsplit/E2_FROZEN_150_IDS.txt'),'prompt_schema':{arm:{'prompt':prompt(arm),'schema':schema(arm)} for arm in ARMS},'max_attempts':CAP}
    write_once(out/'RUN_CONTRACT.json',contract);contract_sha=digest(contract)
    write_once(out/'ACTUAL_VLM_LAUNCH.json',launch)
    attempts,results,paths=read_ledger(out,ids,contract_sha)
    # Also verify completed request payloads if clean intentional continuation is needed.
    for key,row in attempts.items():
        k,arm=key.rsplit('|',1);req=make_request(old_requests[k],arm)
        require(row['payload_sha']==digest(req) and row['image_shas']==hist[k]['r00_view_shas'],'ledger payload mismatch')
    if len(attempts)==CAP:
        return output_eval(out,refs,replay,hist,ids,results,attempts)
    with requests.Session() as s:
        s.trust_env=False
        health=s.get(endpoint+'/models',timeout=10,allow_redirects=False);require(health.status_code==200,'model health check failed')
        require(any(x.get('id')==MODEL for x in health.json().get('data',[])),'model not served')
        write_once(out/'MODEL_HEALTH.json',health.json())
        for k in ids:
            for arm in ARMS:
                key=k+'|'+arm
                if key in attempts:continue
                require(len(attempts)<CAP,'budget exhausted')
                req=make_request(old_requests[k],arm)
                attempt={'key':key,'id':k,'arm':arm,'contract_sha':contract_sha,'payload_sha':digest(req),'image_shas':hist[k]['r00_view_shas'],'prompt_schema_sha':digest(contract['prompt_schema'][arm]),'model':MODEL,'revision':REVISION,'at_unix':time.time()}
                append(paths[0],attempt);attempts[key]=attempt # budget consumed before HTTP
                t=time.perf_counter()
                response=s.post(endpoint+'/chat/completions',json=req,timeout=180,allow_redirects=False)
                result={'key':key,'attempt_sha':digest(attempt),'http_status':response.status_code,'latency_s':time.perf_counter()-t,'response_text':response.text}
                if response.status_code!=200:
                    append(paths[1],result);raise RuntimeError('non-200; no retry: '+str(response.status_code))
                body=strict_load(response.text)
                require(body['model']==MODEL and len(body['choices'])==1,'unexpected response envelope')
                choice=body['choices'][0];raw=choice['message'].get('content');finish=choice.get('finish_reason')
                result.update({'raw':raw,'finish_reason':finish,'response_id':body.get('id'),'usage':body.get('usage'),'parsed':parse(arm,raw,finish)})
                append(paths[1],result);results[key]=result
                # First case is the original in-budget smoke. Legal unsure is NOT a failure.
                if k==ids[0] and not result['parsed']['valid']:raise RuntimeError('initial smoke format invalid; no retry')
                if len(attempts)%25==0 or len(attempts)==CAP:print(f'E2 attempts={len(attempts)}/{CAP}',flush=True)
    require(len(attempts)==len(results)==CAP and set(results)==expected_keys(ids),'incomplete result set')
    return output_eval(out,refs,replay,hist,ids,results,attempts)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('mode',choices=('baseline','run','evaluate'));p.add_argument('--out',type=Path,required=True);p.add_argument('--code3-run',type=Path);p.add_argument('--launch-record',type=Path);args=p.parse_args()
    out=args.out.resolve();require(not out.is_relative_to(ROOT),'output must be separate from frozen source')
    if args.code3_run:require(not out.is_relative_to(args.code3_run.resolve()) and not args.code3_run.resolve().is_relative_to(out),'output must not overwrite or contain historical run')
    out.mkdir(parents=True,exist_ok=True)
    with lock(out):
        try:
            refs,replay,hist,ids=load_frozen(ROOT)
            if args.mode=='baseline':
                require(not any((out/x).exists() for x in ('ATTEMPTS.jsonl','RUN_CONTRACT.json','FAILURE.json')),'baseline must use separate output')
                s=output_eval(out,refs,replay,hist,ids)
            elif args.mode=='run':
                require(args.code3_run is not None and args.launch_record is not None,'actual historical run and actual current launch record required')
                s=run_inference(args.code3_run.resolve(),out,args.launch_record.resolve(),refs,replay,hist,ids)
            else:
                require(not (out/'FAILURE.json').exists(),'blocked run cannot evaluate as complete')
                require((out/'RUN_CONTRACT.json').exists(),'missing run contract')
                a,r,_=read_ledger(out,ids,digest(read_json(out/'RUN_CONTRACT.json')))
                require(set(r)==expected_keys(ids) and len(a)==CAP,'incomplete; no formal gate')
                s=output_eval(out,refs,replay,hist,ids,r,a)
            print(json.dumps({'status':s['status'],'candidate':s.get('candidate')},ensure_ascii=False));return 0
        except Exception as exc:
            # Never erase attempt evidence. Failed evaluate cannot create a valid success status.
            if not (out/'FAILURE.json').exists():write_json(out/'FAILURE.json',{'error':str(exc),'mode':args.mode,'traceback':traceback.format_exc(),'at_unix':time.time()})
            write_json(out/'E2_STATUS.json',{'status':'E2_BLOCKED_NO_AUTOMATIC_RETRY','mode':args.mode,'error':str(exc),'attempt_ledger_lines':len((out/'ATTEMPTS.jsonl').read_text().splitlines()) if (out/'ATTEMPTS.jsonl').exists() else 0})
            print(str(exc),file=sys.stderr);return 2
if __name__=='__main__':raise SystemExit(main())
