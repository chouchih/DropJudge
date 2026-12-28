"""Fixed E5 functions, only versioned startup filenames and disclosed runtime delta."""
import collections
from transport import *
import transport as t
from e5 import inputs, check, check_prepared, package, compose, fence, TASKSHA, LOCKSHA
def infer(args):
    require(args.confirm_execute=='E5_1592' and args.approval_reference.strip(),'explicit owner approval and execution switch required')
    run=args.run.resolve()
    from e5 import prepared_for_run, fence
    fence()
    with exclusive(run):
        for n in ('ATTEMPTS.jsonl','RESULTS.jsonl','R2_RUN_STATUS.json','R2_RUN_CONTRACT.json','R2_INFERENCE_FAILURE.json','R2_MODEL_IDENTITY.json','R2_SERVER_LAUNCH.json'):
            require(not (run/n).exists(),'prior execution or failure; do not re-run '+n)
        sel,new,cache,pp=prepared_for_run(run)
        require(importlib.metadata.version('vllm')=='0.12.0','historical vLLM version required')
        model=args.model_dir.resolve();proc=None;attempts=0;responses=0;valid=0;failed=None;resources={}
        try:
            # Model bytes verified BEFORE any GPU service launch.
            ident=verify_model(model);writej(run/'R2_MODEL_IDENTITY.json',ident)
            before=gpu_check(args.gpu_index);free_port();writej(run/'R2_GPU_BEFORE.json',before)
            cmd=launch_cmd(model)
            env=os.environ.copy();allowed=readj(ROOT/'frozen/UAVDT_ACTUAL_LAUNCH.json')['actual_launch_environment_allowlist'];allowed['CUDA_VISIBLE_DEVICES']=str(args.gpu_index);env.update(allowed)
            for k in ('VLLM_USE_V1','VLLM_ATTENTION_BACKEND','VLLM_USE_MODELSCOPE','HF_ENDPOINT','PYTHONPATH','VLLM_CONFIG_ROOT'):
                require(not env.get(k),'unreviewed environment override '+k)
            writej(run/'R2_RUN_CONTRACT.json',{'package_sha256':fsha(ROOT/'PACKAGE_SHA256SUMS'),'preflight_sha256':fsha(run/'PREFLIGHT.json'),'model_identity_sha256':fsha(run/'R2_MODEL_IDENTITY.json'),'max_new_attempts':CAP,'logical_requests':LOGICAL,'logical_per_arm':890,'two_arm_logical_total':1780,'unique_union':CAP,'e4_tasks_sha256':fsha(ROOT/'inputs/SV_UNION_TASKS.jsonl'),'cache':CACHE,'model':MODEL,'revision':REV,'endpoint':'http://127.0.0.1:8000/v1','historical_sampling':'UAVDT actual command default generation_config auto','actual_launch_command':cmd,'environment_allowlist':allowed,'vllm_version':'0.12.0','path_migration_only':False,'recovery':'E5_R2_CPATH_PY3123','prior_attempts':0})
            contract_sha=digest(readj(run/'R2_RUN_CONTRACT.json'))
            with (run/'R2_SERVER.log').open('x') as log:
                proc=subprocess.Popen(cmd,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                writej(run/'R2_SERVER_LAUNCH.json',{'pid':proc.pid,'actual_launch_command':cmd,'environment_allowlist':allowed,'model_identity_sha256':fsha(run/'R2_MODEL_IDENTITY.json'),'start_unix':time.time(),'task_owned':True})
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
                writej(run/'R2_HEALTH.json',{'status':200,'response':strict_load(body),'server_pid':proc.pid})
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
            failed=repr(e);writej(run/'R2_INFERENCE_FAILURE.json',{'error':failed,'actual_attempts':attempts,'recorded_responses':responses,'automatic_retry':False})
        finally:
            resources=stop_owned(proc)
            try:resources['gpu_after']=cmdout(['nvidia-smi','--query-gpu=index,uuid,memory.total,memory.free,utilization.gpu','--format=csv,noheader,nounits'])
            except Exception as e:resources['gpu_after_error']=str(e)
            writej(run/'R2_RESOURCE_RELEASE.json',resources)
            writej(run/'R2_RUN_STATUS.json',{'status':'COMPLETE' if failed is None and attempts==responses==CAP and resources['stopped'] else 'PARTIAL_OR_BLOCKED','actual_attempts':attempts,'recorded_responses':responses,'schema_valid':valid,'cache_count':CACHE,'logical_planned':LOGICAL,'new_retry_count':0,'other_processes_stopped':False,'error':failed,'resource_release':resources})
        require(failed is None and attempts==responses==CAP and resources['stopped'],'run incomplete; preserve evidence; do not retry')
    print('E5 responses complete. No GT read.')

def finalize(run):
    fr,lock,tasks=inputs()
    status=readj(run/'R2_RUN_STATUS.json')
    check(status['status']=='COMPLETE' and status['actual_attempts']==status['recorded_responses']==CAP and status['new_retry_count']==0 and status['resource_release']['stopped'],'run incomplete')
    c=readj(run/'R2_RUN_CONTRACT.json')
    check(c['e4_tasks_sha256']==TASKSHA and c['package_sha256']==package() and c['preflight_sha256']==fsha(run/'PREFLIGHT.json') and c['model_identity_sha256']==fsha(run/'R2_MODEL_IDENTITY.json') and c['max_new_attempts']==CAP and c['cache']==0,'run chain')
    a=readl(run/'ATTEMPTS.jsonl');b=readl(run/'RESULTS.jsonl');pp=readl(run/'PREPARED_REQUESTS.jsonl');check_prepared(pp,tasks)
    check(len(a)==len(b)==CAP,'attempts/responses')
    answer={};records=[];ch=digest(c)
    for j,(task,x,y,p) in enumerate(zip(tasks,a,b,pp)):
        check(task['key']==x['key']==y['key']==p['key'] and x['rank']==task['rank'] and x['contract_sha']==ch and x['payload_sha']==p['payload_sha'] and x['image_shas']==p['image_shas'],'request ledger binding')
        val=t.validate_result(x,y);check(j or val['valid'],'smoke invalid')
        z=val['answers']['answer'];answer[task['id']]=z;records.append({'id':task['id'],'answer':z,'rank':task['rank'],'key':task['key'],'valid':val['valid']})
    actions=compose(lock,answer)
    writel(run/'SV_ANSWERS.jsonl',records);writel(run/'ACTIONS_9600.jsonl',actions)
    writej(run/'PREDICTION_LOCK.json',dict(status='E5_LOCKED_NO_GT',scope='SUPPLEMENTARY_ONLY',tasks_sha256=TASKSHA,route_lock_sha256=LOCKSHA,actions_sha256=fsha(run/'ACTIONS_9600.jsonl'),responses_sha256=fsha(run/'RESULTS.jsonl'),attempts_sha256=fsha(run/'ATTEMPTS.jsonl'),answers_sha256=fsha(run/'SV_ANSWERS.jsonl'),actual_requests=CAP,logical_per_arm=890,overlap=188,unique_union=CAP,cache=0,retries=0,detector_calls=0,training_calls=0,fit_calls=0,gt_reads=0,answer_counts=dict(collections.Counter(answer.values())),actions={k:dict(collections.Counter(r[k] for r in actions)) for k in ['D1','M1','ORIGINAL_M1_SV','M1_RISK_SV']},custody=fence()))
