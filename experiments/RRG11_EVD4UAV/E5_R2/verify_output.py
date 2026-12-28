"""Original read-only E5 verification, packaged without the old launcher."""
import json,zipfile,hashlib
from pathlib import Path
OK='E5_LOCKED_NO_GT'
MAN='5f1cf164d5418055a3ac2cc8d891937598cb5e907a6dff8e77c030c782c5565e'
def need(v,msg):
    if not v: raise ValueError(msg)
def sha(b):return hashlib.sha256(b).hexdigest()
def digest(p):
    h=hashlib.sha256()
    with p.open('rb') as stream:
        for b in iter(lambda:stream.read(1<<20),b''):h.update(b)
    return h.hexdigest()
def read(p):return json.loads(p.read_bytes())
def verify_result(path,e5):
    need(not path.is_symlink() and Path(str(path)+'.sha256').read_text().split()==[digest(path),path.name],'external result SHA')
    with zipfile.ZipFile(path) as z:
        need(not z.testzip() and len(set(z.namelist()))==len(z.namelist()),'result CRC / duplicate member')
        members=set()
        for line in z.read('RESULT_SHA256SUMS').decode().splitlines():
            h,n=line.split('  ',1)
            need(n not in members and sha(z.read(n))==h,'result manifest '+n)
            members.add(n)
        need(members|{'RESULT_SHA256SUMS'}==set(z.namelist()),'member list')
        lock=json.loads(z.read('PREDICTION_LOCK.json'))
        host=json.loads(z.read('infer_HOST.json'))
        status=json.loads(z.read('RUN_STATUS.json'))
        need(host['status']==lock['status']==OK and host['package_sha256']==MAN and host['inference_authorized'] is True,'no authorized lock')
        need(status['status']=='COMPLETE' and status['resource_release']['stopped'] and status['new_retry_count']==0 and status['actual_attempts']==status['recorded_responses']==1592,'runtime incomplete')
        need(lock['tasks_sha256']==e5.TASKSHA and lock['route_lock_sha256']==e5.LOCKSHA and lock['actual_requests']==lock['unique_union']==1592 and lock['logical_per_arm']==890 and lock['overlap']==188,'E4 lock/budget')
        need(all(lock[k]==0 for k in ('retries','cache','gt_reads','detector_calls','fit_calls','training_calls')),'scope')
        rows={}
        for key,name,n in [('attempts','ATTEMPTS',1592),('responses','RESULTS',1592),('answers','SV_ANSWERS',1592),('actions','ACTIONS_9600',9600)]:
            raw=z.read(name+'.jsonl')
            rows[key]=[json.loads(x) for x in raw.splitlines()]
            need(sha(raw)==lock[key+'_sha256'] and len(rows[key])==n,key+' binding')
        _,routes,tasks=e5.inputs()
        for k in ('attempts','responses','answers'):
            need([x['key'] for x in rows[k]]==[t['key'] for t in tasks],k+' task order')
        answers={}
        for task,x,y,a in zip(tasks,rows['attempts'],rows['responses'],rows['answers']):
            val=e5.t.validate_result(x,y)
            need(a['id']==task['id'] and a['answer']==val['answers']['answer'] and a['valid']==val['valid'],'parsed answer')
            answers[task['id']]=a['answer']
        need(rows['answers'][0]['valid'] and e5.compose(routes,answers)==rows['actions'],'smoke or action replay')
        print(OK,'verified 1592 unique requests and 9600 actions.',path,digest(path))

