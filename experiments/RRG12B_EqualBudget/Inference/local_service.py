# Reused RRG-11E5 host helpers. This module has no entry point.
import subprocess,socket,os,signal,time,math
from pathlib import Path
from http import client as http_client
from preflight import need as require
from ledger import canonical
HOST='127.0.0.1'
PORT=8000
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

