"""Isolated E5 venv. Never edits site-packages or downloads software."""
from pathlib import Path
import base64,csv,hashlib,os,shutil,sys,json
from verify_output import need,digest
SITE=Path('lib/python3.12/site-packages')
SOURCE=Path('/root/autodl-tmp/DropJudge_V4_work/e0_admission_20261111_2001/vlm_env')/SITE
PARTS=('numpy','numpy.libs','numpy-2.2.6.dist-info')

def numpy_files(site):
    # Only the wheel itself, no bin scripts, no pyc, no executable .pth files.
    record=site/PARTS[2]/'RECORD'
    need(record.is_file(),'missing existing NumPy 2.2.6 wheel RECORD in '+str(site))
    seen={}
    with record.open(newline='') as f:
        for name,hashval,size in csv.reader(f):
            n=Path(name)
            if not n.parts or n.parts[0] not in PARTS or n.suffix=='.pyc':continue
            need('..' not in n.parts and name not in seen,'unsafe RECORD path')
            p=site/n
            need(p.is_file() and p.resolve().is_relative_to(site.resolve()) and not p.is_symlink(),'invalid wheel member '+name)
            h=digest(p)
            if hashval:
                want='sha256='+base64.urlsafe_b64encode(bytes.fromhex(h)).decode().rstrip('=')
                need(want==hashval and (not size or int(size)==p.stat().st_size),'wheel RECORD mismatch '+name)
            else:need(p==record,'unhashed wheel file '+name)
            seen[name]=h
    need(all(n in seen for n in ('numpy/__init__.py',PARTS[2]+'/METADATA',PARTS[2]+'/RECORD')) and
         any('_multiarray_umath.cpython-312' in n for n in seen) and
         any(n.startswith('numpy.libs/') for n in seen),'not a complete Linux CPython 3.12 wheel')
    need('Version: 2.2.6' in (site/PARTS[2]/'METADATA').read_text().splitlines(),'NumPy metadata')
    return seen

def plan(base):
    site=base/SITE
    need((site/'numpy-2.3.5.dist-info').is_dir() and (site/'vllm').is_dir() and (site/'numba').is_dir(),'E3 site mismatch')
    links={}
    for p in sorted(site.iterdir()):
        if p.name in ('numpy','numpy.libs','__pycache__') or p.name.startswith(('numpy-','~umpy')):continue
        links[p.name]=str(p)
    return links

def build(base,src,env):
    files=numpy_files(src)
    links=plan(base)
    target=env/SITE
    binaries={'python':(base/'bin/python').resolve(),'python3':(base/'bin/python').resolve(),'python3.12':(base/'bin/python').resolve()}
    if not os.path.lexists(env):
        env.mkdir(mode=0o755)
        target.mkdir(parents=True);(env/'bin').mkdir()
        for n,p in binaries.items():(env/'bin'/n).symlink_to(p)
        for n in ('bin/vllm','pyvenv.cfg'):shutil.copyfile(base/n,env/n)
        (env/'bin/vllm').chmod(0o755)
        for n,p in links.items():(target/n).symlink_to(p)
        for n in files:
            q=target/n;q.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(src/n,q)
        for p in env.rglob('*'):
            if not p.is_symlink():
                p.chmod(0o555 if p.is_dir() or p.name=='vllm' else 0o444)
        env.chmod(0o555)
    need(env.resolve()==env and env.stat().st_uid==os.geteuid(),'runtime owner')
    need({x.name for x in target.iterdir()}==set(links)|set(PARTS),'unexpected package in isolated venv')
    for n,p in links.items():need((target/n).is_symlink() and os.readlink(target/n)==p,'dependency changed '+n)
    for n,p in binaries.items():need((env/'bin'/n).resolve()==p,'interpreter changed')
    for n in ('bin/vllm','pyvenv.cfg'):need(digest(env/n)==digest(base/n),'venv metadata')
    for p in env.rglob('*'):
        if not p.is_symlink():
            need(p.stat().st_uid==os.geteuid() and not p.stat().st_mode&0o022,'unsafe runtime file')
        else:need(p.parent==target or p.parent==env/'bin','unexpected link')
    actual={str(p.relative_to(target)) for part in PARTS for p in (target/part).rglob('*') if p.is_file()}
    need(files.keys()==actual and numpy_files(target)==files,'copied NumPy differs')
    return {'wheel_record_sha256':files[PARTS[2]+'/RECORD'],'numpy_files':len(files),
            'copied_bytes':sum((target/n).stat().st_size for n in files),'linked_entries':len(links),
            'numpy_tree_sha256':hashlib.sha256(json.dumps(files,sort_keys=True).encode()).hexdigest(),
            'base_numpy':'2.3.5','inference_numpy':'2.2.6','vllm_cli_sha256':digest(env/'bin/vllm')}
