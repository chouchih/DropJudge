"""Optional, only existing 17 volumes; copy selected images + original labels by exact member hash.
Never edits volumes, never downloads. Uses A3's read-only libarchive adapter.
"""
import argparse,sys
from common import *
from e0_native import selected_members,C
def stage(volume_dir,out):
    from vol7z_reference import Archive,validate
    verify_reference();vol=readcsv(C/'VOLUME_SHA256.csv')
    paths=[Path(volume_dir)/r['name'] for r in vol]
    require(len(paths)==17 and len(set(paths))==17,'volume roster')
    for p,r in zip(paths,vol):
        require(p.is_file() and p.stat().st_size==int(r['size']) and sha(p)==r['sha256'],'volume identity mismatch '+p.name)
    info=validate(paths);require(info['total_bytes']==8408158569,'outer size mismatch')
    wanted=selected_members();out.mkdir(parents=True,exist_ok=False);seen=set()
    with Archive(paths,32,info['total_bytes']-130) as arc:
        for e in arc:
            n=e['name']
            if n not in wanted:arc.skip();continue
            require(n not in seen and e['type']==0o100000 and not e['link'] and e['encrypted']==0,'member identity/type')
            require(e['size']==int(wanted[n]['size']) and e['size']<=64*1024*1024,'member size mismatch')
            dest=confined(out,n);dest.parent.mkdir(parents=True,exist_ok=True);hh=hashlib.sha256();size=0
            with dest.open('xb') as f:
                for b in arc.contents():f.write(b);hh.update(b);size+=len(b)
            require(size==e['size'] and hh.hexdigest()==wanted[n]['sha256'],'member SHA mismatch')
            seen.add(n)
    require(seen==set(wanted),'missing selected archive members')
    dump(out/'STAGE_RECEIPT.json',dict(status='SELECTED_ORIGINALS_STAGED',volume_count=17,selected_members=len(seen),**zero()))
def main():
    p=argparse.ArgumentParser();p.add_argument('--volumes',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();stage(a.volumes,a.out)
if __name__=='__main__':
    try:main()
    except Exception as e:print('BLOCKED:',e,file=sys.stderr);sys.exit(2)
