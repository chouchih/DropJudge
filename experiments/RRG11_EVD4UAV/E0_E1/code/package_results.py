"""Bundle explicitly named audit outputs only; excludes raw image/annotation/model data."""
import argparse,zipfile,sys
from common import *
def main():
    p=argparse.ArgumentParser()
    for n in ['plan','replay','native','review','lock']:p.add_argument('--'+n,type=Path)
    p.add_argument('--log',type=Path,action='append',default=[]);p.add_argument('--out',required=True,type=Path);a=p.parse_args()
    allow={
        'plan':{'PROVISIONAL_PANEL.csv','PROVISIONAL_REGIONS.csv','GROUP_ALLOCATION.csv','PLAN_STATUS.json'},
        'replay':{'CUSTODIAN_ANNOTATION_QUEUE.csv','PAIR_REVIEW_QUEUE.csv','SUMMARY.json'},
        'native':{'CUSTODIAN_NATIVE_AUDIT.csv','SUMMARY.json'},
        'review':{'DATASET_REVIEW.csv','FRAME_REVIEW.csv','PAIR_REVIEW.csv','COMPONENT_REVIEW.csv'},
        'lock':{'BLIND_FRAME_LOCK.csv','BLIND_REGION_LOCK.csv','LOCK_STATUS.json'}}
    items={}
    for k,names in allow.items():
        root=getattr(a,k)
        if root:
            for n in sorted(names):
                f=confined(root,n)
                if f.is_file():items[k+'/'+n]=f
    for i,f in enumerate(a.log):
        require(f.is_file() and f.suffix in ('.log','.txt'),'explicit text log required');items[f'logs/{i:02d}_{f.name}']=f
    require(items,'no audit files');a.out.parent.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(a.out,'x',compression=zipfile.ZIP_DEFLATED) as z:
        for n,f in items.items():z.write(f,n)
        z.writestr('MANIFEST.sha256',''.join(f'{sha(f)}  {n}\n' for n,f in sorted(items.items())))
    with zipfile.ZipFile(a.out) as z:require(z.testzip() is None,'ZIP CRC failure')
    with Path(str(a.out)+'.sha256').open('x') as f:f.write(f'{sha(a.out)}  {a.out.name}\n')
if __name__=='__main__':
    try:main()
    except Exception as e:print('BLOCKED:',e,file=sys.stderr);sys.exit(2)
