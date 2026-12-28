"""Offline CPU-only replay. No inference or training."""
import sys,os
from pathlib import Path
os.environ['CUDA_VISIBLE_DEVICES']=''
sys.path.insert(0,str(Path(__file__).resolve().parent/'code'))
from scan import *
from clean import clean
from gaps import holes
from study import review,mark,inspectpairs
from recheck import verify_views
from visual import cases
from inspect_more import more
from source import audit
from verify import verify
def run(root,dest):
 base=Path(dest);base.mkdir(parents=True,exist_ok=False);o=base/'output';e=base/'evidence';o.mkdir();e.mkdir()
 f=inputs(root);scan(f,o);audit(o);review(f,o,e);inspectpairs(f,e)
 rr=read(o/'change_review.csv')
 for i in range(0,len(rr),60):mark(f,rr[i:i+60],e/f'marked{i//60}.jpg')
 cases(f,e);more(f,e,o);verify_views(f,e);holes(f,o,e)
 summary=clean(f,o);(o/'summary.json').write_text(json.dumps(summary,indent=2))
 verify(o);print(summary)
if __name__=='__main__':run(*sys.argv[1:])
