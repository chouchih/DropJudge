"""Optional cross-check with the original archives. Never executes archived code."""
import sys,os
from pathlib import Path as P
sys.path.insert(0,str(P(__file__).resolve().parent))
import contrast12 as c
ROOT=P(__file__).resolve().parents[1]
D=ROOT/'inputs'
def rebuild(out,folders):
    c.verify(D/'render_audit')
    locks=c.locked(D/'locked')
    out=c.new(out)
    for ds in c.DS:
        v,order=locks[ds]
        need=c.need
        scores=c.pool(folders,ds)
        need({i:float(r['score_d1']) for i,r in v.items()}==scores,'CPU pool')
        rr,o,risk=c.evd(folders,v)[:3] if ds==c.E else c.uav(folders,v)
        h=c.cache(folders,ds,rr,o,risk,v,D/'render_audit')
        matched=c.read(D/(ds+'_matched_SV.csv'))
        need(matched==[h[t['id']] for t in order if t['id'] in h],'historical answer mismatch')
        c.table(out/(ds+'_panel.csv'),[dict(id=i,**{k:r[k] for k in ('image_id','group','state',*c.ARMS)},original_sel=int(i in o),risk_sel=int(i in risk)) for i,r in sorted(rr.items())])
        c.table(out/(ds+'_historical_union.csv'),[h[i] for i in sorted(h)])
        print(ds,len(rr),len(o),len(risk),len(h),len(matched),flush=True)
    c.manifest(out)
if __name__=='__main__':
    os.umask(0o077)
    if len(sys.argv)<3:raise SystemExit('python3 -I -B legacy/rebuild.py NEW_OUTPUT ARCHIVE_DIR [ARCHIVE_DIR...]')
    dest=P(sys.argv[1]);rebuild(dest,[P(k) for k in sys.argv[2:]])
    if (ROOT/'history/MANIFEST.sha256').exists() and dest.resolve()!=(ROOT/'history').resolve():
        c.need((ROOT/'history/MANIFEST.sha256').read_bytes()==(dest/'MANIFEST.sha256').read_bytes(),'archive outputs differ')
        print('All four derived inputs reproduced.')
