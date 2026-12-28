"""Future CPU-only interface for frozen prediction features. No detector or VLM."""
from verify import *
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'history'))
from route_eval import lock_routes,sv_action
def three(rows,n):
    lock=lock_routes(rows,n)
    k=lock['K'];s={r['id']:r['score_d1'] for r in rows if lock['M1'][r['id']]=='PASS'}
    score=sorted(s,key=lambda i:(-s[i],i))[:k]
    sets=dict(Original=set(lock['old']),Risk=set(lock['new']),Score=set(score))
    need(all(len(a)==k and a<=s.keys() for a in sets.values()),'budget')
    lock['score_order']=score;lock['union']=sorted(set.union(*sets.values()))
    need(len(lock['union'])<=3*k,'union')
    return lock,sets
def main(features,panel,out):
    want=json.loads((ROOT/'inputs/PANEL_LOCK.json').read_text())
    need(digest(panel/'QUERIES.csv')==want['queries'] and digest(panel/'FRAMES.csv')==want['frames'],'wrong panel')
    roster={a['id']:a['image_id'] for a in read(panel/'QUERIES.csv')}
    rows=[json.loads(l) for l in features.read_text().splitlines()]
    need({r['id']:r['image_id'] for r in rows}==roster,'identity')
    lock,sets=three(rows,len(roster));out.mkdir()
    save(out/'ROUTE_LOCK.json',dict(**lock,inputs=digest(features),queries=want['queries']))
    dump(out/'tasks.csv',[dict(id=i,**{k:int(i in a) for k,a in sets.items()}) for i in lock['union']])
    (out/'MANIFEST.sha256').write_text(manifest(out))
if __name__=='__main__':main(*map(Path,sys.argv[1:]))
