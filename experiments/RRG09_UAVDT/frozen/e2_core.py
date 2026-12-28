"""Frozen E2 prompt, parsing and evaluation contract. Standard-library, no I/O to models."""
from __future__ import annotations
import json, hashlib
from collections import Counter
from pathlib import Path

ARMS=('J','S-H','S-V')
ANSWERS=('yes','no','unsure')
COMMON='Two images from the same aerial frame: Image 1 overview and Image 2 zoom. The red circle marks the query area. Use pixels only; partial overlap counts. Do not assess terrain or landing safety. Use unsure if the relevant category cannot be assessed. Return only the required JSON.'
SUFFIX={
'J':'Assess each category independently. Is any person at least partly inside the red circle? Is any vehicle (bicycle, car, van, truck, tricycle, awning-tricycle, bus, motorcycle or other vehicle) at least partly inside the red circle? Return people and vehicle, each yes, no or unsure. Both can be yes.',
'S-H':'Is any person (pedestrian or other person, including a rider if a person is visible) at least partly inside the red circle? Judge only people, not vehicle occupancy. Return answer yes, no or unsure.',
'S-V':'Is any vehicle (bicycle, car, van, truck, tricycle, awning-tricycle, bus, motorcycle or other vehicle) at least partly inside the red circle? Judge only vehicles, not human occupancy. Return answer yes, no or unsure.'
}

def require(cond,msg):
    if not cond: raise ValueError(msg)
def canonical(obj):return json.dumps(obj,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False)
def digest(obj):return hashlib.sha256(canonical(obj).encode()).hexdigest()
def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()
def strict_load(text):
    def pairs(ps):
        d={}
        for k,v in ps:
            require(k not in d,'duplicate key: '+k);d[k]=v
        return d
    def bad(x):raise ValueError('nonfinite JSON '+x)
    return json.loads(text,object_pairs_hook=pairs,parse_constant=bad)
def read_json(p):return strict_load(Path(p).read_text(encoding='utf-8'))
def read_rows(p):return [strict_load(x) for x in Path(p).read_text(encoding='utf-8').splitlines() if x.strip()]
def by_id(rows,key='id'):
    d={r[key]:r for r in rows};require(len(d)==len(rows),'duplicate '+key);return d

def prompt(arm):return COMMON+' '+SUFFIX[arm]
def fields(arm):
    require(arm in (*ARMS,'U'),'unknown arm')
    return ('people','vehicle') if arm=='J' else ('answer',)
def schema(arm):
    f=fields(arm);require(arm in (*ARMS,'U'),'unknown arm')
    return {'type':'object','properties':{k:{'type':'string','enum':list(ANSWERS)} for k in f},'required':list(f),'additionalProperties':False}
def parse(arm,raw,finish):
    f=fields(arm)
    try:
        require(finish=='stop','non_stop_finish');require(isinstance(raw,str),'non-string content')
        d=strict_load(raw);require(type(d) is dict and set(d)==set(f),'schema keys mismatch')
        require(all(type(d[k]) is str and d[k] in ANSWERS for k in f),'invalid enum')
        return {'valid':True,'answers':{k:d[k] for k in f},'reason':'ok'}
    except (ValueError,TypeError,KeyError,RecursionError) as e:
        return {'valid':False,'answers':{k:'invalid' for k in f},'reason':str(e)}
def visual_action(*answers):
    if 'yes' in answers:return 'NONPASS'
    return 'PASS' if answers and all(a=='no' for a in answers) else 'CONFIRM'
def compose(d1,selected,veto,visual):
    require(d1 in ('PASS','CONFIRM','NONPASS'),'invalid D1 action')
    if d1!='PASS' or not selected:return d1
    if veto:return 'NONPASS'
    require(visual in ('PASS','CONFIRM','NONPASS'),'invalid review action')
    return visual

def load_frozen(root):
    root=Path(root)
    for name,h in read_json(root/'FROZEN_INPUTS.json').items():
        require(sha(root/name)==h,'frozen source mismatch '+name)
    replay=by_id(read_rows(root/'classsplit/results/TRAIN_POINT_REPLAY.jsonl'))
    refs=by_id(read_rows(root/'code3_original/reference/TRAIN_REFERENCE.jsonl'))
    hist=by_id(read_rows(root/'reference/E2_R00_CACHE_POINT_AUDIT.jsonl'))
    ids=(root/'classsplit/E2_FROZEN_150_IDS.txt').read_text().splitlines()
    require(len(ids)==len(set(ids))==150,'selected count')
    require(len(refs)==len(replay)==1524 and set(refs)==set(replay),'reference identity')
    require(set(ids)==set(hist)=={k for k,r in refs.items() if r['router_selected']},'selected IDs changed')
    require(len({r['group_id'] for r in refs.values()})==60,'group count')
    for k,r in refs.items():
        x=replay[k]
        require(r['split']=='train' and all(x[f]==r[f] for f in ('label','group_id','fold','image_sha256','router_selected')),'Train alignment '+k)
        require(type(x['person_gt']) is bool and type(x['vehicle_gt']) is bool,'category GT type')
        require(int(x['person_gt'] or x['vehicle_gt'])==r['label'],'GT category union mismatch '+k)
        require(x['d1_pass']==(r['d1_action']=='PASS') and x['v3_pass']==(r['v3_action']=='PASS'),'base action alignment '+k)
        if k in hist:
            a=hist[k];require(all(a[f]==r[f] for f in ('group_id','fold','image_sha256','d1_action','v3_action','p1_detector_veto')),'R00 audit mismatch '+k)
            require(a['d1_action']=='PASS' and a['attempt']['key']==k+'|R00' and a['result']['key']==k+'|R00','R00 key mismatch')
            require(a['result']['attempt_sha']==digest(a['attempt']),'R00 attempt binding')
            require(a['attempt']['image_shas']==a['r00_view_shas'],'R00 image binding')
            parsed=parse('U',a['result']['raw'],a['result']['finish_reason'])
            old=a['result']['parsed'];require(parsed['valid']==old['valid'],'R00 valid mismatch')
            require(visual_action(parsed['answers']['answer'])==old['action'],'R00 replay mismatch')
    require(sum(r['label'] for r in refs.values())==762 and sum(r['d1_action']=='PASS' for r in refs.values())==724,'Train count mismatch')
    require(sum(refs[k]['label'] for k in ids)==13,'selected positive count')
    require(sum(replay[k]['vehicle_gt'] for k in ids)==11 and sum(replay[k]['person_gt'] for k in ids)==4,'selected class count')
    return refs,replay,hist,ids

def rows_for_evaluation(refs,replay,hist,ids,records=None):
    """Full union scope; no labels used to choose requests. records=None is U/veto baseline only."""
    sel=set(ids);out=[]
    if records is not None:require(set(records)=={k+'|'+a for k in ids for a in ARMS},'incomplete E2 outputs')
    for k,r in refs.items():
        x=replay[k];chosen=k in sel;veto=bool(r['p1_detector_veto']) and chosen
        d={'id':k,'group_id':r['group_id'],'fold':r['fold'],'label':r['label'],'person_gt':x['person_gt'],'vehicle_gt':x['vehicle_gt'],'selected':chosen,'detector_veto':veto,'actions':{'D1':r['d1_action'],'QSVR_v3':r['v3_action']},'visual':{}}
        d['actions']['veto_only']=compose(r['d1_action'],chosen,veto,'PASS')
        u='invalid' if not chosen else parse('U',hist[k]['result']['raw'],hist[k]['result']['finish_reason'])['answers']['answer']
        d['visual']['U']={'answer':u} if chosen else None
        d['actions']['U']=compose(r['d1_action'],chosen,veto,visual_action(u))
        if records is not None:
            for m,parts in [('J',('J',)),('S',('S-H','S-V'))]:
                answers=None
                if chosen:
                    if m=='J':
                        z=records[k+'|J'];answers=parse('J',z['raw'],z['finish_reason'])['answers']
                    else:
                        answers={name:parse(a,records[k+'|'+a]['raw'],records[k+'|'+a]['finish_reason'])['answers']['answer'] for name,a in zip(('people','vehicle'),parts)}
                d['visual'][m]=answers
                d['actions'][m]=compose(r['d1_action'],chosen,veto,visual_action(*(answers or {}).values()))
        out.append(d)
    return out

def metrics(rows,m):
    pos=[r for r in rows if r['label']==1];neg=[r for r in rows if r['label']==0]
    miss=sum(r['actions'][m]=='PASS' for r in pos);pass_n=sum(r['actions'][m]=='PASS' for r in neg)
    corrected=[r['id'] for r in pos if r['actions']['D1']=='PASS' and r['actions'][m]!='PASS']
    new=[r['id'] for r in pos if r['actions']['D1']!='PASS' and r['actions'][m]=='PASS']
    loss=[r['id'] for r in neg if r['actions']['D1']=='PASS' and r['actions'][m]!='PASS']
    return {'method':m,'n_positive':len(pos),'n_negative':len(neg),'unsafe_pass':miss,'unsafe_miss_pct':100*miss/len(pos),'negative_pass':pass_n,'negative_auto_pass_pct':100*pass_n/len(neg),'corrected':len(corrected),'negative_loss':len(loss),'negative_loss_pp':100*len(loss)/len(neg),'new_unsafe_pass':len(new),'corrected_ids':corrected,'negative_loss_ids':loss,'new_unsafe_ids':new,'actions':dict(Counter(r['actions'][m] for r in rows))}

def class_metrics(rows,m,category):
    # Only selected queries have class answers. No invented per-class label for U.
    selected=[r for r in rows if r['selected']];field='person_gt' if category=='people' else 'vehicle_gt'
    tab={str(v):{a:0 for a in (*ANSWERS,'invalid')} for v in (False,True)}
    for r in selected:tab[str(r[field])][r['visual'][m][category]]+=1
    p,n=tab['True'],tab['False'];np,nn=sum(p.values()),sum(n.values());total=np+nn
    return {'method':m,'category':category,'positive_n':np,'negative_n':nn,'confusion':tab,'strict_accuracy_pct':100*(p['yes']+n['no'])/total,'positive_yes_recall_pct':100*p['yes']/np if np else None,'negative_no_rate_pct':100*n['no']/nn if nn else None,'unresolved_pct':100*sum(p[a]+n[a] for a in ('unsure','invalid'))/total}

def contribution(rows,m):
    eligible=[r for r in rows if r['selected'] and r['actions']['D1']=='PASS' and r['label']==1 and not r['detector_veto'] and r['actions'][m]!='PASS']
    yes=[r for r in eligible if 'yes' in r['visual'][m].values()]
    vehicles=[r for r in eligible if r['vehicle_gt'] and r['visual'][m].get('vehicle')=='yes']
    people=[r for r in eligible if r['person_gt'] and r['visual'][m].get('people')=='yes']
    return {'method':m,'additional_nonpass_beyond_veto':len(eligible),'valid_yes_corrections':len(yes),'uncertain_or_invalid_corrections':len(eligible)-len(yes),'vehicle_yes_corrections':len(vehicles),'vehicle_yes_groups':sorted({r['group_id'] for r in vehicles}),'vehicle_only_yes_corrections':sum(not r['person_gt'] for r in vehicles),'vehicle_yes_ids':[r['id'] for r in vehicles],'people_yes_corrections':len(people),'people_yes_ids':[r['id'] for r in people],'note':'GT class occupancy agreement only; not box localization proof. Mixed points may appear in both class lists.'}

def gate(metric,c):
    checks={'corrected_ge_10':metric['corrected']>=10,'negative_loss_le_22':metric['negative_loss']<=22,'no_new_unsafe':metric['new_unsafe_pass']==0,'vehicle_yes_ge_2':c['vehicle_yes_corrections']>=2,'vehicle_distinct_groups_ge_2':len(c['vehicle_yes_groups'])>=2,'vehicle_only_ge_1':c['vehicle_only_yes_corrections']>=1}
    return {'method':metric['method'],'checks':checks,'pass':all(checks.values())}

def summarize(rows,complete=True):
    methods=list(rows[0]['actions']);ms={m:metrics(rows,m) for m in methods}
    # Known historical baselines checked, never used to fabricate output.
    expected={'D1':(38,686,0,0),'QSVR_v3':(28,679,10,7),'veto_only':(29,680,9,6),'U':(26,671,12,15)}
    for m,t in expected.items():
        a=ms[m];require(tuple(a[f] for f in ('unsafe_pass','negative_pass','corrected','negative_loss'))==t,'baseline mismatch '+m)
    res={'scope':'TRAIN_ONLY_DEVELOPMENT_150_FROZEN_SELECTION','formal_external_confirmation':False,'metrics':ms}
    res['strata']={m:{s:dict(Counter(r['actions'][m] for r in rows if ('mixed' if r['person_gt'] and r['vehicle_gt'] else 'person_only' if r['person_gt'] else 'vehicle_only' if r['vehicle_gt'] else 'neither')==s)) for s in ('person_only','vehicle_only','mixed','neither')} for m in methods}
    res['selected_visual_only']={m:{str(y):dict(Counter(visual_action(*r['visual'][m].values()) for r in rows if r['selected'] and r['label']==y)) for y in (0,1)} for m in ['U']+(['J','S'] if complete else [])}
    if complete:
        cs={m:contribution(rows,m) for m in ('J','S')};g={m:gate(ms[m],cs[m]) for m in ('J','S')}
        res.update({'class_metrics':[class_metrics(rows,m,c) for m in ('J','S') for c in ('people','vehicle')],'contributions':cs,'gates':g,'candidate':next((m for m in ('J','S') if g[m]['pass']),None)})
        res['status']='E2_TRAIN_GATE_PASSED_CANDIDATE_REVIEW_REQUIRED' if res['candidate'] else 'E2_TRAIN_GATE_FAILED_STOP'
        res['paired_comparisons']={f'{m}_minus_{b}':{'additional_corrected_ids':sorted(set(ms[m]['corrected_ids'])-set(ms[b]['corrected_ids'])),'lost_corrected_ids':sorted(set(ms[b]['corrected_ids'])-set(ms[m]['corrected_ids'])),'additional_negative_loss_ids':sorted(set(ms[m]['negative_loss_ids'])-set(ms[b]['negative_loss_ids'])),'retained_negative_ids':sorted(set(ms[b]['negative_loss_ids'])-set(ms[m]['negative_loss_ids'])),'unsafe_pass_difference':ms[m]['unsafe_pass']-ms[b]['unsafe_pass'],'negative_pass_difference':ms[m]['negative_pass']-ms[b]['negative_pass']} for m in ('J','S') for b in ('D1','QSVR_v3','veto_only','U')}
    else:res['status']='BASELINE_REPLAY_ONLY'
    return res
