"""Cross-check the archived panel against the new frozen and relabelled results.
No images, model calls, or individual annotations are inferred by this script."""
from pathlib import Path
import csv, json, math
from collections import Counter
ROOT=Path(__file__).resolve().parent
D=ROOT/'RRG12AB'/'04_Data'
def read(p):
    with p.open(encoding='utf-8-sig',newline='')as f:return list(csv.DictReader(f))
def load(stem):return read(D/(stem+'.csv'))
def sub(z,**kw):return [a for a in z if all(a[k]==v for k,v in kw.items())]
def one(z,**kw):
    a=sub(z,**kw)
    assert len(a)==1,kw
    return a[0]
def count(z,k):return sum(int(a[k])for a in z)
DS=['UAVDT','EVD4UAV']
F='frozen';O='ORIGINAL';S='D1_SCORE_SV';R='M1_RISK_SV'
ST=['positive','negative','unresolved']
names={'D1':'D1','M1':'M1',O:'Original',S:'Score',R:'Risk'}
met=load('metrics')
def row(ds,m,st,scope=F):return one(met,dataset=ds,scope=scope,state=st,policy=m)
def q(ds,m,st,k='PASS',scope=F):return int(row(ds,m,st,scope)[k])
