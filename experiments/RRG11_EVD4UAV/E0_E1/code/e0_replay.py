"""Reuse prior A3 identity/annotation audit; recompute diagnostic checks, never target performance."""
import argparse,collections,gzip,csv,sys,itertools
from common import *
from e1_sample import load_blind,plan
C=REF/'custodian'
def selected_plan():
    rs,edges=load_blind();return plan(rs,edges)[0]
def pair_screen(panel,hist):
    pairs=[]
    def add(a,b,scope):
        exact=a['file_sha256']==b['file_sha256'] or a['rgb_sha256']==b['rgb_sha256']
        d=(int(a['dhash64'],16)^int(b['dhash64'],16)).bit_count()
        if exact or d<=12:
            pairs.append(dict(pair_id=key('PAIR',scope,a['image_id'],b.get('dataset','EVD'),b['image_id'])[:24],scope=scope,image_a=a['image_id'],group_a=a.get('candidate_group',''),dataset_b=b.get('dataset','EVD'),image_b=b['image_id'],group_b=b.get('candidate_group',''),distance=d,exact=int(exact),flag='EXACT_BLOCK' if exact else 'STRONG_REVIEW' if d<=8 else 'NEAR_REVIEW'))
    for a in panel:
        for b in hist:add(a,b,'KNOWN_HISTORY')
    for a,b in itertools.combinations(panel,2):
        if a['candidate_group']!=b['candidate_group']:add(a,b,'CROSS_CANDIDATE_COMPONENT')
    return pairs
def replay(out):
    verify_reference();r,_=load_blind();by=unique(r,'image_id')
    diag=unique(readcsv(C/'ANNOTATION_CROSS_FORMAT_DIAGNOSTIC.csv'),'image_id')
    join=unique(readcsv(C/'IMAGE_LABEL_ASSET_JOIN.csv'),'image_id')
    require(set(by)==set(diag)==set(join),'audit roster mismatch')
    structures=readcsv(C/'TEXT_LABEL_STRUCTURE.csv');require(len(structures)==18738 and len({(x['image_id'],x['folder']) for x in structures})==18738,'text pair count mismatch')
    ct=collections.Counter(x['status'] for x in diag.values())
    require(ct=={'COUNTS_MATCH_COVERAGE_UNPROVEN':8714,'TXT_XML_COUNT_MISMATCH_REVIEW':655,'NO_TXT_XML_ZERO_COVERAGE_UNPROVEN':675,'NO_TXT_XML_POSITIVE_REVIEW':5},'cross-format counts mismatch')
    hist=readcsv(C/'KNOWN_HISTORY.csv')
    require(collections.Counter(x['dataset'] for x in hist)=={'UAVDT':1000,'STVD':200} and len({(x['dataset'],x['image_id']) for x in hist})==1200,'history roster mismatch')
    require(all(HEX.fullmatch(x['file_sha256']) and HEX.fullmatch(x['rgb_sha256']) and DH.fullmatch(x['dhash64']) for x in hist),'history digest invalid')
    hf={x['file_sha256'] for x in hist};hr={x['rgb_sha256'] for x in hist}
    exact=sum(x['file_sha256'] in hf or x['rgb_sha256'] in hr for x in r);require(exact==0,'historical exact match')
    # full replay of 10,049 x 1,200 dHash pairs against pinned 365 historical records
    hv=[(int(x['dhash64'],16),x['dataset'],x['image_id']) for x in hist];actual=set()
    for x in r:
        v=int(x['dhash64'],16)
        for dh,ds,i in hv:
            d=(v^dh).bit_count()
            if d<=12:actual.add((x['image_id'],ds,i,d))
    with gzip.open(C/'HISTORY_MATCH_FLAGS.csv.gz','rt') as f:
        expected={(x['image_id'],x['history_dataset'],x['history_id'],int(x['dhash_distance'])) for x in csv.DictReader(f)}
    require(actual==expected and len(actual)==365,'history near screen mismatch')
    panel=selected_plan();pairs=pair_screen(panel,hist)
    out.mkdir(parents=True,exist_ok=False)
    fields=['pair_id','scope','image_a','group_a','dataset_b','image_b','group_b','distance','exact','flag']
    writecsv(out/'PAIR_REVIEW_QUEUE.csv',pairs,fields)
    sc=collections.Counter(diag[x['image_id']]['status'] for x in panel)
    # Custodian-only after the panel is irrevocably selected; no labels sent into sampler.
    qs=[dict(image_id=x['image_id'],candidate_group=x['candidate_group'],a3_annotation_status=diag[x['image_id']]['status'],review='PENDING_BLINDED') for x in panel]
    writecsv(out/'CUSTODIAN_ANNOTATION_QUEUE.csv',qs,list(qs[0]))
    dump(out/'SUMMARY.json',dict(status='A3_METADATA_REPLAY_COMPLETE_NOT_ADMITTED',image_ids=len(r),text_label_asset_records=len(structures),annotation_status=dict(ct),history_reference_rows=len(hist),history_pair_comparisons=len(r)*len(hist),historical_exact_images=exact,historical_near_pairs=len(actual),history_complete=False,provisional_panel_annotation_diagnostics=dict(sc),provisional_pair_flags=dict(collections.Counter(x['scope'] for x in pairs)),raw_images_read=0,formal_admitted_groups=0,**zero()))
def main():
    p=argparse.ArgumentParser();p.add_argument('--out',required=True,type=Path);a=p.parse_args();replay(a.out)
if __name__=='__main__':
    try:main()
    except Exception as e:print('BLOCKED:',e,file=sys.stderr);sys.exit(2)
