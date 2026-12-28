"""Review intake and task identity lock; does not authorize inference or produce GT."""
import argparse,sys,collections,shutil
from common import *
from e0_replay import selected_plan,pair_screen,C
from e1_sample import circles,PANEL_FIELDS,TASK_FIELDS
GATES=('LICENSE_RESEARCH_USE','PUBLISHER_VERSION_NATIVE_NO_PATCH','KNOWN_PROJECT_HISTORY_NONUSE','DETECTOR_TRAINING_EXPOSURE_DOCUMENTED','STRICT_TARGET_TAXONOMY_AND_ANNOTATION_COVERAGE_RULE','BLIND_CUSTODIAN_SEPARATION','SUPPLEMENTARY_ONLY_PROTOCOL_APPROVAL')
FIELDS=['reviewer1','reviewer2','evidence_path','evidence_sha256','decision','notes']
def current_inputs():
    pan=selected_plan();pairs=pair_screen(pan,readcsv(C/'KNOWN_HISTORY.csv'));return pan,pairs
def templates(out):
    out.mkdir(parents=True,exist_ok=False);p,prs=current_inputs()
    blank={k:'' for k in FIELDS};blank['decision']='PENDING'
    writecsv(out/'DATASET_REVIEW.csv',[dict(gate_id=g,**blank) for g in GATES],['gate_id']+FIELDS)
    writecsv(out/'FRAME_REVIEW.csv',[dict(image_id=r['image_id'],**blank) for r in p],['image_id']+FIELDS)
    writecsv(out/'PAIR_REVIEW.csv',[dict(pair_id=r['pair_id'],scope=r['scope'],image_a=r['image_a'],image_b=r['image_b'],**blank) for r in prs],['pair_id','scope','image_a','image_b']+FIELDS)
    # Only additional merges allowed. For reviewed distinct components keep the identity group.
    gs=sorted({r['candidate_group'] for r in p})
    writecsv(out/'COMPONENT_REVIEW.csv',[dict(candidate_group=g,analysis_group=g,**blank) for g in gs],['candidate_group','analysis_group']+FIELDS)
def reviewed(r,allowed,evidence_root):
    require(r['decision'] in allowed,'pending/invalid review decision')
    require(r['reviewer1'].strip() and r['reviewer2'].strip() and r['reviewer1'].strip()!=r['reviewer2'].strip(),'two different blinded reviewers required')
    require(r['notes'].strip() and HEX.fullmatch(r['evidence_sha256']),'evidence/notes missing')
    p=confined(evidence_root,r['evidence_path']);require(p.is_file() and sha(p)==r['evidence_sha256'],'evidence SHA mismatch')
def check_native(native,pan):
    s=load(native/'SUMMARY.json')
    require(s['status']=='SELECTED_NATIVE_BYTES_AND_STRUCTURE_VERIFIED_NOT_ADMITTED' and s['images']==400 and s['gpu_calls']==s['detector_calls']==s['vlm_calls']==0,'native audit incomplete')
    a=unique(readcsv(native/'CUSTODIAN_NATIVE_AUDIT.csv'),'image_id');require(set(a)=={x['image_id'] for x in pan},'native audit coverage')
    for x in pan:
        y=a[x['image_id']];require(y['image_identity']=='VERIFIED' and all(y[k]==x[k] for k in ('file_sha256','rgb_sha256','dhash64','candidate_group')),'native row mismatch')
    return a
def gate(review,native,evidence,out):
    verify_reference();pan,pairs=current_inputs();check_native(native,pan)
    ds=unique(readcsv(review/'DATASET_REVIEW.csv'),'gate_id');require(set(ds)==set(GATES),'dataset review incomplete')
    for r in ds.values():reviewed(r,{'ACCEPT_SUPPLEMENTARY_WITH_DOCUMENTED_LIMITATIONS'},evidence)
    pr=unique(readcsv(review/'PAIR_REVIEW.csv'),'pair_id');require(set(pr)=={x['pair_id'] for x in pairs},'pair review incomplete')
    groups=sorted({x['candidate_group'] for x in pan});group=unique(readcsv(review/'COMPONENT_REVIEW.csv'),'candidate_group')
    require(set(group)==set(groups),'component review incomplete')
    for x in group.values():
        require(x['analysis_group'] in groups,'only merge candidate components, no splitting/new names')
        reviewed(x,{'REVIEWED_CONSERVATIVE_COMPONENT'},evidence)
    # group mapping must already be a single canonical representative, no chains or cycles.
    for g,x in group.items():require(group[x['analysis_group']]['analysis_group']==x['analysis_group'],'analysis mapping not idempotent')
    for x in pairs:
        y=pr[x['pair_id']]
        require(all(y[k]==x[k] for k in ('scope','image_a','image_b')),'pair row changed')
        require(not x['exact'],'exact duplicate blocks, do not replace')
        if x['scope']=='KNOWN_HISTORY':reviewed(y,{'DISTINCT_EVIDENCED'},evidence)
        else:
            reviewed(y,{'DISTINCT_EVIDENCED','MERGE_EVIDENCED'},evidence)
            if y['decision']=='MERGE_EVIDENCED':require(group[x['group_a']]['analysis_group']==group[x['group_b']]['analysis_group'],'merge has not been applied')
    fr=unique(readcsv(review/'FRAME_REVIEW.csv'),'image_id');require(set(fr)=={x['image_id'] for x in pan},'frame coverage review incomplete')
    for r in fr.values():reviewed(r,{'COVERAGE_ADJUDICATED','UNRESOLVED_ONLY'},evidence)
    # No GT here. A separate blinded custodian must create sealed 3-state labels before subsequent inference authorization.
    out.mkdir(parents=True,exist_ok=False);model_rows=[];regions=[]
    for x in pan:
        g=group[x['candidate_group']]['analysis_group'];model_rows.append(dict(**x,analysis_group=g))
        regions.extend(dict(**t,analysis_group=g) for t in circles(x['image_id'],int(x['width']),int(x['height']),x['candidate_group']))
    writecsv(out/'BLIND_FRAME_LOCK.csv',model_rows,PANEL_FIELDS+['analysis_group'])
    writecsv(out/'BLIND_REGION_LOCK.csv',regions,TASK_FIELDS+['analysis_group'])
    # No human review or annotation details in blind files. Preserve checksums for later custody.
    dump(out/'LOCK_STATUS.json',dict(status='SUPPLEMENTARY_TASK_IDENTITY_LOCKED_GT_AND_INFERENCE_NOT_AUTHORIZED',images=400,regions=9600,analysis_components=len({x['analysis_group'] for x in model_rows}),verified_independent_groups=0,review_input_sha256={n:sha(review/n) for n in ('DATASET_REVIEW.csv','FRAME_REVIEW.csv','PAIR_REVIEW.csv','COMPONENT_REVIEW.csv')},native_summary_sha256=sha(native/'SUMMARY.json'),native_audit_sha256=sha(native/'CUSTODIAN_NATIVE_AUDIT.csv'),frame_lock_sha256=sha(out/'BLIND_FRAME_LOCK.csv'),region_lock_sha256=sha(out/'BLIND_REGION_LOCK.csv'),gt_locked=False,**zero()))
def main():
    ap=argparse.ArgumentParser();sub=ap.add_subparsers(dest='cmd',required=True)
    p=sub.add_parser('templates');p.add_argument('--out',type=Path,required=True)
    p=sub.add_parser('lock');p.add_argument('--review',type=Path,required=True);p.add_argument('--native',type=Path,required=True);p.add_argument('--evidence-root',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--research-lead-approved',action='store_true')
    a=ap.parse_args()
    if a.cmd=='templates':templates(a.out)
    else:require(a.research_lead_approved,'separate researcher approval required');gate(a.review,a.native,a.evidence_root,a.out)
if __name__=='__main__':
    try:main()
    except Exception as e:print('BLOCKED:',e,file=sys.stderr);sys.exit(2)
