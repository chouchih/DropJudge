"""Freeze a CLEANED PUBLISHER REFERENCE, not verified GT. CPU only.
Never issue formal labels, approvals, model calls or a task lock.
"""
from pathlib import Path
import argparse,csv,hashlib,json,collections,math
PANEL_SHA='70302903009caf8242f9054777e68dfdcdba0a1e86a4e39ff46cc2fbfa0ac826'
REGIONS_SHA='5dd4520b89aa07d08db3ebf9dbb5bfd2733069531270e02d7957f13276fbf03a'
OK_FLAG='STRUCTURE_ONLY_COVERAGE_UNPROVEN'
P,N,U='POSITIVE_CANDIDATE','NEGATIVE_CANDIDATE','UNRESOLVED'
NIGHT='EVD_COMP_DJI_0395'
MERGE_FROM,MERGE_TO='EVD_COMP_DJI_0444','EVD_COMP_DJI_0436'
def sha(p):
    with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):
    with open(p,encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def write(p,rs,fields=None):
    with open(p,'w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields or list(rs[0]));w.writeheader();w.writerows(rs)
def unique(rs,k):
    d={x[k]:x for x in rs}
    if len(d)!=len(rs):raise ValueError('duplicate '+k)
    return d
def decide(q,f,exception):
    # The no-contact rule below is a publication-annotation assumption only.
    # A structural, coverage or visibility warning never creates a negative.
    reasons=[]
    cat=q['candidate']
    if cat=='EMPTY_BOTH':reasons.append('DUAL_EMPTY_COVERAGE_UNKNOWN')
    if int(q['geometry_difference']):reasons.append('GEOMETRY_OR_UNKNOWN_CLASS_DIFF')
    if cat=='CENTER_UNSUPPORTED':reasons.append('CENTER_NOT_JOINTLY_SUPPORTED')
    if cat=='PARTIAL_OR_UNKNOWN':reasons.append('PARTIAL_OR_UNKNOWN_INTERSECTION')
    if cat=='NO_ANNOTATION_CONTACT':
        if f['flags']!=OK_FLAG:reasons.append('STRUCTURAL_WARNING_COVERAGE_UNKNOWN')
        if q['component']==NIGHT:reasons.append('NIGHT_DUSK_COVERAGE_UNKNOWN')
    if exception:reasons.append('VISUAL_'+exception['observation_code'])
    if reasons:return U,'|'.join(reasons)
    if cat=='CENTER_SUPPORTED':
        return P,'XML_LITERAL_TARGET_AND_HBB_CENTER_OVERLAP_IOU_GE_0_5_UNVERIFIED_CLASS'
    if cat=='NO_ANNOTATION_CONTACT':
        return N,'BOTH_FORMATS_NO_CONTACT_PUBLISHER_COVERAGE_ASSUMPTION_UNVERIFIED'
    raise ValueError('unhandled geometry '+cat)
def build(root,out):
    ref=root/'reference';rev=root/'review';out.mkdir(parents=True,exist_ok=True)
    if sha(ref/'PROVISIONAL_PANEL.csv')!=PANEL_SHA or sha(ref/'PROVISIONAL_REGIONS.csv')!=REGIONS_SHA:
        raise ValueError('frozen roster hash mismatch')
    panel=read(ref/'PROVISIONAL_PANEL.csv');pby=unique(panel,'image_id')
    roster=read(ref/'PROVISIONAL_REGIONS.csv');rby=unique(roster,'id')
    geo=read(ref/'GEOMETRY_9600.csv');gby=unique(geo,'region_id')
    native=unique(read(ref/'CUSTODIAN_NATIVE_AUDIT.csv'),'image_id')
    info=unique(read(ref/'FRAME_INFO.csv'),'image_id')
    exceptions=unique(read(rev/'VISUAL_EXCEPTIONS.csv'),'region_id')
    assert len(pby)==400 and len(rby)==9600 and set(rby)==set(gby)
    assert set(native)==set(pby)==set(info) and set(exceptions)<=set(rby)
    assert all(n==24 for n in collections.Counter(r['image_id'] for r in roster).values())
    assert sum(int(f['both_empty']) for f in info.values())==31
    assert sum(f['flags']!=OK_FLAG for f in native.values())==52
    assert sum(int(q['geometry_difference']) for q in geo)==154
    rr=[];review=[]
    for r in roster:
        q=gby[r['id']];k=r['image_id'];f=native[k];i=info[k];e=exceptions.get(r['id'])
        assert q['image_id']==k and q['component']==pby[k]['candidate_group']==r['candidate_group']
        assert all(float(q[j])==float(r[j]) for j in ('row','col','cx','cy','radius'))
        assert f['image_identity']=='VERIFIED' and f['file_sha256']==pby[k]['file_sha256']
        st,reason=decide(q,f,e)
        fields=dict(q)
        fields.update(analysis_component=MERGE_TO if q['component']==MERGE_FROM else q['component'],
                      native_structure_flag=f['flags'],reference_state=st,reference_reason=reason,
                      geometry_visually_screened=int(q['geometry_difference']),
                      whole_frame_overview_screened=int(int(i['image_index'])<32 or int(i['both_empty']) or q['component']==NIGHT),
                      visual_exception=e['observation_code'] if e else '',
                      formal_GT='NOT_ADJUDICATED',coverage_certification='NOT_CERTIFIED',
                      use_scope='AI_ASSISTED_PUBLISHER_REFERENCE_ONLY')
        rr.append(fields)
        if st==U:review.append(fields)
    assert len(rr)==9600 and all(q['formal_GT']=='NOT_ADJUDICATED' for q in rr)
    assert all(q['reference_state']==U for q in rr if int(q['geometry_difference']) or q['candidate']=='EMPTY_BOTH')
    write(out/'CLEANED_REFERENCE_9600.csv',rr)
    write(out/'UNRESOLVED_REGIONS.csv',review)
    fs=[];gs=[]
    for k in pby:
        a=[r for r in rr if r['image_id']==k];c=collections.Counter(r['reference_state'] for r in a)
        fs.append(dict(image_id=k,original_component=pby[k]['candidate_group'],
                       analysis_component=a[0]['analysis_component'],retained=1,regions=24,
                       positive_candidate=c[P],negative_candidate=c[N],unresolved=c[U],
                       original_structure_flag=native[k]['flags'],whole_frame_overview_screened=a[0]['whole_frame_overview_screened'],
                       coverage_certification='NOT_CERTIFIED',source_admission='NOT_ADMITTED'))
    write(out/'FRAME_CLEANING_400.csv',fs)
    for k in sorted({r['analysis_component'] for r in rr}):
        a=[r for r in rr if r['analysis_component']==k];c=collections.Counter(r['reference_state'] for r in a)
        gs.append(dict(analysis_component=k,images=len({r['image_id'] for r in a}),regions=len(a),
                       positive_candidate=c[P],negative_candidate=c[N],unresolved=c[U],confirmed_independent=0))
    write(out/'COMPONENT_REFERENCE_COUNTS.csv',gs)
    lead=[dict(region_id=q['region_id'],image_id=q['image_id'],reference_state=U,reason=q['reference_reason'],
               reviewer='AI_RESEARCH_SCREEN_NOT_HUMAN_ADJUDICATION',evidence_page=f'evidence/geometry/page_{j//10+1:02d}.jpg')
          for j,q in enumerate([x for x in rr if int(x['geometry_difference'])])]
    write(out/'GEOMETRY_REVIEW_154.csv',lead)
    summary=dict(status='CLEANED_REFERENCE_FROZEN_NOT_FORMAL_GT',images=400,regions=9600,deleted_images=0,
                 deleted_regions=0,geometry_candidate_counts=dict(collections.Counter(q['candidate'] for q in rr)),
                 cleaned_counts=dict(collections.Counter(q['reference_state'] for q in rr)),
                 unresolved_reason_counts_nonexclusive=dict(collections.Counter(s for q in review for s in q['reference_reason'].split('|'))),
                 visual_exceptions=len(exceptions),new_explicit_visual_uncertainty_outside_geometry_diff=sum(not int(gby[k]['geometry_difference']) and gby[k]['candidate']!='EMPTY_BOTH' for k in exceptions),
                 geometry_review_regions=154,geometry_review_frames=len({q['image_id'] for q in rr if int(q['geometry_difference'])}),
                 dual_empty_frames=31,structure_warning_frames=52,night_dusk_screen_frames=28,whole_frame_overview_union=sum(r['whole_frame_overview_screened'] for r in fs),
                 original_components=14,descriptive_analysis_components=len(gs),merged_component_frames=sum(r['images'] for r in gs if r['analysis_component']==MERGE_TO),
                 formal_GT_rows=0,verified_coverage_frames=0,confirmed_independent_groups=0,
                 human_signatures_created=0,task_lock_created=False,inference_authorized=False,
                 detector_calls=0,vlm_calls=0,gpu_calls=0,fit_calls=0,training_calls=0,hazydet_test_reads=0,
                 panel_sha256=PANEL_SHA,region_roster_sha256=REGIONS_SHA,
                 cleaned_reference_sha256=sha(out/'CLEANED_REFERENCE_9600.csv'))
    assert sum(summary['cleaned_counts'].values())==9600
    (out/'SUMMARY.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    return summary
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,required=True);ap.add_argument('--out',type=Path,required=True)
    a=ap.parse_args();print(json.dumps(build(a.root,a.out),ensure_ascii=False,indent=2))
