#!/usr/bin/env python3
"""Audit original detector evidence. No model scoring, no image inference."""
import argparse, json, zipfile, hashlib, csv, io, math
from pathlib import Path
from collections import Counter, defaultdict
from feature_contract import check, sha, unique, shape_boxes, detector, csvout, jout, T, D
SOURCE_SHA='8d4a63288a894a3eab97145b8a6fc969f9f8ee58b39f2c24d4ef9fb62afa9ecb'
WEIGHT='88fc906bfa1fb77f3e027f1ba6914d5b716e230f546ecee2d0a04b6e48d0a304'
CONFIG='7863c812873e82b3dbdcf596ce5473c00078e20efe2153e60ac41bcc22b43f49'
def file_sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()
def stream(z,n):
    with z.open(n) as f:
        for x in f:
            if x.strip(): yield json.loads(x)
def main(source,source_hazy,out):
    check(file_sha(source)==SOURCE_SHA,'source zip SHA mismatch')
    z=zipfile.ZipFile(source)
    check(len(set(z.namelist()))==len(z.namelist()),'duplicate ZIP entries')
    check(z.testzip() is None,'source ZIP CRC')
    print('Historical ZIP CRC OK',flush=True)
    m=unique(list(stream(z,'run/D1_MANIFEST.jsonl')))
    a=unique(list(stream(z,'run/D1_FROZEN_ACTIONS.jsonl')))
    c=unique(list(stream(z,'results/UAVDT_REPLICATION/C0_D1_PREDICTIONS.jsonl')))
    groups=json.loads(z.read('run/SOURCE_GROUP_MAP.json'))
    check(len(m)==24000 and set(m)==set(a)==set(c) and len(groups)==20 and len(set(groups.values()))==20,'roster')
    frames=unique(list(csv.DictReader(io.StringIO(z.read('run/FRAME_MANIFEST.csv').decode('utf-8-sig')))),'frame_id')
    check(len(frames)==1000,'frame roster')
    by=defaultdict(list)
    for k,r in m.items():
        f=frames[r['image_id']]
        check(r['image_sha256']==f['image_file_sha256'] and r['image_rgb_sha256']==f['rgb_sha256'] and (r['image_width'],r['image_height'])==(int(f['width']),int(f['height'])),'frame identity')
        check(r['source_sequence_id']==f['sequence_id'] and r['source_group_id']==f['source_group_id']==groups[f['sequence_id']],'group identity')
        check(r['image_name']==r['image_id']+'.jpg' and r['split']=='external_test_observed_sequences','source identity')
        by[r['image_id']].append(r)
    check(set(by)==set(frames) and all(len(v)==24 and {(r['row'],r['col']) for r in v}=={(i,j) for i in range(4) for j in range(6)} for v in by.values()),'region grid')
    gb0=json.loads(z.read('run/global_export.json'))
    cfgkeys=['classes','conf','coordinates','detector','format','half','imgsz','iou','max_det','resize_long','synthetic','weights_sha256']
    hz=zipfile.ZipFile(source_hazy)
    hl=next(stream(hz,'prior_results/D1_LOCAL_BOXES.jsonl'))
    hg=json.loads(hz.read('prior_results/global_export.json'))
    check(all(gb0.get(k)==hg.get(k) for k in cfgkeys),'global detector settings differ')
    gb=gb0.pop('images'); check(set(gb)=={r['image_name'] for r in m.values()},'global cache roster')
    anomaly={r['image_name'] for r in stream(z,'run/global_anomaly_audit/global_anomaly_images.jsonl')}
    global_boxes={}
    for name,boxes in gb.items():
        g,gz=shape_boxes(boxes);check(gz==0 or name in anomaly,'unrecorded global zero')
        global_boxes[name]=g
    del gb,hg
    lr=stream(z,'run/D1_LOCAL_BOXES.jsonl'); head=next(lr)
    headerkeys=['class_ids','class_semantics','confidence_preserved','contains_ground_truth','coordinate_convention','crop_protocol','detector_config_sha256','detector_input','schema','synthetic','view','view_pixels_hash_encoding','weights_sha256']
    check(all(head[k]==hl[k] for k in headerkeys),'local detector identity mismatch')
    check(head['weights_sha256']==WEIGHT and head['detector_config_sha256']==CONFIG,'frozen detector')
    # All region score records are streamed, memory bounds independent of feature payload.
    frows=stream(z,'results/UAVDT_REPLICATION/D1_FEATURES.jsonl')
    # Cache only concise data, not nested candidate lists.
    fs={}; fk=['image_id','image_sha256','image_rgb_sha256','cx','cy','radius','score_d1','score_global','score_local','crop_padding_ratio','d1_valid','global_anomaly','local_anomaly']
    for row in frows:
        check(row['id'] not in fs,'duplicate historical feature')
        fs[row['id']]={k:row[k] for k in fk}
    check(set(fs)==set(m),'features roster')
    print('Historical 24,000 feature records indexed',flush=True)
    seen=set(); meta=[]; ds=[]; maxerr=0.; validity=Counter(); action=Counter()
    for l in lr:
        k=l['query_id'];check(k in m and k not in seen,'local identity');seen.add(k)
        r=m[k];f=fs[k];ar=a[k];cr=c[k];name=r['image_name']
        check(all(x['image_id']==r['image_id'] and x['image_sha256']==r['image_sha256'] for x in [l,f,cr]),'local cache source mismatch')
        check(f['image_rgb_sha256']==cr['image_rgb_sha256']==r['image_rgb_sha256'],'RGB identity')
        check((l['image_width'],l['image_height'])==(r['image_width'],r['image_height']),'local dims')
        check(l['valid'] is True,'local export invalid')
        x,y,rad=[r[i] for i in ['cx','cy','radius']]; cm=l['crop_metadata']
        check(cm['query']==[x,y,rad]==[f['cx'],f['cy'],f['radius']] and cm['output_size']==[512,512] and cm['view_protocol']=='code2.fixed_4r_512.bilinear_mean_padding.v1','local geometry')
        check(all(abs(u-v)<=1e-9 for u,v in zip(cm['source_window_xyxy'],[x-2*rad,y-2*rad,x+2*rad,y+2*rad])),'source window')
        lb,lz=shape_boxes(l['boxes'],True,cm)
        dv=detector(global_boxes[name],lb,x,y,rad,1-float(cm['observed_pixel_fraction']))
        ga=name in anomaly;la=bool(lz);valid=not (ga or la)
        check(all(q['global_anomaly']==ga and q['local_anomaly']==la for q in [f,ar,cr]),'anomaly mismatch '+k)
        check(f['d1_valid']==cr['d1_valid']==valid,'validity mismatch '+k)
        act='CONFIRM' if not valid else ('PASS' if dv['score_d1']<=T else 'NONPASS')
        check(ar['action']==cr['action']==act,'action mismatch '+k)
        if valid:
            for dk,oldk in [('score_d1','score_d1'),('global_score','score_global'),('local_score','score_local'),('crop_padding_ratio','crop_padding_ratio')]:
                err=abs(dv[dk]-float(f[oldk]));maxerr=max(maxerr,err);check(err<=1e-9,'score mismatch '+k+' '+dk)
            check(abs(dv['score_d1']-float(cr['score_d1']))<=1e-9,'prediction score')
        if act=='PASS':ds.append({'id':k,**dv})
        action[act]+=1;validity[str(valid)]+=1
        meta.append({i:r[i] for i in ['id','image_name','image_id','image_width','image_height','image_sha256','image_rgb_sha256','cx','cy','radius','row','col','source_group_id','source_sequence_id']}|{'d1_action':act})
        if len(seen)%4000==0:print('Recomputed detector evidence',len(seen),'/24000',flush=True)
    check(seen==set(m),'local cache incomplete')
    csvout(out/'manifest.csv',sorted(meta,key=lambda r:r['id']))
    csvout(out/'detector_features_pass_only.csv',sorted(ds,key=lambda r:r['id']))
    # Separate evaluation-only file. No model scores have been computed.
    gt=unique(list(stream(z,'run/GT_EVALUATION_ONLY.jsonl')))
    paired=unique(list(stream(z,'run/PAIRED_UAVDT_PREDICTIONS.jsonl')))
    check(set(gt)==set(paired)==set(m),'evaluation roster')
    labels=[]; totals=Counter(); bas=Counter()
    for k,r in m.items():
        g,p=gt[k],paired[k];lab=g['car_truck_bus']
        check(lab in ['positive','negative','unresolved'] and lab==p['car_truck_bus'] and g['group_id']==p['group_id']==r['source_group_id'] and g['sequence_id']==r['source_sequence_id'],'label mapping')
        check(p['actions']['D1']==a[k]['action'],'paired action')
        totals[lab]+=1
        if a[k]['action']=='PASS':bas[lab]+=1
        labels.append({'id':k,'label':lab,'group':g['group_id'],'historical_U':p['actions']['U'],'historical_S':p['actions']['S'],'historical_U_wide':p['actions']['U-wide']})
    check(totals=={'positive':3273,'negative':14101,'unresolved':6626} and bas['positive']==122 and bas['negative']==10915,'historical counts')
    csvout(out/'labels_evaluation_only.csv',sorted(labels,key=lambda r:r['id']))
    status={'status':'DETECTOR_CACHE_AUDIT_PASS_IMAGE_PREFLIGHT_PENDING','source_zip_sha256':SOURCE_SHA,'source_hazydet_zip_sha256':file_sha(source_hazy),'frames':len(frames),'regions':len(m),'groups':len(groups),'pass_rows':len(ds),'source_actions':dict(action),'label_totals':dict(totals),'baseline_pass_by_label':dict(bas),'validity':dict(validity),'global_anomaly_images':len(anomaly),'max_valid_score_or_padding_error':maxerr,'detector_weights_sha256':WEIGHT,'detector_config_sha256':CONFIG,'source_crc':'PASS','local_header_keys_matched':headerkeys,'global_config_keys_matched':cfgkeys,'local_export_script_sha256':head['export_script_sha256'],'hazy_export_script_sha256':hl['export_script_sha256'],'raw_image_pixels_verified':0,'target_model_predictions':0}
    jout(out/'cache_audit.json',status); print(json.dumps(status,indent=2),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('source',type=Path);p.add_argument('hazy',type=Path);p.add_argument('out',type=Path);v=p.parse_args();main(v.source,v.hazy,v.out)
