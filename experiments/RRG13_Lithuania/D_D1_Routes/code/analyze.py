"""Raw boxes to no-label routes. D1 score cross-check mirrors historical E4."""
from common import *
from feature_contract import shape_boxes, detector, T
import routes
RF=('margin','presence_disagreement','class_disagreement','low_conf_evidence','min_box_area_ratio_4r_sq','boundary_gap_norm','crop_padding_ratio','quality')
def docs(path):
    with path.open() as f:
        for line in f:yield json.loads(line)
def compute(work,panel,out,rows):
    run=work/'run';r=work/'results'/PANEL
    global_doc=load(run/'global.json')
    need(global_doc['weights_sha256']==ID['weight_sha'] and global_doc['synthetic'] is False and global_doc['coordinates']=='original image pixels, top-left xywh','global identity')
    glob={}
    for key,b in global_doc['images'].items():
        glob[key],nz=shape_boxes(b);need(nz==0,'unfiltered global')
    an={x['image_name'] for x in docs(run/'global_audit/global_anomaly_images.jsonl')}
    local=docs(run/'local.jsonl');head=next(local)
    need(head['contains_ground_truth'] is False and head['synthetic'] is False and head['source_export_sha256']==digest(run/'global.json'),'local binding')
    need(head['class_ids']==list(range(1,11)) and head['crop_protocol']=='code2_fixed_4r_512_raw' and head['batch_scheduling']['batch_size']==16,'crop config')
    cache=[];s0=set()
    for q,l,f,p,v in zip(rows,local,docs(r/'D1_FEATURES.jsonl'),docs(r/'C0_D1_PREDICTIONS.jsonl'),docs(r/'ROUTER_SELECTION.jsonl'),strict=True):
        i=q['id'];x,y,rad=q['cx'],q['cy'],q['radius'];cm=l['crop_metadata']
        need(i==l['query_id']==f['id']==p['id']==v['id'],'roster')
        need(all(a['image_id']==q['image_id'] and a['image_sha256']==q['image_sha256'] for a in (l,f,p)) and p['image_rgb_sha256']==q['image_rgb_sha256']==f['image_rgb_sha256'],'identity')
        need(l['valid'] and cm['query']==[x,y,rad] and cm['output_size']==[512,512] and cm['view_protocol']=='code2.fixed_4r_512.bilinear_mean_padding.v1','crop')
        need(all(abs(a-b)<1e-9 for a,b in zip(cm['source_window_xyxy'],[x-2*rad,y-2*rad,x+2*rad,y+2*rad],strict=True)),'window')
        lb,z=shape_boxes(l['boxes'],True,cm);ga=q['image_name'] in an;valid=not (z or ga)
        need(all(a['global_anomaly']==ga and a['local_anomaly']==bool(z) for a in (p,f,v)) and p['d1_valid']==valid==f['d1_valid'],'anomaly')
        d=detector(glob[q['image_name']],lb,x,y,rad,1-float(cm['observed_pixel_fraction']))
        score=d['score_d1'] if valid else None
        action='CONFIRM' if not valid else 'PASS' if score<=T else 'NONPASS'
        need(action==p['action'] and (not valid or score==p['score_d1']==f['score_d1']),'score drift '+i)
        if valid:
            need(all(abs(d[dk]-f[fk])<=1e-9 for dk,fk in [('global_score','score_global'),('local_score','score_local'),('crop_padding_ratio','crop_padding_ratio')]),'feature drift')
        rf=None
        if action=='PASS':
            rf={k:f[k] for k in RF};rf['quality']={'quality_flags':rf['quality']['quality_flags']}
        if v['router_selected']:s0.add(i)
        cache.append(dict(id=i,image_id=q['image_id'],d1_action=action,d1_valid=valid,score_d1=score,detector_features=d if rf else None,router_features=rf))
    need(s0==set((r/'C2_SELECTED_IDS.txt').read_text().splitlines()),'S0')
    gs={}
    for f in read(panel/'FRAMES.csv'):
        b=(panel/'images'/f['image_name']).read_bytes()
        need(hashlib.sha256(b).hexdigest()==f['file_sha256'] and rgb(b)==f['rgb_sha256'],'image drift')
        with Image.open(io.BytesIO(b)) as im:gs[f['image_id']]=globalstats(im.convert('RGB'))[0]
    inputs=out/'features.jsonl';lines(inputs,feature_rows(cache,gs))
    target=out/'routes';routes.main(inputs,panel,target)
    lock=load(target/'ROUTE_LOCK.json')
    need(s0==set(lock['S0']),'Router replay mismatch')
    return dict(D1=dict(Counter(lock['D1'].values())),M1=dict(Counter(lock['M1'].values())),S0=len(s0),K=lock['K'],union=len(lock['union']),tasks_sha256=digest(target/'tasks.csv'))
