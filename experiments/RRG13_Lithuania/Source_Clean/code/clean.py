"""Fixed no-inference vehicle union audit for the three pinned LT archives only."""
from gaps import iou
from scan import *
from itertools import combinations
from collections import Counter
def clusters(boxes,approved):
 parent={a[0]:a[0] for a in boxes if a[1]!='3'}
 def root(i):
  while parent[i]!=i:i=parent[i]
  return i
 actual=set()
 for i,c,v,r in boxes:
  if c=='3':continue
  for j,d,w,s in boxes:
   if j>=i:break
   if d=='3' or r[0]>=s[2] or r[2]<=s[0] or r[1]>=s[3] or r[3]<=s[1]:continue
   if iou(r,s)>=.80:
    actual.add((j,i))
    if (j,i) in approved:
     l,h=sorted((root(j),root(i)));parent[h]=l
 need(actual==approved,'overlap pair set changed')
 return {k:root(k) for k in parent}
def packrows(z,s,rows):
 info=zipfile.ZipInfo(s+'.txt');info.compress_type=zipfile.ZIP_DEFLATED
 z.writestr(info,''.join(' '.join(row)+'\n' for row in rows))
def clean(f,out):
 rows=read(out/'frames.csv');flag=defaultdict(list);reg=defaultdict(set)
 for r in read(REF/'iou80.csv'):reg[r['stem']].add((int(r['line1']),int(r['line2'])))
 props={r['stem']:r for r in read(REF/'proposals.csv')}
 entries=[]
 def note(s,why,x='',y='',code='',scope='FOCUS'):
  entries.append(dict(stem=s,reason=why,x_px=x,y_px=y,evidence=code,scope=scope,status='PENDING'))
  flag[s].append(why)
 empty={r['stem']:r for r in read(REF/'empty_focus.csv')}
 for r in read(REF/'previous_flags.csv'):
  s=r['原图编号']
  if s not in props:note(s,'TRUNCATED_OR_BLURRED',empty[s]['x'],empty[s]['y'],'evidence.jpg')
 for i,(s,r) in enumerate(props.items()):
  x,y,w,h=map(int,(r['left'],r['top'],r['right'],r['bottom']))
  need(0<=x<w<=1280 and 0<=y<h<=720,'proposal invalid')
  need(not any(iou((x,y,w,h),a[3])>.20 for a in parse(raw(f,s+'.txt')) if a[1]!='3'),'proposal overlaps')
  note(s,'AI_MISSING_BOX_PROPOSAL',(x+w)/2,(y+h)/2,'proposals.jpg row '+str(i+1),'BOX_IN_PROPOSALS')
 gaprows=read(out/'bracketed_gaps.csv');gapcounts=Counter(k['stem'] for k in gaprows)
 for i,r in enumerate(gaprows):note(r['stem'],'TEMPORAL_GAP',r['x'],r['y'],f'gap{60*(i//60)}.jpg #{i+1}')
 # IDs refer to the locked, ordered CSV, reviewed alongside the marked contact sheets.
 change=read(out/'change_review.csv')
 need(sha((out/'change_review.csv').read_bytes())==(REF/'change.sha256').read_text().strip(),'change queue differs')
 trailer={3,4,5,6,7,9,10,11,12,14,15,16,17,18,19,20,21,23,24,27,40,42,43,57,68,85}
 edges={1,2,22,25,30,33,34,35,41,45,46,47,48,58,60,61,72,73,75,76,77,84,88,90,91,98,100,101,103,105,109,110,113,118,119,124,125,126,131,132,133,134,139,141,149,152,153,154,155,156,157,160,161}
 for k,r in enumerate(change,1):
  s=r['stem'];cat='NO_CLEAR_TARGET_AT_PEAK'
  if s in props:cat='PROPOSAL_ON_FRAME'
  elif k in trailer:cat='TOWED_OBJECT_SCOPE_PENDING'
  elif k in edges:cat='EDGE_OR_OCCLUSION_PENDING'
  elif k in (26,28,104,108,116,117,129):cat='REVIEW_LOCAL_CHANGE'
  if cat.endswith('PENDING') or cat.startswith('REVIEW_'):note(s,cat,r['focus_x'],r['focus_y'],f'marked{(k-1)//60}.jpg #{(k-1)%60+1}')
  r['visual_screen']=cat
 save(out/'change_disposition.csv',change)
 frame_log=[];merges=[];tot=Counter();sources=[];allv=[];bounds=[];allbox=[]
 with zipfile.ZipFile(out/'source_ids_dedup.zip','w') as zz,zipfile.ZipFile(out/'vehicle_union.zip','w') as zv:
  for r in rows:
   s=r['stem'];b=raw(f,s+'.txt');need(sha(b)==r['label_sha'],s)
   bb=parse(b);mapping=clusters(bb,reg.get(s,set()));by=defaultdict(list)
   for idx,c,v,xy in bb:
    if c!='3':by[mapping[idx]].append((idx,c,v,xy))
   seen={};source=[];union=[];exact=0;cross=0;nedge=0;tiny=0
   for idx,c,v,xy in bb:
    if c=='3' and min(float(v[2])*1280,float(v[3])*720)<4:note(s,'TINY_NONVEHICLE',float(v[0])*1280,float(v[1])*720,'source line '+str(idx),'NONVEHICLE_ONLY')
    k=c,*map(float,v)
    if k in seen:exact+=1
    else:seen[k]=idx;source.append((c,*v))
    rep=mapping.get(idx,'');reason='KEEP' if seen[k]==idx else 'SAME_CLASS_SAME_COORDS'
    merge='NON_VEHICLE' if c=='3' else 'KEEP' if rep==idx else 'REVIEWED_SAME_VEHICLE'
    allbox.append(dict(stem=s,src_line=idx,orig_id=c,cx=v[0],cy=v[1],width=v[2],height=v[3],class_action=reason,class_rep_line=seen[k],joint_action=merge,vehicle_rep_line=rep))
    if merge=='REVIEWED_SAME_VEHICLE':
     merges.append(dict(stem=s,source_line=idx,representative_line=rep,source_id=c,kept_id=by[rep][0][1],same_class_exact=int(seen[k]!=idx),reason='ONE_VISIBLE_VEHICLE',subtype_status='PENDING' if c!=by[rep][0][1] else 'SAME'))
   for rep,members in by.items():
    idx,c,v,(l,t,ri,bt)=members[0];need(idx==rep,s)
    cset=sorted({a[1] for a in members});centers=sorted({tuple(a[2][:2]) for a in members})
    cross+=int(len(cset)>1)
    if len(cset)>1:note(s,'SUBTYPE_CONFLICT',float(v[0])*1280,float(v[1])*720,'source lines '+'|'.join(str(a[0]) for a in members),'SUBTYPE_ONLY')
    edge=min(l,t,1280-ri,720-bt)<=1;small=min(ri-l,bt-t)<4
    nedge+=int(edge);tiny+=int(small)
    if small:note(s,'TINY_BOX',float(v[0])*1280,float(v[1])*720,'source line '+str(idx),'BOX')
    if len(centers)>1:note(s,'CENTER_ALTERNATIVES',float(v[0])*1280,float(v[1])*720,'source lines '+'|'.join(str(a[0]) for a in members),'IF_QUERY_MEMBERSHIP_DIFFERS')
    union.append(('0',*v))
    allv.append(dict(stem=s,source_lines='|'.join(str(a[0]) for a in members),class_ids='|'.join(cset),cx=v[0],cy=v[1],width=v[2],height=v[3],center_options_norm='|'.join(','.join(cen) for cen in centers),subtype='PENDING' if len(cset)>1 else 'UNCHANGED',edge_1px=int(edge),tiny=int(small)))
   need(len(bb)==int(r['n']) and (not bb)==(s in empty),'count mismatch')
   if not bb:note(s,'EMPTY_LABEL_UNVERIFIED',code='original TXT',scope='NO_AUTOMATIC_NEGATIVE')
   if gapcounts[s]>=5:note(s,'POSSIBLE_PARTIAL_COVERAGE',code='bracketed_gaps.csv',scope='FULL_FRAME')
   if source:packrows(zz,s,source)
   if union:packrows(zv,s,union)
   frame_log.append(dict(stem=s,group_hint=s[:2],raw=len(bb),nonvehicle=len(bb)-len(mapping),exact_removed=exact,all_classes_kept=len(source),vehicle_raw=len(mapping),vehicle_kept=len(union),vehicle_merged=len(mapping)-len(union),subtype_conflicts=cross,edge_vehicles=nedge,tiny_vehicles=tiny,gaps=gapcounts[s],AI_proposals=int(s in props),flags='|'.join(sorted(set(flag[s]))),coverage='PENDING' if flag[s] else 'NO_FLAG_NOT_CERTIFIED',allow_auto_negative=0,source_eligible=0))
 need(set(flag)<=set(r['stem'] for r in rows),'unknown flag')
 for k,rr in [('frames_clean',frame_log),('source_lineage',allbox),('vehicles',allv),('merge_log',merges),('pending',entries)]:save(out/(k+'.csv'),rr)
 save(out/'proposal_layer.csv',[dict(**r,status='PENDING_NOT_APPLIED',origin='AI_VISUAL_REVIEW') for r in props.values()])
 names=['raw','nonvehicle','exact_removed','all_classes_kept','vehicle_raw','vehicle_kept','vehicle_merged','subtype_conflicts','edge_vehicles','tiny_vehicles','gaps','AI_proposals']
 gr=[]
 for key in sorted({t['group_hint'] for t in frame_log})+['ALL']:
  a=[t for t in frame_log if key=='ALL' or t['group_hint']==key]
  gr.append(dict(candidate=key,frames=len(a),empty=sum(not r['raw'] for r in a),flagged_frames=sum(bool(r['flags']) for r in a),**{k:sum(r[k] for r in a) for k in names}))
 save(out/'groups.csv',gr)
 return dict(**gr[-1],pending_events=len(entries),reasons=Counter(row['reason'] for row in entries),gap_frames=len(gapcounts),reviewed_pairs=sum(map(len,reg.values())),overlap_frames=len(reg),approved_locations=0,source_status='PENDING',inference_calls=0)
if __name__=='__main__':
 out=Path(sys.argv[2]); data=clean(inputs(sys.argv[1]),out)
 (out/'summary.json').write_text(json.dumps(data,indent=2));print(data)
