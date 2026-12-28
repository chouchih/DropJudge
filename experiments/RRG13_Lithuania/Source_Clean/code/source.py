from scan import *
from itertools import combinations
sites={
'L1':'三臂环岛与中心植被。与其他组场景不同，具体地名未核定。',
'L2':'有中央导流岛及右侧分流标线。26060 与 26090 可见相同布局，24575 为局部近景，保守并组。',
'L3':'分流匝道及邻接积水地。39060 与 39075 视野接近，36045 方向不同，保守并组。',
'L4':'多向路口、红色安全岛与斑马线。单一前缀不能证明独立航次。',
'L5':'高密度路口及侧方停车带。不能仅凭车辆密度划分地点。',
'L6':'多条转向匝道、三角草地与平行道路。两种视角不分作两个地点。',
'L7':'停车位、车道与商业建筑。局部视角与宽视角的具体地理关系未核定。'}
def audit(out):
 rows=read(out/'frames.csv')
 need(len({r['file_sha'] for r in rows})==len({r['rgb_sha'] for r in rows})==len(rows)==3717,'duplicate')
 groups=defaultdict(list)
 for row in rows:groups[row['prefix']].append(row)
 pp=[]
 for a,b in combinations(sorted(groups),2):
  def h(p):return np.array([int(r['dh'],16) for r in groups[p]],dtype=np.uint64)
  dis=np.bitwise_count(h(a)[:,None]^h(b)[None,:]);i,j=np.unravel_index(dis.argmin(),dis.shape)
  pp.append(dict(a=a,b=b,within_candidate=int(a[:2]==b[:2]),comparisons=dis.size,min_dh=int(dis[i,j]),witness_a=groups[a][i]['stem'],witness_b=groups[b][j]['stem'],pairs_le6=int((dis<=6).sum()),decision='POOL_BY_PREFIX_HINT' if a[:2]==b[:2] else 'DISTINCTNESS_UNPROVEN'))
 save(out/'view_comparison.csv',pp)
 e=[]
 for group,note in sites.items():
  prefs=[k for k in groups if k[:2]==group];rr=[r for r in rows if r['candidate']==group]
  e.append(dict(candidate=group,prefixes='|'.join(prefs),images=len(rr),with_exif=sum(int(r['exif'])>0 for r in rr),observations=note,official_site_crosswalk='MISSING',GPS='MISSING',flight_separation='PENDING',project_nonuse='PENDING',pretrain_exposure='UNKNOWN',source_status='PENDING',admitted=0))
 save(out/'source_register.csv',e)
 summary=read(out/'history_summary.csv')
 result={'reference_rows':sum(int(r['records']) for r in summary),'comparable_dhash':sum(int(r['dh_records']) for r in summary),'minimum_external_dh':min(int(r['min_distance']) for r in summary if r['min_distance']!='NA'),'view_pairs':len(pp),'across_candidate_minimum':min(x['min_dh'] for x in pp if not x['within_candidate']),'across_candidate_pairs_at_most_6':sum(x['pairs_le6'] for x in pp if not x['within_candidate']),'file_matches':sum(int(x['byte_hits']) for x in summary),'rgb_matches':sum(int(x['rgb_hits']) for x in summary),'admitted':0}
 (out/'source_summary.json').write_text(json.dumps(result,indent=2));print(result)
if __name__=='__main__':audit(Path(sys.argv[1]))
