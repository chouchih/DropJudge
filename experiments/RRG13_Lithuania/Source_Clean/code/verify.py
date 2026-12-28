from scan import *
def verify(o):
 a=read(o/'frames_clean.csv');s={r['stem']:r for r in a};q=read(o/'pending.csv')
 need(len(a)==len(s)==3717 and all(r['source_eligible']==r['allow_auto_negative']=='0' for r in a),'guard')
 need({r['stem'] for r in a if r['flags']}=={r['stem'] for r in q},'flag ledger')
 need(all(r['status']=='PENDING' for r in q),'unresolved')
 need(len(read(o/'proposal_layer.csv'))==10 and all(r['status']=='PENDING_NOT_APPLIED' for r in read(o/'proposal_layer.csv')),'AI')
 need(len(read(o/'merge_log.csv'))==31 and sum(int(t['same_class_exact']) for t in read(o/'merge_log.csv'))==5,'merges')
 need(len(read(o/'bracketed_gaps.csv'))==191,'holes')
 need(len(read(o/'view_comparison.csv'))==78 and len(read(o/'source_register.csv'))==7,'groups')
 h=json.loads((o/'source_summary.json').read_text());need(h['file_matches']==h['rgb_matches']==h['admitted']==0 and h['reference_rows']==53544,'history')
 lineage=defaultdict(list)
 with (o/'source_lineage.csv').open(encoding='utf-8-sig') as f:
  for r in csv.DictReader(f):lineage[r['stem']].append(r)
 for fname,n,key in [('source_ids_dedup',79589,'class_action'),('vehicle_union',74326,'joint_action')]:
  z=zipfile.ZipFile(o/(fname+'.zip'));need(z.testzip() is None,'CRC')
  need(set(z.namelist())=={t['stem']+'.txt' for t in a if int(t['raw'])>0},'members')
  for k in z.namelist():
   expected=[([r['orig_id']] if key=='class_action' else ['0'])+[r[h] for h in ['cx','cy','width','height']] for r in lineage[k[:-4]] if r[key]=='KEEP']
   need(expected==[x.split() for x in z.read(k).decode().splitlines()],k+' provenance')
  need(sum(len(z.read(k).splitlines()) for k in z.namelist())==n,fname)
 need(len(read(o/'vehicles.csv'))==74326 and sum(len(v) for v in lineage.values())==79594,'totals')
 print('OK: real-file lineage, archive CRC, triage and source checks')
if __name__=='__main__':verify(Path(sys.argv[1]))
