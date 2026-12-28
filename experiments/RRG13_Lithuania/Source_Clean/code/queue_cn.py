from scan import *
def queue(out):
 labels=dict(TRUNCATED_OR_BLURRED='原空标注，边缘或模糊',AI_MISSING_BOX_PROPOSAL='疑似漏标，有 AI 补框建议',TEMPORAL_GAP='前后帧有框，本帧出现缺口',EDGE_OR_OCCLUSION_PENDING='截断或遮挡线索',TOWED_OBJECT_SCOPE_PENDING='疑似牵引物，类别适用性未决',REVIEW_LOCAL_CHANGE='局部变化待核',SUBTYPE_CONFLICT='车辆细分类冲突',CENTER_ALTERNATIVES='多个原框中心，圆内外判断可能不同',EMPTY_LABEL_UNVERIFIED='空标注，不能直接作阴性',POSSIBLE_PARTIAL_COVERAGE='多处缺口，整图优先',TINY_NONVEHICLE='极小非车辆框',TINY_BOX='极小车辆框')
 r=read(out/'frames_clean.csv')
 a=[]
 for t in r:
  if t['flags']=='':continue
  flags=t['flags'].split('|')
  p=1 if int(t['gaps'])>=5 else 2 if int(t['AI_proposals']) else 3 if set(flags)-{'EMPTY_LABEL_UNVERIFIED','SUBTYPE_CONFLICT','TINY_NONVEHICLE'} else 4
  a.append({'复核顺序':p,'图片':t['stem']+'.jpg','候选组':t['group_hint'],'原标注行':t['raw'],'合并后车辆框':t['vehicle_kept'],'时序线索':t['gaps'],'标记':'、'.join(labels[k] for k in flags),'状态':'未决','人工意见':'','复核人':''})
 save(out/'review_zh.csv',sorted(a,key=lambda t:(t['复核顺序'],-int(t['时序线索']),t['图片'])))
if __name__=='__main__':queue(Path(sys.argv[1]))
