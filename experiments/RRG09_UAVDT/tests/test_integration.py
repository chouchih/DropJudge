"""Synthetic full evaluator regression only; temp fixture never delivered as inference output."""
import contextlib,io,json,tempfile,unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import rrg09 as c

class TestIntegration(unittest.TestCase):
    def test_complete_synthetic_all_no_evaluator(self):
        frames,sel,new,cache,refs=c.load_inputs()
        with tempfile.TemporaryDirectory(prefix='SYNTHETIC_ONLY_RRG09_') as tmp:
            run=Path(tmp)/'run';run.mkdir()
            # Use real frozen IDs but MOCK all new outputs. No model, GPU or HTTP.
            prepared=[]
            for x in sel:
                k=x['key'];h=cache[k]['attempt']['image_shas'] if k in cache else refs[x['id']]['image_shas'] if x['id'] in refs else ['test_view_a','test_view_b']
                ph=cache[k]['attempt']['payload_sha'] if k in cache else 'SYNTHETIC_PAYLOAD'
                prepared.append({'key':k,'rank':x['rank'],'mode':x['mode'],'image_shas':h,'payload_sha':ph})
            c.writel(run/'PREPARED_REQUESTS.jsonl',prepared)
            c.writel(run/'FRAME_AUDIT.jsonl',[{'image_id':i,'file_sha256':f['file_sha256'],'rgb_sha256':f['rgb_sha256'],'width':f['width'],'height':f['height']} for i,f in frames.items()])
            c.writej(run/'PREFLIGHT.json',{'status':'CPU_PREFLIGHT_PASS','package_sha256':'synthetic_fixture','verified_frames':1000,'rendered_exact':2299,'historical_sv_payloads_verified':441,'prepared_requests_sha256':c.fsha(run/'PREPARED_REQUESTS.jsonl'),'frame_audit_sha256':c.fsha(run/'FRAME_AUDIT.jsonl')})
            model=c.readj(c.ROOT/'frozen/OFFICIAL_MODEL_METADATA.json')
            # Synthetic identity record checks the evaluator's hash/field wiring, not weight verification.
            c.writej(run/'MODEL_IDENTITY.json',{'revision':c.REV,'files':{n:{'size_bytes':v['size_bytes'],'sha256':v['official_lfs_sha256'],'official_git_blob_oid':v['official_git_blob_oid']} for n,v in model['files'].items()}})
            cmd=c.readj(c.ROOT/'frozen/UAVDT_ACTUAL_LAUNCH.json')['actual_launch_command']
            cc={'package_sha256':'synthetic_fixture','preflight_sha256':c.fsha(run/'PREFLIGHT.json'),'model_identity_sha256':c.fsha(run/'MODEL_IDENTITY.json'),'max_new_attempts':1858,'logical_requests':2299,'cache':441,'model':c.MODEL,'revision':c.REV,'vllm_version':'0.12.0','actual_launch_command':cmd}
            c.writej(run/'RUN_CONTRACT.json',cc);c.writej(run/'SERVER_LAUNCH.json',{'task_owned':True,'actual_launch_command':cmd,'model_identity_sha256':cc['model_identity_sha256']})
            rows=c.ix(prepared);aa=[];rr=[]
            for t in new:
                k=t['key'];p=rows[k];a={'key':k,'rank':t['rank'],'image_shas':p['image_shas'],'payload_sha':p['payload_sha'],'contract_sha':c.digest(cc)}
                b={'id':'SYNTHETIC_ONLY_'+k,'model':c.MODEL,'choices':[{'message':{'content':'{"answer":"no"}'},'finish_reason':'stop'}],'usage':None}
                aa.append(a);rr.append(c.make_result(a,200,json.dumps(b),0))
            c.writel(run/'ATTEMPTS.jsonl',aa);c.writel(run/'RESULTS.jsonl',rr)
            c.writej(run/'RUN_STATUS.json',{'status':'COMPLETE','actual_attempts':1858,'recorded_responses':1858,'new_retry_count':0,'resource_release':{'stopped':True}})
            with patch.object(c,'verify_files',return_value='synthetic_fixture'),patch.object(c,'manifest_hash',side_effect=lambda n:c.fsha(c.ROOT/n)),contextlib.redirect_stdout(io.StringIO()):
                c.evaluate(SimpleNamespace(run=run))
            s=c.readj(run/'evaluation/SUMMARY.json')
            self.assertEqual((s['primary_result']['positive_withdrawn_vs_D1'],s['primary_result']['negative_lost_vs_D1']),(29,100))
            self.assertFalse(s['reference_gates_pass'])
            self.assertEqual(s['new_requests'],1858)
            self.assertTrue((run/'evaluation/PREDICTION_LOCK.json').exists())
            # Temporary directory is removed; no synthetic results persist.
if __name__=='__main__':unittest.main()
