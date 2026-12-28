from e2_core import *
MODEL="qwen3vl_8b"
def make_request(old,arm):
    """Preserve original R00 image bytes and request settings; change only task prompt/schema."""
    from copy import deepcopy
    req=deepcopy(old);content=req['messages'][0]['content']
    require(req['model']==MODEL and req['temperature']==0.0 and req['max_tokens']==1024,'R00 request contract mismatch')
    require(len(req['messages'])==1 and req['messages'][0]['role']=='user' and [x['type'] for x in content]==['image_url','image_url','text'],'R00 content shape')
    content[-1]={'type':'text','text':prompt(arm)}
    req['response_format']={'type':'json_schema','json_schema':{'name':'classsplit_e2_'+arm.lower().replace('-','_'),'strict':True,'schema':schema(arm)}}
    return req

