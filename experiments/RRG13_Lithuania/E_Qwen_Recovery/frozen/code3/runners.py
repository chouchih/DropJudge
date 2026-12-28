from .core import *
import base64
def build_request(item,arm,model,run):
    content=[];keys=view_keys(arm)
    for key in keys:
        v=item['views'][key];data=(Path(run)/'views'/(v['sha256']+'.jpg')).read_bytes()
        if sha_bytes(data)!=v['sha256']:raise ValueError('image payload hash mismatch')
        content.append({'type':'image_url','image_url':{'url':'data:image/jpeg;base64,'+base64.b64encode(data).decode()}})
    content.append({'type':'text','text':prompt(arm)})
    return {'model':model,'messages':[{'role':'user','content':content}],'temperature':0.0,'max_tokens':1024,'response_format':{'type':'json_schema','json_schema':{'name':'code3_'+arm.lower(),'strict':True,'schema':schema(arm)}}}

