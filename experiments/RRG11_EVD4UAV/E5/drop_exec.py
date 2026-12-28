#!/usr/bin/env python3
"""Ordinary host subprocess with unprivileged UID, no chroot or device isolation."""
import ctypes,os,sys
UID=64211
if __name__=="__main__":
    assert os.geteuid()==0 and len(sys.argv)>1
    libc=ctypes.CDLL(None,use_errno=True)
    if libc.prctl(38,1,0,0,0)!=0:raise OSError(ctypes.get_errno(),"PR_SET_NO_NEW_PRIVS failed")
    os.setgroups([]);os.setgid(UID);os.setuid(UID)
    assert os.geteuid()==UID and os.getegid()==UID and os.getgroups()==[]
    os.execve(sys.argv[1],sys.argv[1:],dict(os.environ))
