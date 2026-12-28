import triton
import triton.language as tl
@triton.jit
def copy16(src,dst):
    idx=tl.arange(0,16)
    tl.store(dst+idx,tl.load(src+idx))
