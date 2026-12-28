"""Optional NumPy cross-check. Main evaluation reads the fixed, hashed byte arrays."""
from pathlib import Path as P
import random
import numpy as np
def draws(ds):
    g={'UAVDT':20,'EVD4UAV':13}[ds]
    if ds=='UAVDT':return np.random.default_rng(0).integers(0,g,(2000,g)).astype('uint8').tobytes()
    rng=random.Random(0)
    return bytes(rng.randrange(g) for _ in range(2000*g))
if __name__=='__main__':
    for d in ('UAVDT','EVD4UAV'):
        raw=(P(__file__).resolve().parents[1]/'inputs'/(d+'_draws.bin')).read_bytes()
        if raw!=draws(d):raise ValueError(d)
        print(d,2000,'draws reproduced')
