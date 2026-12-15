# Twitter of interlaced output on a still frame (mean |bob(field 0) - bob(field 1)|, linear bob) next to horizontal and
# per-field vertical detail (mean |neighbour difference|). Input: tw_<chain>.raw (8-bit luma of one output frame) and
# tw_<chain>.size ("w,h") in the folder given as argument.
import numpy as np, sys, glob, os
d=sys.argv[1]
print("chain              twitter(bob field diff)  H detail  V detail(field)  [luma, 8-bit units]")
for f in sorted(glob.glob(os.path.join(d,'tw_*.raw'))):
    n=os.path.basename(f)[3:-4]; w,h=map(int,open(f[:-4]+'.size').read().strip().split(','))
    y=np.fromfile(f,np.uint8)[:w*h].reshape(h,w).astype(float)
    f0=y[0::2]; f1=y[1::2]
    # bob: field 0 rows at 0,2,4..; field 1 at 1,3,5..; linear interpolation to full height
    def bob(fl,off):
        out=np.empty((h,w)); rows=np.arange(fl.shape[0])*2+off
        for x in range(w): out[:,x]=np.interp(np.arange(h),rows,fl[:,x])
        return out
    b0=bob(f0,0); b1=bob(f1,1)
    tw=np.abs(b0-b1)[4:-4,4:-4].mean()
    hd=np.abs(np.diff(y,axis=1)).mean(); vd=(np.abs(np.diff(f0,axis=0)).mean()+np.abs(np.diff(f1,axis=0)).mean())/2
    print("%-18s %8.2f %18.2f %14.2f"%(n,tw,hd,vd))
