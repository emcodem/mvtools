# Vertical amplitude spectrum of woven interlaced frames per band (share of the frame Nyquist) and the share of power
# above half the frame Nyquist (what a bob shows as twitter). Same input files as twitter_detail.py.
import numpy as np, sys, glob, os
d=sys.argv[1]
bands=[(0.05,0.25),(0.25,0.5),(0.5,0.75),(0.75,1.0)]
print("vertical amplitude spectrum of the woven frame, bands as share of the frame Nyquist (rms per band)")
print("chain              " + "".join("%11s"%("%.2f-%.2f"%b) for b in bands) + "   twitter-prone share (>0.5)")
rows=[]
for f in sorted(glob.glob(os.path.join(d,'tw_*.raw'))):
    n=os.path.basename(f)[3:-4]
    if n.startswith('table'): continue
    w,h=map(int,open(f[:-4]+'.size').read().strip().split(','))
    y=np.fromfile(f,np.uint8)[:w*h].reshape(h,w).astype(float)
    y=y-y.mean(0)
    F=np.abs(np.fft.rfft(y*np.hanning(h)[:,None],axis=0))**2
    fr=np.fft.rfftfreq(h)*2   # share of Nyquist
    P=F.mean(1)
    vals=[np.sqrt(P[(fr>=a)&(fr<b)].mean()) for a,b in bands]
    hi=P[fr>=0.5].sum()/P[fr>=0.05].sum()
    print("%-18s"%n+"".join("%11.1f"%v for v in vals)+"   %.3f"%hi)
