# Sweep of short windowed sincs (zeros, beta, k) for the lowest step overshoot at a given sharpness (gain at 0.7 of
# the output Nyquist) with alias leak <= 0.02, 2:1 downscale; compared with the AviSynth+ UserDefined2 points.
import numpy as np
import os; exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'design_response.py')).read().split('print(')[0])
r=0.5
res=[]
for zeros in (1.0,1.25,1.5,1.75,2,2.5,3):
  for beta in (2,3,4,5,6,8):
    for k in np.arange(0.5,1.0,0.01):
      fc,taps,b=spec(k,0,zeros,beta,r)
      best=None
      vals=[stats(design(fc,taps,beta,fr),r) for fr in (0,0.25,0.5)]
      g07=min(v[1] for v in vals); al=max(v[5] for v in vals); ov=max(v[6] for v in vals); m6=vals[0][4]
      res.append((zeros,beta,round(k,2),taps,g07,al,ov,m6))
res=np.array(res)
print("UD2 points (gain@0.7 outNyq, overshoot): 121/19 (0.22,0.0) 102/2 (0.35,3.1) 90/-7 (0.46,5.7) 80/-20 (0.61,12.9)")
print("best overshoot for a target sharpness (gain@0.7) with alias leak > 1.2 outNyq <= 0.02:")
for tgt in (0.35,0.46,0.61,0.80):
  ok=res[(res[:,5]<=0.02)&(res[:,4]>=tgt)]
  i=np.argmin(ok[:,6]); z,b,k,t,g,a,o,m=ok[i]
  print("  gain>=%.2f: zeros %.2f beta %d k %.2f taps %d  gain %.3f alias %.4f overshoot %.1f%% -6dB %.3f"%(tgt,z,b,k,t,g,a,o,m))
