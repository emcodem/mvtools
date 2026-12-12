# Frequency response and step overshoot of the balanced factor-1/2 filters next to the AviSynth+ UserDefined2
# resampler kernel at several b / c / s settings, and simple interlace low-passes. Usage: compare_lowpass.py presets/balanced.json
import json,sys,numpy as np
p=json.load(open(sys.argv[1]))
def kern(e):
    k=e.get('luma',e.get('kernel')); return np.array(k['taps'],float)/k['divisor']
bal_h=kern(p['h']['2']); bal_v=kern(p['v']['2']); bal_v1=kern(p['v']['1'])
def ud2(b,c,s,scale=2):
    bb=(b-16)/219; cc=(c-16)/219
    # kernel in output samples x, support s; sampled on input grid (x = t/scale)
    n=int(np.ceil(s*scale)); t=np.arange(-n,n+1); x=t/scale
    f=np.sinc(x)+bb*(np.sinc(x+1)+np.sinc(x-1))+cc*(np.sinc(x+2)+np.sinc(x-2))
    f[np.abs(x)>=s]=0; return f/f.sum()
def resp(h,fr):  # fr: frequency as fraction of INPUT Nyquist
    t=np.arange(len(h))-(len(h)-1)/2
    return np.array([abs(np.sum(h*np.cos(np.pi*f*t))) for f in fr])
def overshoot(h):
    s=np.cumsum(h); return (s.max()-1)*100, -s.min()*100
fr=np.array([0.2,0.35,0.45,0.5,0.6,0.75])  # of input Nyquist; output Nyquist = 0.5
print("2:1 downscale, response at f / input Nyquist (output Nyquist = 0.50); alias = max |H| for f>0.5..1 folds back")
print("%-34s"%"filter"+"".join("%7.2f"%f for f in fr)+"  -6dB@  alias  over%  under%")
ff=np.linspace(0,1,2001)
def row(name,h):
    r=resp(h,fr); R=resp(h,ff); i=np.argmax(R<0.5); al=R[ff>=0.5].max() if False else R[ff>=0.55].max()
    o,u=overshoot(h)
    print("%-34s"%name+"".join("%7.3f"%v for v in r)+"  %5.3f  %5.3f  %5.1f  %5.1f"%(ff[i],al,o,u))
row("balanced f2 H (measured, 31 taps)",bal_h)
row("balanced f2 V (measured, 17 taps)",bal_v)
for b,c,s in [(121,19,2.3),(102,2,3),(90,-7,3),(80,-20,3),(80,-20,2.3),(50,-42,3)]:
    row("UD2 b=%d c=%d s=%.1f"%(b,c,s),ud2(b,c,s))
print()
print("interlace low-pass alone (factor 1, frame Nyquist = 1): -6 dB point")
for name,h in [("balanced f1 V (9 taps)",bal_v1),("1-2-1",np.array([1,2,1])/4),("cvlpf -1 2 6 2 -1",np.array([-1,2,6,2,-1])/8)]:
    R=resp(h,ff); i=np.argmax(R<0.5); print("  %-24s -6dB at %.3f, at 0.5: %.3f"%(name,ff[i],resp(h,[0.5])[0]))
