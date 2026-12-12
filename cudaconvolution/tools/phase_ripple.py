# Shimmer from non-integer ratios: the gain of each phase row of the design filters at frequencies in units of the
# output Nyquist; the spread across phases (max - min) is the beating a fine pattern shows while it moves.
import os, numpy as np
exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'design_response.py')).read().split('print(')[0])
def gains(h, frac, f_out, ratio):
    c = len(h)//2 - 1; t = np.arange(len(h)) - c - frac
    return np.array([abs(np.sum(h * np.exp(-1j*np.pi*f*ratio*t))) for f in f_out])
f_out = np.array([0.5, 0.7, 0.9])
print("ratio  role       phases  spread of the gain over phases at 0.5 / 0.7 / 0.9 of the output Nyquist")
for name, (n_in, n_out) in [("1080->576", (1080, 576)), ("1920->1280", (1920, 1280)), ("720->1080 up", (720, 1080)), ("1920->1440", (1920, 1440))]:
    r = n_out / n_in
    pos = [(i + 0.5) * n_in / n_out - 0.5 for i in range(n_out)]
    fr = sorted(set(round(p - np.floor(p), 9) for p in pos))
    for role, (k, sl, z, b) in [("H sharp", (0.99, 0, 8, 4.5)), ("H soft", (0.68, 0, 1.75, 6)), ("V normal", (0.925, 0.11, 8, 5))]:
        fc, taps, beta = spec(k, sl, z, b, r)
        G = np.array([gains(design(fc, taps, beta, f), f, f_out, min(r, 1)) for f in fr])
        sp = G.max(0) - G.min(0)
        print("%-12s %-9s %3d    %.4f / %.4f / %.4f" % (name, role, len(fr), *sp))
