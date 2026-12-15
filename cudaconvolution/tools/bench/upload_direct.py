"""Direct mvcuda_frame_upload / mvcuda_frame_download timing through ctypes, no AviSynth: per-call times and throughput
with T threads. usage: python upbench.py <dll> <threads> <frames> [w h bytes] [down]"""
import ctypes as C, sys, time, threading, statistics

dll = C.CDLL(sys.argv[1])
T, N = int(sys.argv[2]), int(sys.argv[3])
W, H, B = (int(sys.argv[4]), int(sys.argv[5]), int(sys.argv[6])) if len(sys.argv) > 6 else (1920, 1080, 2)
DOWN = len(sys.argv) > 7 and sys.argv[7] == 'down'

class Fmt(C.Structure):
    _fields_ = [('width', C.c_int), ('height', C.c_int), ('planes', C.c_int), ('bytes_per_sample', C.c_int),
                ('bits_per_sample', C.c_int), ('x_ratio_uv', C.c_int), ('y_ratio_uv', C.c_int)]
class Hdr(C.Structure):
    _fields_ = [('magic', C.c_ulonglong), ('layout', C.c_int), ('device', C.c_int), ('token', C.c_ulonglong),
                ('producer', C.c_ulonglong), ('frame', C.c_int), ('reserved', C.c_int), ('format', Fmt)]
dll.mvcuda_frame_upload.argtypes = [C.POINTER(Fmt), C.POINTER(C.c_void_p), C.POINTER(C.c_int), C.c_ulonglong, C.c_int,
                                    C.POINTER(Hdr)]
dll.mvcuda_frame_download.argtypes = [C.c_ulonglong, C.POINTER(C.c_void_p), C.POINTER(C.c_int)]
f = Fmt(W, H, 3, B, 10 if B == 2 else 8, 2, 1)
pw = [W * B, W // 2 * B, W // 2 * B]
pitch = (C.c_int * 3)(*[(p + 63) // 64 * 64 for p in pw])

def bufs():
    return [C.create_string_buffer(pitch[i] * H) for i in range(3)]

times = []
lock = threading.Lock()
def work(n):
    src = bufs(); ptrs = (C.c_void_p * 3)(*[C.cast(b, C.c_void_p) for b in src])
    h = Hdr(); loc = []
    for i in range(n):
        t0 = time.perf_counter()
        rc = dll.mvcuda_frame_upload(C.byref(f), ptrs, pitch, 0, 0, C.byref(h))
        if DOWN and rc == 0:
            rc = dll.mvcuda_frame_download(h.token, ptrs, pitch)
        loc.append(time.perf_counter() - t0)
        if rc:
            print('rc', rc); return
    dst = bufs(); dp = (C.c_void_p * 3)(*[C.cast(b, C.c_void_p) for b in dst])
    dll.mvcuda_frame_download(h.token, dp, pitch)  # waits for this thread's last upload
    with lock:
        times.extend(loc)

work(20)  # warm-up (device, pools)
times.clear()
t0 = time.perf_counter()
th = [threading.Thread(target=work, args=(N // T,)) for _ in range(T)]
[t.start() for t in th]; [t.join() for t in th]
el = time.perf_counter() - t0
us = sorted(x * 1e6 for x in times)
mb = sum(pitch[i] * H for i in range(3)) / 1e6
print('%-16s T=%d %dx%d B=%d %s: %7.1f calls/s %6.2f GB/s  per call med %6.0f us p90 %6.0f us' % (
    sys.argv[1].split('\\')[-1].split('/')[-1], T, W, H, B, 'up+down' if DOWN else 'up', len(us) / el,
    len(us) * mb / el / 1e3, statistics.median(us), us[int(len(us) * 0.9)]))
