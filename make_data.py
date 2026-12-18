"""產生每一步的標準答案檔（只有要重做資料時才需要跑，組員不用跑）。
需要 numpy、numba、Pillow。用法：python make_data.py 原始照片資料夾 輸出資料夾
每個值都由最直覺的逐格寫法算出，不做任何合併或平行的技巧。"""
import sys, os, io, zipfile, hashlib, numpy as np, numba as nb
from PIL import Image
SRC, OUT = sys.argv[1], sys.argv[2]
P1, P2 = 10, 120
# 名稱、dx、dy。方向是「前進的方向」，前一格是 (x-dx, y-dy)
DIRS = [('right', 1, 0), ('left', -1, 0), ('down', 0, 1), ('up', 0, -1),
        ('downright', 1, 1), ('downleft', -1, 1), ('upright', 1, -1), ('upleft', -1, -1)]

@nb.njit
def census(I):
    H, W = I.shape
    o = np.zeros((H, W), np.uint64)
    for y in range(3, H - 3):
        for x in range(4, W - 4):
            v = np.uint64(0)
            for j in range(-3, 4):
                for i in range(-4, 5):
                    if i or j:
                        v = (v << np.uint64(1)) | np.uint64(1 if I[y + j, x + i] < I[y, x] else 0)
            o[y, x] = v
    return o

@nb.njit
def popcount(v):
    n = 0
    while v:
        v &= v - np.uint64(1)
        n += 1
    return n

@nb.njit
def cost(a, b, D):
    H, W = a.shape
    C = np.zeros((H, W, D), np.uint8)
    for y in range(H):
        for x in range(W):
            for d in range(D):
                C[y, x, d] = popcount(a[y, x] ^ b[y, x - d]) if x >= d else 62
    return C

@nb.njit
def aggregate(C, dx, dy):
    H, W, D = C.shape
    L = np.zeros((H, W, D), np.int32)
    for yy in range(H):
        y = yy if dy >= 0 else H - 1 - yy
        for xx in range(W):
            x = xx if dx >= 0 else W - 1 - xx
            py, px = y - dy, x - dx
            if not (0 <= py < H and 0 <= px < W):
                for d in range(D): L[y, x, d] = C[y, x, d]
                continue
            m = 1 << 30
            for d in range(D): m = min(m, L[py, px, d])
            for d in range(D):
                b = min(L[py, px, d], m + P2)
                if d > 0: b = min(b, L[py, px, d - 1] + P1)
                if d < D - 1: b = min(b, L[py, px, d + 1] + P1)
                L[y, x, d] = C[y, x, d] + b - m
    return L

@nb.njit
def choose(S):
    H, W, D = S.shape
    l = np.zeros((H, W), np.int16); r = np.zeros((H, W), np.int16); f = np.zeros((H, W), np.int16)
    for y in range(H):
        for x in range(W):
            m = 1 << 30
            for d in range(min(D, x + 1)):
                if S[y, x, d] < m: m = S[y, x, d]; l[y, x] = d
            m = 1 << 30
            for d in range(min(D, W - x)):
                if S[y, x + d, d] < m: m = S[y, x + d, d]; r[y, x] = d
        for x in range(W):
            d = l[y, x]
            f[y, x] = d if abs(r[y, x - d] - d) <= 1 else -1
    return l, r, f

def make(name, a, b, gt, D, small):
    """small=True：所有中間結果都存檔；False：C、S 太大，只存 sha256"""
    path = os.path.join(OUT, name); os.makedirs(path, exist_ok=True); H, W = a.shape; sums = {}
    def save(fn, arr, dt, write=True):
        assert arr.min() >= np.iinfo(dt).min and arr.max() <= np.iinfo(dt).max
        raw = np.ascontiguousarray(arr).astype(dt).tobytes()
        sums[fn] = hashlib.sha256(raw).hexdigest()
        if write: open(os.path.join(path, fn), 'wb').write(raw)
    open(os.path.join(path, 'meta.txt'), 'w', newline='\n').write(f"{W} {H} {D} {P1} {P2}\n")
    save('left.u8', a, np.uint8); save('right.u8', b, np.uint8)
    ca, cb = census(a), census(b); save('census_left.u64', ca, np.uint64); save('census_right.u64', cb, np.uint64)
    C = cost(ca, cb, D); save('C.u8', C, np.uint8, small)
    S = np.zeros(C.shape, np.uint16); part = {'down': np.zeros(C.shape, np.uint16), 'up': np.zeros(C.shape, np.uint16)}; top = 0
    for n, dx, dy in DIRS:
        L = aggregate(C, dx, dy); top = max(top, int(L.max())); save(f'L_{n}.u8', L, np.uint8, small); S += L.astype(np.uint16)
        if dy: part['down' if dy > 0 else 'up'] += L.astype(np.uint16)
    save('S_down3.u16', part['down'], np.uint16, small); save('S_up3.u16', part['up'], np.uint16, small); save('S.u16', S, np.uint16, small)
    l, r, f = choose(S); save('disp_left.i16', l, np.int16); save('disp_right.i16', r, np.int16); save('disp_final.i16', f, np.int16)
    open(os.path.join(path, 'sha256.txt'), 'w', newline='\n').write(''.join(f"{h}  {k}\n" for k, h in sums.items()))
    msg = f"{name:8s} {W}x{H}x{D}  L max {top}  S max {S.max()}  left-right check keeps {100*(f>=0).mean():.1f}%"
    if gt is not None:
        ok = np.isfinite(gt) & (gt > 0); gt = np.where(ok, gt, 0).astype('<f4'); gt.tofile(os.path.join(path, 'truth.f32'))
        msg += f"  bad-2px {100*(np.abs(l-gt)[ok]>2).mean():.1f}%"
    print(msg, flush=True)

gray = lambda im: np.asarray(im.convert('L'))
rd = lambda n: Image.open(os.path.join(SRC, n))
WANT = set(sys.argv[3:]) or {'tiny', 'cones', 'teddy', 'moto128', 'moto144', 'motofull'}
def images_only(name, a, b, gt, D):
    """大圖：只存輸入照片與真實視差；標準答案由 C++ CPU 版（src/sgm.cu 的 cpu 版本）產生"""
    path = os.path.join(OUT, name); os.makedirs(path, exist_ok=True); H, W = a.shape
    open(os.path.join(path, 'meta.txt'), 'w', newline='\n').write(f"{W} {H} {D} {P1} {P2}\n")
    a.astype(np.uint8).tofile(os.path.join(path, 'left.u8')); b.astype(np.uint8).tofile(os.path.join(path, 'right.u8'))
    if gt is not None:
        ok = np.isfinite(gt) & (gt > 0); np.where(ok, gt, 0).astype('<f4').tofile(os.path.join(path, 'truth.f32'))
    print(f"{name:8s} {W}x{H}x{D}  images only", flush=True)
# 邊界測試（codex REVIEW_PLAN P1-4）：很小或很窄的圖、W<D、D 不是 32 的倍數、全等／斜坡／亂數影像。
# 名稱 e_寬x高_d視差_樣式；全部中間結果都存檔，可以逐方向比 L。用法：python make_data.py 原始照片資料夾 data edge
EDGE = [(1, 1, 4, 'const'), (1, 9, 4, 'rand'), (9, 1, 4, 'ramp'), (3, 2, 8, 'rand'), (7, 11, 16, 'rand'), (8, 9, 16, 'ramp'),
        (9, 7, 4, 'rand'), (9, 8, 16, 'rand'), (17, 13, 16, 'rand'), (17, 13, 64, 'rand'), (17, 13, 68, 'rand'), (17, 13, 256, 'rand'),
        (40, 7, 16, 'rand'), (40, 9, 128, 'ramp'), (40, 24, 144, 'rand'), (33, 20, 192, 'ramp'), (64, 48, 256, 'const'),
        (257, 9, 128, 'rand'), (257, 9, 132, 'rand'), (257, 9, 144, 'rand'), (257, 9, 196, 'rand'), (257, 9, 256, 'rand')]
def edge_images(W, H, pat, seed):
    y, x = np.mgrid[0:H, 0:W]
    if pat == 'const': return np.full((H, W), 128, np.uint8), np.full((H, W), 128, np.uint8)
    if pat == 'ramp':                                   # 左右斜率不同的斜坡，右圖整體偏移 3
        return ((5 * x + 3 * y + (x * y) % 7) % 256).astype(np.uint8), ((5 * (x + 3) + 2 * y + (x * y) % 5) % 256).astype(np.uint8)
    rng = np.random.default_rng(seed); a = rng.integers(0, 256, (H, W), dtype=np.uint8)
    b = np.roll(a, 2, axis=1); noise = rng.integers(0, 2, (H, W), dtype=np.uint8)
    return a, (b ^ noise).astype(np.uint8)
if 'edge' in WANT:
    for k, (W, H, D, pat) in enumerate(EDGE):
        a, b = edge_images(W, H, pat, 1000 + k); make(f'e_{W}x{H}_d{D}_{pat}', a, b, None, D, True)
# 向量讀取的邊界（Codex REVIEW_IMPL P2-B）：寬 265，D=256 時最後一條 lane（dbase=248）在 x=255／256／257 切換讀法，奇數寬讓相鄰列奇偶交替。
# 用法：python make_data.py 原始照片資料夾 data/edge2 edge2
EDGE2 = [(265, 13, 192, 'rand'), (265, 13, 252, 'rand'), (265, 13, 256, 'rand')]
if 'edge2' in WANT:
    for k, (W, H, D, pat) in enumerate(EDGE2):
        a, b = edge_images(W, H, pat, 2000 + k); make(f'e_{W}x{H}_d{D}_{pat}', a, b, None, D, True)
if WANT & {'tiny', 'cones'}:
    a, b = gray(rd('cones_im2.png')), gray(rd('cones_im6.png'))
if 'tiny' in WANT: make('tiny', a[200:224, 200:240], b[200:224, 200:240], None, 16, True)
if 'cones' in WANT: make('cones', a, b, np.asarray(rd('cones_disp2.png')).astype(float) / 4, 64, True)
if 'teddy' in WANT:
    make('teddy', gray(rd('teddy_im2.png')), gray(rd('teddy_im6.png')), np.asarray(rd('teddy_disp2.png')).astype(float) / 4, 64, False)
if not WANT & {'moto128', 'moto144', 'motofull', 'sweep'}: sys.exit(0)
z = zipfile.ZipFile(os.path.join(SRC, 'moto.zip')); P = 'Motorcycle-perfect/'
A, B = (Image.open(io.BytesIO(z.read(P + n))).convert('L') for n in ('im0.png', 'im1.png'))
f = io.BytesIO(z.read(P + 'disp0.pfm')); f.readline(); gw, gh = map(int, f.readline().split()); f.readline()
G = np.frombuffer(f.read(), '<f4').reshape(gh, gw)[::-1]
w, h = A.size[0] // 2, A.size[1] // 2
a, b = (np.asarray(I.resize((w, h), Image.BOX)) for I in (A, B))
g = G[:h * 2:2, :w * 2:2] / 2
if 'moto128' in WANT: make('moto128', a, b, g, 128, False)
if 'moto144' in WANT: make('moto144', a, b, g, 144, False)
if 'motofull' in WANT:
    W2, H2 = A.size[0] // 4 * 4, A.size[1]   # 寬度取 4 的倍數
    images_only('motofull', np.asarray(A)[:, :W2], np.asarray(B)[:, :W2], G[:, :W2].copy(), 256)
# 規模掃描（codex REVIEW_PLAN P2-9）：同一張機車照片用 BOX 縮成不同大小，固定 D=128；
# 以及固定 1482x1000、改變 D。只存輸入（不存真值，這組只量速度）；標準答案由 C++ CPU 版產生。
if 'sweep' in WANT:
    for w in (372, 740, 2224, 2964):
        h = round(A.size[1] * w / A.size[0])
        images_only(f'sw_{w}x{h}_d128', *(np.asarray(I.resize((w, h), Image.BOX)) for I in (A, B)), None, 128)
    for D in (64, 192, 256):
        images_only(f'sw_1482x1000_d{D}', a, b, None, D)
