#!/usr/bin/env python3
"""把你的輸出和標準答案逐值比對。只用 Python 內建功能，不用安裝東西。
用法：python3 compare.py 標準答案資料夾 你的輸出資料夾 [--need 檔名,檔名,...]
例如：python3 compare.py data/cones out/cones --need disp_left.i16,disp_right.i16,disp_final.i16
--need 列出「一定要有」的檔案（預設是三張視差圖）；缺任何一個就算錯。
其他標準答案有、你的輸出也有的檔案也會比；標準答案有、你沒有的，會列在「未比」。
全部正確時結束代碼是 0，否則是 1。"""
import sys, os, hashlib
from array import array
TYPE = {'.u8': 'B', '.u16': 'H', '.i16': 'h', '.u64': 'Q'}
args = sys.argv[1:]
need = ['disp_left.i16', 'disp_right.i16', 'disp_final.i16']
if '--need' in args:
    i = args.index('--need')
    if i + 1 >= len(args): sys.exit(__doc__)
    need = [s for s in args[i + 1].split(',') if s]; del args[i:i + 2]
if len(args) != 2: sys.exit(__doc__)
gold, mine = args
if os.path.realpath(gold) == os.path.realpath(mine):
    print("[錯] 標準答案資料夾和輸出資料夾是同一個，會變成自己跟自己比"); sys.exit(1)
W, H, D = map(int, open(os.path.join(gold, 'meta.txt')).read().split()[:3])
sums = {}
for line in open(os.path.join(gold, 'sha256.txt')):
    want, name = line.split(); sums[name] = want
bad = same = 0
for name in need:
    if name not in sums:
        print(f"[錯] {name}: 標準答案的 sha256.txt 裡沒有這個檔案"); bad += 1
    elif not os.path.exists(os.path.join(mine, name)):
        print(f"[缺] {name}: 一定要有，但輸出資料夾裡沒有"); bad += 1
unchecked = []
for name, want in sums.items():
    p = os.path.join(mine, name)
    if not os.path.exists(p):
        if name not in need and name not in ('left.u8', 'right.u8'): unchecked.append(name)
        continue
    raw = open(p, 'rb').read(); code = TYPE[os.path.splitext(name)[1]]; size = array(code).itemsize
    volume = name[0] in 'CLS'                       # C、L_*、S* 是 H×W×D，其他是 H×W
    n = W * H * (D if volume else 1)
    if len(raw) != n * size:
        print(f"[錯] {name}: 檔案大小 {len(raw)}，應該是 {n * size} bytes"); bad += 1; continue
    if hashlib.sha256(raw).hexdigest() == want:
        print(f"[對] {name}: {n:,} 個值全部相同"); same += 1; continue
    bad += 1; g = os.path.join(gold, name)
    if not os.path.exists(g):
        print(f"[錯] {name}: 和標準答案不同。這組資料太大，只存了檢查碼；請改用 tiny 或 cones 找出錯在哪一格"); continue
    a = array(code, open(g, 'rb').read()); b = array(code, raw); cnt = 0; first = -1; far = 0
    for i in range(n):
        if a[i] != b[i]:
            if first < 0: first = i
            cnt += 1; far = max(far, abs(a[i] - b[i]))
    i = first; d = i % D if volume else None; q = i // D if volume else i
    at = f"x={q % W}, y={q // W}" + (f", d={d}" if volume else '')
    print(f"[錯] {name}: {cnt:,} / {n:,} 個值不同。第一個在 {at}：應該是 {a[i]}，你的是 {b[i]}" + ("" if code == 'Q' else f"；最大差 {far}"))
if unchecked: print(f"未比（輸出裡沒有）：{', '.join(unchecked)}")
if not bad and not same: print("輸出資料夾裡沒有可以比的檔案，檢查資料夾和檔名"); sys.exit(1)
print(f"結果：{same} 個正確，{bad} 個錯誤"); sys.exit(1 if bad else 0)
