#!/usr/bin/env python3
"""D (REVIEW_NEXT §1, corrected per REVIEW_RESULTS P1-6): overlap of the aggregation kernels in nsys GPU traces.
usage: python timeline.py <dir with *_cuda_gpu_trace.csv>
Frames: one WTA kernel = one pipeline run. Timed frames: ours 5 warm-up + 3 timed + 8 end-to-end -> frames 6..8 (1-based);
libSGM bench: 1 first run + 5 warm-up + 3 timed + 8 end-to-end -> frames 7..9.
Per frame, over the aggregation kernels: sum = sum of durations; union = time with >= 1 running; ge2 = time with >= 2 running;
span = first start -> last end; gap = span - union (no aggregation kernel visible, not necessarily an idle GPU).
Ratios (sum / union, ge2 / span) are taken per frame first, then the median over the 3 frames.
Every frame must have the same number of aggregation kernels and streams, and non-negative gaps, or the script stops."""
import csv, glob, os, statistics, sys

def frames(path):
    rows = []
    with open(path, newline='') as f:
        for r in csv.DictReader(f):
            if r['Name'].startswith('['): continue          # memcpy / memset rows
            rows.append((int(r['Start (ns)']), int(r['Duration (ns)']), r['Strm'], r['Name']))
    rows.sort(); out, cur = [], []
    for row in rows:
        cur.append(row)
        if 'wta_kernel' in row[3] or 'winner_takes_all' in row[3]: out.append(cur); cur = []
    return out

def is_agg(n): return 'agg_kernel' in n or 'agg_h2_kernel' in n or 'aggregate_' in n

def stats(fr):
    ag = [(s, s + d, st) for s, d, st, n in fr if is_agg(n)]
    wta = [s for s, d, st, n in fr if 'wta_kernel' in n or 'winner_takes_all' in n][0]
    ev = sorted([(a, 1) for a, b, _ in ag] + [(b, -1) for a, b, _ in ag])
    union = ge2 = 0; k = 0; last = ev[0][0]
    for t, e in ev:
        if k >= 1: union += t - last
        if k >= 2: ge2 += t - last
        k += e; last = t
    t0 = min(a for a, _, _ in ag); span = max(b for _, b, _ in ag) - t0
    starts = sorted(a - t0 for a, _, _ in ag)
    post = wta - max(b for _, b, _ in ag)
    if not (span >= union >= 0 and post >= 0): sys.exit("negative interval")
    return dict(n=len(ag), streams=len({st for _, _, st in ag}), sum=sum(b - a for a, b, _ in ag) / 1e6, union=union / 1e6, ge2=ge2 / 1e6,
                span=span / 1e6, gap=(span - union) / 1e6, ratio=sum(b - a for a, b, _ in ag) / union, ge2frac=ge2 / span,
                late=[x / 1e6 for x in starts if x > 0.05e6])

def main():
    d = sys.argv[1]
    # REVIEW_FIXES2 P2-6: exactly the 2 datasets x 4 versions, no file missing and no extra one
    files = sorted(glob.glob(os.path.join(d, '*_cuda_gpu_trace.csv')))
    want_tags = sorted(f"{s}_{v}" for s in ('moto128', 'motofull') for v in ('W2', 'W3', 'W3s', 'lib'))
    got_tags = sorted(os.path.basename(p).replace('_cuda_gpu_trace.csv', '') for p in files)
    if got_tags != want_tags: sys.exit(f"trace files {got_tags} != expected {want_tags}")
    print("| 資料 | 版本 | 取輪（1 起算） | kernel／stream（每輪） | 時長總和 ms | 聯集 ms | 總和÷聯集（逐輪再取中位） | ≥2 同時÷跨度 | 空檔 ms | 晚於 0.05 ms 才開始的 kernel（ms，三輪） |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for p in files:
        tag = os.path.basename(p).replace('_cuda_gpu_trace.csv', ''); s, v = tag.split('_', 1)
        fr = frames(p); first = 6 if v == 'lib' else 5
        expect = 17 if v == 'lib' else 16
        if len(fr) != expect: sys.exit(f"{tag}: {len(fr)} frames, expected {expect}")
        # REVIEW_FIXES P1-6: every chosen frame must hold the expected aggregation kernels (count, streams and kernel family)
        want = {'W2': (8, 1, 'agg_kernel'), 'W3': (1, 1, 'agg_kernel'), 'W3s': (8, 8, 'agg_kernel'), 'lib': (8, 8, 'aggregate_')}[v]
        for f in fr[first:first + 3]:
            names = [n for _, _, _, n in f if is_agg(n)]
            if len(names) != want[0] or len({st for _, _, st, n in f if is_agg(n)}) != want[1] or not all(want[2] in n for n in names):
                sys.exit(f"{tag}: a chosen frame has {len(names)} aggregation kernels {sorted(set(names))[:2]}, expected {want}")
        st = [stats(f) for f in fr[first:first + 3]]
        med = lambda k: statistics.median(x[k] for x in st)
        late = '；'.join('/'.join(f"{y:.3f}" for y in x['late']) or '—' for x in st)
        ge2 = '不適用' if st[0]['n'] == 1 else f"{med('ge2frac'):.2%}"
        print(f"| {s} | {v} | {first + 1}–{first + 3} | {st[0]['n']}／{st[0]['streams']} | {med('sum'):.3f} | {med('union'):.3f} | {med('ratio'):.3f} | {ge2} | {med('gap'):.5f} | {late} |")

if __name__ == '__main__':
    main()
