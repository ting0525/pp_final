import csv
import io
import os
import re
import shutil
from collections import defaultdict
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = r"C:\Users\tim\projects\sgm-pp"
BENCH_FILE = os.path.join(ROOT, "results", "m6_bench_376046.out")
NCU_FILE = os.path.join(ROOT, "results", "m6_ncu_376047.out")
CPU_FILE = os.path.join(ROOT, "results", "cpu_v4_bench.out")
FIG_DIR = os.path.join(ROOT, "results", "figures")
ARTIFACT_DIR = r"C:\Users\tim\.gemini\antigravity-cli\brain\d43bfb58-3b2f-46f4-813d-aaaa697201a0"
os.makedirs(FIG_DIR, exist_ok=True)


def parse_kv_blocks(text):
    """Parse structured sections and key=value blocks from m6_bench output."""
    section = ""
    subtag = ""
    records = []
    cur = {}

    def flush():
        nonlocal cur
        if cur:
            cur["_section"] = section
            cur["_subtag"] = subtag
            records.append(cur)
            cur = {}

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith("=== ") and line.endswith(" ==="):
            flush()
            section = line[4:-4]
            subtag = ""
            continue
        if line.startswith("--- ") and line.endswith(" ---"):
            flush()
            subtag = line[4:-4]
            continue
        if "=" in line and not line.startswith("|") and not line.startswith("+"):
            k, v = line.split("=", 1)
            k = k.strip()
            v = v.strip()
            if k == "version" and cur:
                flush()
            try:
                if "." in v:
                    cur[k] = float(v)
                else:
                    cur[k] = int(v)
            except ValueError:
                cur[k] = v
    flush()
    return records


def parse_ncu_file(path):
    """Parse Nsight Compute CSV blocks separated by === NCU PROFILE: <tag> ===."""
    sections = defaultdict(list)
    cur_tag = None
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            s = line.strip()
            if s.startswith("=== NCU PROFILE: ") and s.endswith(" ==="):
                cur_tag = s[len("=== NCU PROFILE: "):-4]
                continue
            if cur_tag and s.startswith('"') and '","' in s:
                sections[cur_tag].append(s)

    summary = {}
    for tag, lines in sections.items():
        if not lines:
            continue
        reader = csv.reader(io.StringIO("\n".join(lines)))
        header = next(reader)
        # Map kernel id -> kernel name -> metric -> val
        per_launch = defaultdict(dict)
        knames = {}
        for row in reader:
            if len(row) < 15 or row[0] == "ID":
                continue
            kid = row[0]
            kname = row[4]
            mname = row[12]
            munit = row[13]
            mval_str = row[14].replace(",", "").strip()
            if mval_str in ("", "n/a"):
                continue
            try:
                mval = float(mval_str)
            except ValueError:
                continue
            # Normalize duration to ms
            if mname == "gpu__time_duration.sum":
                if munit == "ns":
                    mval *= 1e-6
                elif munit == "us" or munit == "usecond":
                    mval *= 1e-3
                elif munit == "s" or munit == "second":
                    mval *= 1e3
            knames[kid] = kname
            per_launch[kid][mname] = mval

        # Filter to aggregation kernels only!
        agg_launches = []
        for kid, metrics in per_launch.items():
            kn = knames[kid]
            if any(tok in kn for tok in ("aggregate", "sweep", "Aggregate", "cost_aggregation", "CostAggregation")):
                agg_launches.append((kid, kn, metrics))

        if not agg_launches:
            # Fallback: include all kernels that dominate duration
            agg_launches = [(kid, knames[kid], m) for kid, m in per_launch.items()]

        tot_ms = sum(m.get("gpu__time_duration.sum", 0.0) for _, _, m in agg_launches)
        if tot_ms <= 0:
            continue
        def wavg(metric):
            num = sum(m.get(metric, 0.0) * m.get("gpu__time_duration.sum", 0.0) for _, _, m in agg_launches)
            return num / tot_ms

        summary[tag] = {
            "num_agg_launches_profiled": len(agg_launches),
            "profiled_agg_ms": tot_ms,
            "dram_pct": wavg("gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed"),
            "sm_pct": wavg("sm__throughput.avg.pct_of_peak_sustained_elapsed"),
            "l2_hit_pct": wavg("lts__t_sector_hit_rate.pct"),
            "occupancy_pct": wavg("sm__warps_active.avg.pct_of_peak_sustained_active"),
            "stall_barrier_pct": wavg("smsp__warp_issue_stalled_barrier_per_warp_active.pct"),
            "stall_long_sb_pct": wavg("smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct"),
            "sample_kernels": sorted(set(kn.split("(")[0].split("::")[-1] for _, kn, _ in agg_launches)),
        }
    return summary


def main():
    with open(BENCH_FILE, "r", encoding="utf-8") as f:
        bench_text = f.read()
    recs = parse_kv_blocks(bench_text)

    # 1. Check V1c verification
    v1c_verifies = [r for r in recs if r["_section"] == "VERIFY V1C (0-DIFF)"]
    print("=== V1C 0-DIFF VERIFICATION ===")
    for r in v1c_verifies:
        diffs = {k: v for k, v in r.items() if k.startswith("diff_")}
        print(f"  {r.get('width')}x{r.get('height')} D={r.get('D')}: {diffs}")

    empty_launch = [r for r in recs if r["_section"] == "EMPTY LAUNCH"]
    empty_us = empty_launch[0]["empty_launch_us"] if empty_launch else 1.98
    print(f"\nEmpty kernel launch: {empty_us:.3f} us")

    # 2. Ablation suites
    ablation = defaultdict(dict)
    for r in recs:
        if r["_section"].startswith("ABLATION SUITE"):
            m = re.search(r"dataset=(\S+)", r["_section"])
            ds = m.group(1)
            ver = r["version"]
            ablation[ds][ver] = r

    print("\n=== ABLATION SUMMARY (motorcycle_half D=128) ===")
    order = ["v1a", "v1b", "v1c", "v2a", "v2b", "v2c", "v3", "v3c", "libsgm"]
    for ds in ["cones", "teddy", "motorcycle_half", "motorcycle_full"]:
        print(f"\nDataset: {ds}")
        print(f"{'Ver':<8} {'Mem(MB)':>9} {'AggH(ms)':>9} {'AggVD(ms)':>10} {'AggTot(ms)':>11} {'Full(ms)':>9} {'GUpd/s':>8} {'Bad2WTA%':>9} {'Bad2LR%':>8}")
        for v in order:
            if v not in ablation[ds]:
                continue
            r = ablation[ds][v]
            mem_mb = r.get("gpu_mem_bytes", 0) / (1024 * 1024)
            ah = r.get("agg_horiz_median_ms", float("nan"))
            avd = r.get("agg_vert_diag_median_ms", float("nan"))
            at = r.get("agg_total_median_ms", float("nan"))
            fp = r.get("full_pipeline_median_ms", float("nan"))
            gup = r.get("throughput_g_updates_per_s", r.get("pipeline_g_updates_per_s", float("nan")))
            bw = r.get("bad2_wta_pct", float("nan"))
            bl = r.get("bad2_lr_pct", float("nan"))
            print(f"{v:<8} {mem_mb:9.1f} {ah:9.3f} {avd:10.3f} {at:11.3f} {fp:9.3f} {gup:8.1f} {bw:9.2f} {bl:8.2f}")

    # 3. Parameter sweep
    sweep = {}
    for r in recs:
        if r["_section"].startswith("V2B PARAMETER SWEEP"):
            sweep[(r["K"], r["Wb"])] = r
    print("\n=== V2B SWEEP agg_vert_diag_median_ms (motorcycle_half D=128) ===")
    Ks = [1, 2, 4, 8, 16]
    Wbs = [4, 8, 9, 16, 32, 64]
    print("K\\Wb  " + " ".join(f"{wb:>8}" for wb in Wbs))
    for k in Ks:
        vals = [f"{sweep[(k, wb)]['agg_vert_diag_median_ms']:8.2f}" if (k, wb) in sweep else "     N/A" for wb in Wbs]
        print(f"K={k:<3} " + " ".join(vals))

    # 4. 4-path vs 8-path tradeoff
    tradeoff = {}
    for r in recs:
        if r["_section"] == "4-PATH VS 8-PATH TRADEOFF":
            m = re.search(r"dataset=(\S+) version=(\S+) paths=(\d+)", r["_subtag"])
            if m:
                tradeoff[(m.group(1), m.group(2), int(m.group(3)))] = r
    print("\n=== 4-PATH VS 8-PATH TRADEOFF ===")
    for (ds, ver, p), r in sorted(tradeoff.items()):
        print(f"  {ds:<16} {ver:<4} {p}p: agg={r['agg_total_median_ms']:.3f}ms full={r['full_pipeline_median_ms']:.3f}ms bad2_wta={r['bad2_wta_pct']:.2f}% bad2_lr={r['bad2_lr_pct']:.2f}%")

    # 5. NCU summary
    ncu = parse_ncu_file(NCU_FILE)
    print("\n=== NCU HARDWARE PROFILING SUMMARY (motorcycle_half D=128, Agg Kernels) ===")
    print(f"{'Tag':<14} {'DRAM%':>7} {'SM%':>7} {'L2Hit%':>8} {'Occ%':>7} {'StallBar%':>10} {'StallLSB%':>10} {'EstDRAM(GB)':>12}")
    # RTX 5090 GDDR7 peak bandwidth = 1792 GB/s
    PEAK_BW_GBS = 1792.0
    ncu_to_ablation = {
        "v1a": ("v1a", None),
        "v1b": ("v1b", None),
        "v1c": ("v1c", None),
        "v2a_wb4": ("v2a", None),
        "v2b_k4_wb9": ("v2b", (4, 9)),
        "v2b_k8_wb32": ("v2b", (8, 32)),
        "v2c": ("v2c", None),
        "v3_k8_wb32": ("v3", (8, 32)),
        "v3c": ("v3c", None),
        "libsgm": ("libsgm", None),
    }
    for tag, d in ncu.items():
        ver, sw = ncu_to_ablation.get(tag, (None, None))
        if sw and sw in sweep:
            agg_ms = sweep[sw]["agg_total_median_ms"]
        elif ver and ver in ablation["motorcycle_half"]:
            agg_ms = ablation["motorcycle_half"][ver].get("agg_total_median_ms", ablation["motorcycle_half"][ver]["full_pipeline_median_ms"])
        else:
            agg_ms = d["profiled_agg_ms"]
        est_dram_gb = (d["dram_pct"] / 100.0) * PEAK_BW_GBS * (agg_ms * 1e-3)
        d["est_dram_gb"] = est_dram_gb
        print(f"{tag:<14} {d['dram_pct']:7.2f} {d['sm_pct']:7.2f} {d['l2_hit_pct']:8.2f} {d['occupancy_pct']:7.2f} {d['stall_barrier_pct']:10.2f} {d['stall_long_sb_pct']:10.2f} {est_dram_gb:12.2f}")

    # ===================== PLOTTING =====================
    plt.rcParams.update({
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.labelsize": 10.5,
        "legend.fontsize": 9,
        "axes.grid": True,
        "grid.alpha": 0.3,
        "figure.dpi": 150,
    })

    # --- FIG 1: Ablation Execution Time (Stacked Breakdown) ---
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2))
    vers_plot = ["v1a", "v1b", "v1c", "v2a", "v2b", "v2c", "v3", "v3c", "libsgm"]
    labels = ["V1a\n4B/4B", "V1b\n1B/2B", "V1c\nNo-C 8p", "V2a\nK=1", "V2b\n8x32", "V2c\nCoop", "V3\nNo-C\nV2b", "V3c\nNo-C\nCoop", "libSGM\n8-Stream"]
    for ax, ds, title in [
        (axes[0], "motorcycle_half", "Motorcycle Half (1482x1000, D=128)"),
        (axes[1], "motorcycle_full", "Motorcycle Full (2964x2000, D=256)"),
    ]:
        x = np.arange(len(vers_plot))
        c_ms = [ablation[ds][v].get("census_ms", 0) + ablation[ds][v].get("cost_ms", 0) if v != "libsgm" else 0 for v in vers_plot]
        ah_ms = [ablation[ds][v].get("agg_horiz_median_ms", 0) if v != "libsgm" else 0 for v in vers_plot]
        avd_ms = [ablation[ds][v].get("agg_vert_diag_median_ms", 0) if v != "libsgm" else 0 for v in vers_plot]
        wta_ms = [ablation[ds][v].get("wta_lr_ms", 0) if v != "libsgm" else 0 for v in vers_plot]
        lib_ms = [ablation[ds][v]["full_pipeline_median_ms"] if v == "libsgm" else 0 for v in vers_plot]

        b1 = np.array(c_ms)
        b2 = b1 + np.array(ah_ms)
        b3 = b2 + np.array(avd_ms)
        ax.bar(x, c_ms, color="#6c757d", label="Census + Cost")
        ax.bar(x, ah_ms, bottom=b1, color="#2b8cbe", label="Agg Horiz (2 paths)")
        ax.bar(x, avd_ms, bottom=b2, color="#e66101", label="Agg Vert+Diag (6 paths)")
        ax.bar(x, wta_ms, bottom=b3, color="#5e3c99", label="WTA + L-R Check")
        ax.bar(x, lib_ms, color="#1b9e77", label="libSGM (Full Pipeline)")

        for i, v in enumerate(vers_plot):
            tot = ablation[ds][v]["full_pipeline_median_ms"]
            ax.text(i, tot + max(ablation[ds]["v2b"]["full_pipeline_median_ms"], 1) * 0.015,
                    f"{tot:.1f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=8)
        ax.set_ylabel("GPU Full Pipeline Time (ms, median of 20)")
        ax.set_title(title)
        ax.set_ylim(0, max(ablation[ds][v]["full_pipeline_median_ms"] for v in vers_plot) * 1.15)
    axes[0].legend(loc="upper left", frameon=True)
    fig.suptitle("Figure 1: GPU Ablation Study - Stage Breakdown on RTX 5090 (8 Paths)", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig1_ablation_time.png"), dpi=300)
    plt.close(fig)

    # --- FIG 2: GPU Memory Usage ---
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))
    mem_vers = ["v1a", "v1b", "v2a", "v2b", "v2c", "v1c", "v3", "v3c"]
    mem_labels = ["V1a\n(4B/4B)", "V1b\n(1B/2B)", "V2a\n(K=1)", "V2b\n(8x32)", "V2c\n(Coop)", "V1c\n(No-C 8p)", "V3\n(No-C V2b)", "V3c\n(No-C Coop)"]
    colors = ["#d73027", "#4575b4", "#74add1", "#74add1", "#74add1", "#1a9850", "#66bd63", "#66bd63"]
    for ax, ds, title in [
        (axes[0], "motorcycle_half", "Motorcycle Half (1482x1000, D=128)"),
        (axes[1], "motorcycle_full", "Motorcycle Full (2964x2000, D=256)"),
    ]:
        vals = [ablation[ds][v]["gpu_mem_bytes"] / (1024**3) for v in mem_vers]
        x = np.arange(len(mem_vers))
        ax.bar(x, vals, color=colors)
        for i, val in enumerate(vals):
            ax.text(i, val + max(vals) * 0.02, f"{val:.2f} GB", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(mem_labels, fontsize=8.5)
        ax.set_ylabel("GPU Memory Allocated (GB)")
        ax.set_title(title)
        ax.set_ylim(0, max(vals) * 1.18)
    fig.suptitle("Figure 2: GPU Memory Reduction Across Optimizations (-61% Compact, -32% On-the-Fly Cost)", fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig2_ablation_memory.png"), dpi=300)
    plt.close(fig)

    # --- FIG 3: V2b Parameter Sweep (K x Wb) ---
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.0))
    # Left: line chart vs K for each Wb
    palette = ["#1b9e77", "#d95f02", "#7570b3", "#e7298a", "#66a61e", "#e6ab02"]
    for idx, wb in enumerate(Wbs):
        yvals = [sweep[(k, wb)]["agg_vert_diag_median_ms"] for k in Ks]
        nblocks = (1482 + wb - 1) // wb
        axes[0].plot(Ks, yvals, marker="o", linewidth=2, color=palette[idx],
                     label=f"Wb={wb} ({nblocks} blks)")
    v1b_vd = ablation["motorcycle_half"]["v1b"]["agg_vert_diag_median_ms"]
    axes[0].axhline(v1b_vd, color="black", linestyle="--", linewidth=1.8, label=f"V1b 6-pass ({v1b_vd:.2f} ms)")
    axes[0].set_xticks(Ks)
    axes[0].set_xlabel("Rows per Kernel Launch (K)")
    axes[0].set_ylabel("Vert+Diag Aggregation Time (ms)")
    axes[0].set_title("Launch Overhead vs Halo Recomputation vs SM Starvation")
    axes[0].legend(loc="upper right", fontsize=8)

    # Right: heatmap of K x Wb
    mat = np.array([[sweep[(k, wb)]["agg_vert_diag_median_ms"] for wb in Wbs] for k in Ks])
    im = axes[1].imshow(mat, cmap="YlOrRd", aspect="auto")
    axes[1].set_xticks(range(len(Wbs)))
    axes[1].set_xticklabels([f"Wb={wb}\n({(1482+wb-1)//wb} blk)" for wb in Wbs], fontsize=8.5)
    axes[1].set_yticks(range(len(Ks)))
    axes[1].set_yticklabels([f"K={k}\n({2*((1000+k-1)//k)} lnch)" for k in Ks], fontsize=8.5)
    for i in range(len(Ks)):
        for j in range(len(Wbs)):
            val = mat[i, j]
            txt_color = "white" if val > 22 else "black"
            axes[1].text(j, i, f"{val:.2f}", ha="center", va="center", color=txt_color, fontsize=9, fontweight="bold")
    axes[1].set_title("Vert+Diag Time Heatmap (ms) on 170-SM RTX 5090")
    fig.colorbar(im, ax=axes[1], label="ms")
    fig.suptitle("Figure 3: V2b Tiling Tradeoff (Motorcycle Half 1482x1000, D=128, RTX 5090 = 170 SMs)", fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig3_v2b_sweep.png"), dpi=300)
    plt.close(fig)

    # --- FIG 4: Resolution Scaling (Throughput G-updates/s) ---
    fig, ax = plt.subplots(figsize=(9.5, 5.0))
    datasets_scale = ["cones", "motorcycle_half", "motorcycle_full"]
    ds_labels = ["Cones\n450x375, D=64\n(10.8M cells)", "Motorcycle Half\n1482x1000, D=128\n(189.7M cells)", "Motorcycle Full\n2964x2000, D=256\n(1.52B cells)"]
    scale_vers = [
        ("v1a", "V1a (4B/4B)", "#d73027", "s"),
        ("v1b", "V1b (1B/2B)", "#4575b4", "o"),
        ("v1c", "V1c (No-C 8p)", "#1a9850", "^"),
        ("v2b", "V2b (K=8, Wb=32)", "#fdae61", "D"),
        ("v2c", "V2c (Coop)", "#7570b3", "v"),
        ("libsgm", "libSGM (Full Pipe)", "#000000", "*"),
    ]
    xs = np.arange(len(datasets_scale))
    for ver, lbl, col, mk in scale_vers:
        ys = []
        for ds in datasets_scale:
            r = ablation[ds][ver]
            ys.append(r.get("throughput_g_updates_per_s", r.get("pipeline_g_updates_per_s", 0)))
        ax.plot(xs, ys, marker=mk, markersize=8, linewidth=2.2, color=col, label=lbl)
        for xi, yi in zip(xs, ys):
            ax.annotate(f"{yi:.0f}", (xi, yi), textcoords="offset points", xytext=(0, 6), ha="center", fontsize=8)
    ax.set_xticks(xs)
    ax.set_xticklabels(ds_labels)
    ax.set_ylabel("Effective Throughput (G-updates / sec)")
    ax.set_title("Figure 4: Scaling Across Image Resolutions (L2-Resident Small vs DRAM-Bound Large)")
    ax.legend(loc="upper left", ncol=2)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig4_resolution_scaling.png"), dpi=300)
    plt.close(fig)

    # --- FIG 5: Nsight Compute Hardware Bottleneck Breakdown ---
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.0))
    ncu_tags = ["v1a", "v1b", "v1c", "v2a_wb4", "v2b_k4_wb9", "v2b_k8_wb32", "v2c", "v3c", "libsgm"]
    ncu_labels = ["V1a", "V1b", "V1c", "V2a\nK1W4", "V2b\nK4W9", "V2b\nK8W32", "V2c\nCoop", "V3c\nCoop", "libSGM*\n(1/8 str)"]
    x = np.arange(len(ncu_tags))
    w = 0.26
    dram_p = [ncu[t]["dram_pct"] for t in ncu_tags]
    sm_p = [ncu[t]["sm_pct"] for t in ncu_tags]
    occ_p = [ncu[t]["occupancy_pct"] for t in ncu_tags]
    axes[0].bar(x - w, dram_p, width=w, color="#d95f02", label="DRAM Throughput (% Peak)")
    axes[0].bar(x, sm_p, width=w, color="#1b9e77", label="SM Compute (% Peak)")
    axes[0].bar(x + w, occ_p, width=w, color="#7570b3", label="Active Warps / Occupancy (%)")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(ncu_labels, fontsize=8.5)
    axes[0].set_ylabel("Hardware Utilization (% of Peak)")
    axes[0].set_title("Compute vs Memory Throughput & Occupancy")
    axes[0].set_ylim(0, 105)
    axes[0].legend(loc="upper right", fontsize=8.5)

    l2_p = [ncu[t]["l2_hit_pct"] for t in ncu_tags]
    bar_p = [ncu[t]["stall_barrier_pct"] for t in ncu_tags]
    lsb_p = [ncu[t]["stall_long_sb_pct"] for t in ncu_tags]
    axes[1].bar(x - w, l2_p, width=w, color="#2b8cbe", label="L2 Cache Hit Rate (%)")
    axes[1].bar(x, bar_p, width=w, color="#e31a1c", label="Warp Stall: Barrier (%)")
    axes[1].bar(x + w, lsb_p, width=w, color="#fd8d3c", label="Warp Stall: Long Scoreboard (%)")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(ncu_labels, fontsize=8.5)
    axes[1].set_ylabel("Percentage (%)")
    axes[1].set_title("L2 Cache Hit Rate & Primary Warp Stall Reasons")
    axes[1].set_ylim(0, 115)
    axes[1].legend(loc="upper left", fontsize=8.5)
    fig.suptitle("Figure 5: NVIDIA Nsight Compute (ncu) Profiling on RTX 5090 (Motorcycle Half, D=128)", fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig5_ncu_bottleneck.png"), dpi=300)
    plt.close(fig)

    # --- FIG 6: 4-path vs 8-path Tradeoff & CPU vs GPU Speedup ---
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.8))
    # Left: 4p vs 8p on Motorcycle Half (V1b & V1c)
    for ver, col, mk, offset_xy in [("v1b", "#4575b4", "o", (8, 10)), ("v1c", "#1a9850", "^", (-45, -26))]:
        pts_t = [tradeoff[("motorcycle_half", ver, p)]["full_pipeline_median_ms"] for p in (4, 8)]
        pts_e = [tradeoff[("motorcycle_half", ver, p)]["bad2_wta_pct"] for p in (4, 8)]
        axes[0].plot(pts_t, pts_e, marker=mk, markersize=10, linewidth=2.2, color=col, label=f"{ver.upper()} (Motorcycle Half)")
        for p, tx, ey in zip((4, 8), pts_t, pts_e):
            axes[0].annotate(f"{ver.upper()} {p}p\n({tx:.2f}ms, {ey:.2f}%)", (tx, ey),
                             textcoords="offset points", xytext=offset_xy, fontsize=8.5)
    axes[0].set_xlabel("GPU Full Pipeline Time (ms)")
    axes[0].set_ylabel("WTA Bad-2px Error Rate (%)")
    axes[0].set_title("Accuracy vs Speed: 4-Path vs 8-Path")
    axes[0].set_xlim(2.5, 9.5)
    axes[0].set_ylim(15.0, 18.0)
    axes[0].legend(loc="upper right")

    # Right: Cross-architecture comparison (log scale) on Motorcycle Half
    arch_names = ["CPU V0\n(1T Scalar)", "CPU V4\n(1T AVX-512)", "CPU V4\n(8T AVX-512)", "GPU V1a\n(4B/4B)", "GPU V1b\n(1B/2B)", "GPU V1c\n(No-C 8p)", "libSGM\n(RTX 5090)"]
    arch_ms = [
        3647.74,  # V0 total_ms from M1
        1242.86,  # V4 1T total_ms
        552.15,   # V4 8T total_ms
        ablation["motorcycle_half"]["v1a"]["full_pipeline_median_ms"],
        ablation["motorcycle_half"]["v1b"]["full_pipeline_median_ms"],
        ablation["motorcycle_half"]["v1c"]["full_pipeline_median_ms"],
        ablation["motorcycle_half"]["libsgm"]["full_pipeline_median_ms"],
    ]
    arch_cols = ["#999999", "#636363", "#252525", "#d73027", "#4575b4", "#1a9850", "#1b9e77"]
    x2 = np.arange(len(arch_names))
    axes[1].bar(x2, arch_ms, color=arch_cols)
    axes[1].set_yscale("log")
    axes[1].set_xticks(x2)
    axes[1].set_xticklabels(arch_names, fontsize=8)
    axes[1].set_ylabel("Total Execution Time (ms, log scale)")
    axes[1].set_title("Cross-Architecture Speedup (EPYC 9654 vs RTX 5090)")
    axes[1].set_ylim(1, 12000)
    for i, val in enumerate(arch_ms):
        spd = 3647.74 / val
        axes[1].text(i, val * 1.18, f"{val:.1f}ms\n({spd:.1f}x)", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    fig.suptitle("Figure 6: Quality-Speed Tradeoff (4p vs 8p) & End-to-End CPU vs GPU Comparison", fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig6_tradeoff_and_cpu.png"), dpi=300)
    plt.close(fig)

    # Copy figures into artifact directory so they can be embedded in markdown report!
    for fn in os.listdir(FIG_DIR):
        if fn.endswith(".png"):
            shutil.copy2(os.path.join(FIG_DIR, fn), os.path.join(ARTIFACT_DIR, fn))
    print(f"\nSaved 6 figures to {FIG_DIR} and copied to artifact directory.")


if __name__ == "__main__":
    main()
