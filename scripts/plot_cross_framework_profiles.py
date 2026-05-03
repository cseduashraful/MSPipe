#!/usr/bin/env python3
import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import matplotlib.pyplot as plt
import pandas as pd


def metric_avg(v: Any) -> Optional[float]:
    if isinstance(v, dict):
        x = v.get("avg")
        return float(x) if x is not None else None
    if isinstance(v, (int, float)):
        return float(v)
    return None


def avg(vals: List[Optional[float]]) -> Optional[float]:
    vals = [v for v in vals if v is not None]
    if not vals:
        return None
    return sum(vals) / len(vals)


def from_step_records(rank_summary: Dict[str, Any], key: str) -> Optional[float]:
    records = rank_summary.get("step_records")
    if not isinstance(records, list) or len(records) == 0:
        return None
    active = [r for r in records if r.get("phase") == "active"]
    rows = active if active else records
    vals = [r.get(key) for r in rows if isinstance(r.get(key), (int, float))]
    return avg(vals)


def load_run(summary_path: Path, framework: str) -> Dict[str, Any]:
    s = json.loads(summary_path.read_text())
    ranks = s.get("ranks") if isinstance(s.get("ranks"), list) else [s]
    root = s if "model" in s else ranks[0]

    def stage_avg(stage: str) -> Optional[float]:
        top = metric_avg(((s.get("stage_time_sec") or {}).get(stage)))
        if top is not None:
            return top
        vals = []
        for r in ranks:
            v = metric_avg(((r.get("stage_time_sec") or {}).get(stage)))
            if v is None:
                v = from_step_records(r, f"{stage}_sec")
            vals.append(v)
        return avg(vals)

    step_time = metric_avg(s.get("step_time_sec"))
    if step_time is None:
        step_time = avg([metric_avg(r.get("step_time_sec")) or from_step_records(r, "wall_time_sec") for r in ranks])

    throughput = metric_avg(s.get("throughput_samples_per_sec"))
    if throughput is None:
        throughput = avg([metric_avg(r.get("throughput_samples_per_sec")) or from_step_records(r, "throughput_samples_per_sec") for r in ranks])

    peak_alloc = metric_avg(s.get("peak_allocated_bytes"))
    if peak_alloc is None:
        vals = [((r.get("cuda_memory") or {}).get("peak_allocated_bytes")) for r in ranks]
        vals = [float(v) for v in vals if isinstance(v, (int, float))]
        peak_alloc = max(vals) if vals else None

    peak_res = metric_avg(s.get("peak_reserved_bytes"))
    if peak_res is None:
        vals = [((r.get("cuda_memory") or {}).get("peak_reserved_bytes")) for r in ranks]
        vals = [float(v) for v in vals if isinstance(v, (int, float))]
        peak_res = max(vals) if vals else None

    gpu_load = metric_avg(s.get("gpu_load_pct"))
    if gpu_load is None:
        gpu_load = avg([metric_avg((r.get("gpu_monitor") or {}).get("avg_load_pct")) for r in ranks])

    gpu_mem_util = metric_avg(s.get("gpu_memory_util_pct"))
    if gpu_mem_util is None:
        gpu_mem_util = avg([metric_avg((r.get("gpu_monitor") or {}).get("avg_memory_util_pct")) for r in ranks])

    return {
        "framework": framework,
        "model": root.get("model"),
        "dataset": root.get("dataset"),
        "cache": root.get("cache", "LRUCache"),
        "world_size": int(root.get("world_size", 1)),
        "batch_size": int(root.get("batch_size", 0)),
        "edge_cache_ratio": float(root.get("edge_cache_ratio", 0.0)),
        "node_cache_ratio": float(root.get("node_cache_ratio", 0.0)),
        "step_time_sec": step_time,
        "throughput": throughput,
        "peak_allocated_gib": (peak_alloc / (1024 ** 3)) if peak_alloc is not None else None,
        "peak_reserved_gib": (peak_res / (1024 ** 3)) if peak_res is not None else None,
        "gpu_load_pct": gpu_load,
        "gpu_mem_util_pct": gpu_mem_util,
        "sampling_sec": stage_avg("sampling"),
        "feature_fetch_sec": stage_avg("feature_fetch"),
        "memory_fetch_sec": stage_avg("memory_fetch"),
        "memory_update_sec": stage_avg("memory_update"),
        "memory_write_back_sec": stage_avg("memory_write_back"),
        "model_forward_sec": stage_avg("model_forward"),
        "loss_backward_optimizer_sec": stage_avg("loss_backward_optimizer"),
        "summary_path": str(summary_path),
    }


def discover(profile_dir: Path) -> List[Path]:
    out = []
    for run_dir in sorted(profile_dir.iterdir()):
        if not run_dir.is_dir():
            continue
        agg = run_dir / "summary_all_ranks.json"
        rank0 = run_dir / "rank0" / "summary.json"
        if agg.exists():
            out.append(agg)
        elif rank0.exists():
            out.append(rank0)
    return out


def make_plot(df: pd.DataFrame, y: str, ylabel: str, title: str, out: Path):
    plt.figure(figsize=(8, 5))
    for fw, g in sorted(df.groupby("framework")):
        g = g.sort_values("batch_size")
        plt.plot(g["batch_size"], g[y], marker="o", label=fw)
    plt.xscale("log", base=2)
    plt.xlabel("Batch size")
    plt.ylabel(ylabel)
    plt.title(title)
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out)
    plt.close()


def main():
    ap = argparse.ArgumentParser(description="Compare DistTGL/GNNFlow/MSPipe profile summaries")
    ap.add_argument("--disttgl-profiles", type=Path,
                    default=Path("/work/pi_mserafini_umass_edu/ashraful/disgnn/disttgl/profiles"))
    ap.add_argument("--gnnflow-profiles", type=Path,
                    default=Path("/work/pi_mserafini_umass_edu/ashraful/disgnn/GNNFlow/profiles"))
    ap.add_argument("--mspipe-profiles", type=Path,
                    default=Path("/work/pi_mserafini_umass_edu/ashraful/disgnn/MSPipe/profiles"))
    ap.add_argument("--model", default="TGN")
    ap.add_argument("--dataset", default="REDDIT")
    ap.add_argument("--world-size", type=int, default=4)
    ap.add_argument("--output-dir", type=Path,
                    default=Path("/work/pi_mserafini_umass_edu/ashraful/disgnn/MSPipe/profiles/plots"))
    args = ap.parse_args()

    rows = []
    for fw, pdir in [("DistTGL", args.disttgl_profiles),
                     ("GNNFlow", args.gnnflow_profiles),
                     ("MSPipe", args.mspipe_profiles)]:
        if not pdir.exists():
            continue
        for sp in discover(pdir):
            try:
                rows.append(load_run(sp, fw))
            except Exception:
                continue

    if not rows:
        raise SystemExit("No profile summaries found")

    df = pd.DataFrame(rows)
    df = df[(df.model == args.model) & (df.dataset == args.dataset) & (df.world_size == args.world_size)]
    if df.empty:
        raise SystemExit("No matching rows after filters")

    # keep latest run per (framework,batch)
    df = df.sort_values("summary_path").groupby(["framework", "batch_size"], as_index=False).tail(1)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    prefix = f"compare_{args.model}_{args.dataset}_ws{args.world_size}"
    df.sort_values(["framework", "batch_size"]).to_csv(args.output_dir / f"{prefix}.csv", index=False)

    make_plot(df, "throughput", "samples/s", "Throughput vs Batch Size", args.output_dir / f"{prefix}_throughput.pdf")
    make_plot(df, "step_time_sec", "sec", "Step Time vs Batch Size", args.output_dir / f"{prefix}_step_time.pdf")
    make_plot(df, "peak_allocated_gib", "GiB", "Peak Allocated vs Batch Size", args.output_dir / f"{prefix}_peak_alloc.pdf")
    make_plot(df, "gpu_mem_util_pct", "%", "Avg GPU Memory Util vs Batch Size", args.output_dir / f"{prefix}_gpu_mem_util.pdf")

    # stage breakdown at largest common batch
    common = None
    batches_by_fw = [set(g.batch_size.tolist()) for _, g in df.groupby("framework")]
    if batches_by_fw:
        common_set = set.intersection(*batches_by_fw)
        if common_set:
            common = max(common_set)
    if common is not None:
        stage_cols = [
            "sampling_sec", "feature_fetch_sec", "memory_fetch_sec", "memory_update_sec",
            "memory_write_back_sec", "model_forward_sec", "loss_backward_optimizer_sec"
        ]
        dd = df[df.batch_size == common].copy()
        dd = dd.set_index("framework")[stage_cols]
        dd.plot(kind="bar", stacked=True, figsize=(9, 5))
        plt.ylabel("sec")
        plt.title(f"Stage Breakdown @ batch={common}")
        plt.tight_layout()
        plt.savefig(args.output_dir / f"{prefix}_stage_breakdown_bs{common}.pdf")
        plt.close()

    print(f"Wrote comparison CSV/plots to: {args.output_dir}")


if __name__ == "__main__":
    main()
