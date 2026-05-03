import argparse
import contextlib
import json
import logging
import math
import os
import random
import statistics
import threading
import time
from typing import Any, Dict, List, Optional

import GPUtil
import numpy as np
import torch
import torch.distributed
import torch.nn
import torch.nn.parallel
import torch.utils.data
from sklearn.metrics import average_precision_score, roc_auc_score
from torch.utils.data import BatchSampler, SequentialSampler
from tqdm import tqdm
try:
    from torch.profiler import (ProfilerActivity, profile as torch_profile,
                                record_function,
                                schedule as profiler_schedule,
                                tensorboard_trace_handler)
except ImportError:
    ProfilerActivity = None
    torch_profile = None
    profiler_schedule = None
    tensorboard_trace_handler = None

    def record_function(_name):
        return contextlib.nullcontext()

import gnnflow.cache as caches
from gnnflow.config import get_default_config
from gnnflow.data import (DistributedBatchSampler, EdgePredictionDataset,
                          RandomStartBatchSampler, default_collate_ndarray)
from gnnflow.models.dgnn import DGNN
from gnnflow.models.gat import GAT
from gnnflow.models.graphsage import SAGE
from gnnflow.models.apan import APAN
from gnnflow.models.jodie import JODIE
from gnnflow.temporal_sampler import TemporalSampler
from gnnflow.utils import (DstRandEdgeSampler, EarlyStopMonitor, NegLinkSampler, allocate_pinned_memory_buffers,
                           build_dynamic_graph, get_pinned_buffers,
                           get_project_root_dir, load_dataset, load_feat, load_most_similar,
                           mfgs_to_cuda, node_to_dgl_blocks)

datasets = ['REDDIT', 'GDELT', 'LASTFM', 'MAG', 'MOOC', 'WIKI']
model_names = ['TGN', 'TGAT', 'DySAT', 'GRAPHSAGE', 'GAT', 'APAN', 'JODIE']
cache_names = sorted(name for name in caches.__dict__
                     if not name.startswith("__")
                     and callable(caches.__dict__[name]))

parser = argparse.ArgumentParser()
parser.add_argument("--model", choices=model_names, required=True,
                    help="model architecture" + '|'.join(model_names))
parser.add_argument("--data", choices=datasets, required=True,
                    help="dataset:" + '|'.join(datasets))
parser.add_argument("--epoch", help="maximum training epoch",
                    type=int, default=1)
parser.add_argument("--lr", help='learning rate', type=float, default=0.0001)
parser.add_argument("--num-workers", help="num workers for dataloaders",
                    type=int, default=8)
parser.add_argument("--num-chunks", help="number of chunks for batch sampler",
                    type=int, default=8)
parser.add_argument("--print-freq", help="print frequency",
                    type=int, default=100)
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--ingestion-batch-size", type=int, default=1000,
                    help="ingestion batch size")

# optimization
parser.add_argument("--cache", choices=cache_names, help="feature cache:" +
                    '|'.join(cache_names))
parser.add_argument("--edge-cache-ratio", type=float, default=0,
                    help="cache ratio for edge feature cache")
parser.add_argument("--node-cache-ratio", type=float, default=0,
                    help="cache ratio for node feature cache")
parser.add_argument("--snapshot-time-window", type=float, default=0,
                    help="time window for sampling")
parser.add_argument("--batch-size", type=int, default=None,
                    help="override the model default batch size")
parser.add_argument("--profile", action="store_true",
                    help="enable torch profiler during training")
parser.add_argument("--profile-only", action="store_true",
                    help="run only enough training steps to collect profiling data")
parser.add_argument("--profile-dir", type=str, default=None,
                    help="directory for profiler traces and summaries")
parser.add_argument("--profile-wait", type=int, default=1,
                    help="number of initial steps to skip before profiler warmup")
parser.add_argument("--profile-warmup", type=int, default=1,
                    help="number of profiler warmup steps")
parser.add_argument("--profile-active", type=int, default=6,
                    help="number of active profiler steps per cycle")
parser.add_argument("--profile-repeat", type=int, default=1,
                    help="number of profiler schedule cycles to run")
parser.add_argument("--profile-row-limit", type=int, default=50,
                    help="row limit for profiler summary tables")
parser.add_argument("--profile-gpu-sample-interval", type=float, default=0.2,
                    help="seconds between GPU utilization samples during profiling")
parser.add_argument("--profile-with-stack", action="store_true",
                    help="record stack traces in torch profiler output")
parser.add_argument("--profile-with-flops", action="store_true",
                    help="record FLOPs estimates in torch profiler output")
parser.add_argument("--profile-export-memory-timeline", action="store_true",
                    help="export a memory timeline if supported by the installed torch profiler")
parser.add_argument("--profile-record-shapes", dest="profile_record_shapes",
                    action="store_true",
                    help="record operator input shapes in torch profiler output")
parser.add_argument("--no-profile-record-shapes", dest="profile_record_shapes",
                    action="store_false",
                    help="disable operator shape recording in torch profiler output")
parser.set_defaults(profile_record_shapes=True)

args = parser.parse_args()

if args.profile_only:
    args.profile = True

if args.profile:
    if torch_profile is None:
        raise RuntimeError("torch.profiler is not available in the current torch installation")
    if args.profile_wait < 0 or args.profile_warmup < 0 or \
            args.profile_active <= 0 or args.profile_repeat <= 0:
        raise ValueError("Invalid profiler schedule values")

logging.basicConfig(level=logging.DEBUG)
logging.info(args)

checkpoint_path = os.path.join(get_project_root_dir(),
                               '{}.pt'.format(args.model))


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


set_seed(args.seed)

training = True


def gpu_load():
    global training
    time.sleep(5)
    while True:
        # stop when training is done
        # use a global variable to stop the thread
        if not training:
            break
        gpus = GPUtil.getGPUs()
        avg_load = sum([gpu.load for gpu in gpus]) / len(gpus)
        logging.info("GPU load: {:.2f}%".format(avg_load * 100))
        time.sleep(1)


def percentile(values: List[float], value: float) -> Optional[float]:
    if len(values) == 0:
        return None
    ordered = sorted(float(v) for v in values)
    if len(ordered) == 1:
        return ordered[0]
    position = (len(ordered) - 1) * value
    lower = int(math.floor(position))
    upper = int(math.ceil(position))
    if lower == upper:
        return ordered[lower]
    weight = position - lower
    return ordered[lower] * (1 - weight) + ordered[upper] * weight


def get_max_rss_bytes() -> Optional[int]:
    try:
        import resource
    except ImportError:
        return None

    usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    system_name = os.uname().sysname.lower() if hasattr(os, "uname") else ""
    if system_name == "darwin":
        return int(usage)
    return int(usage) * 1024


def sanitize_run_component(value: Any) -> str:
    return ''.join(
        character if character.isalnum() or character in ('-', '_', '.')
        else '-'
        for character in str(value))


def maybe_synchronize(device: torch.device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


class GpuStatsMonitor(threading.Thread):
    def __init__(self, cuda_device_index: int, sample_interval: float):
        super().__init__(daemon=True)
        self._sample_interval = sample_interval
        self._stop_event = threading.Event()
        self._physical_gpu_index = cuda_device_index
        self.samples: List[Dict[str, float]] = []

    def run(self):
        while not self._stop_event.is_set():
            try:
                gpu = next(
                    (gpu for gpu in GPUtil.getGPUs()
                     if gpu.id == self._physical_gpu_index),
                    None)
                if gpu is not None:
                    self.samples.append({
                        "timestamp": time.time(),
                        "load_pct": float(gpu.load) * 100.0,
                        "memory_util_pct": float(gpu.memoryUtil) * 100.0,
                        "memory_used_mb": float(gpu.memoryUsed),
                    })
            except Exception:
                pass
            self._stop_event.wait(self._sample_interval)

    def stop(self):
        self._stop_event.set()

    def summarize(self) -> Dict[str, Optional[float]]:
        if len(self.samples) == 0:
            return {"sample_count": 0, "avg_load_pct": None, "avg_memory_util_pct": None}
        load_values = [sample["load_pct"] for sample in self.samples]
        memory_util_values = [sample["memory_util_pct"] for sample in self.samples]
        memory_used_values = [sample["memory_used_mb"] for sample in self.samples]
        return {
            "sample_count": len(self.samples),
            "avg_load_pct": statistics.mean(load_values),
            "max_load_pct": max(load_values),
            "avg_memory_util_pct": statistics.mean(memory_util_values),
            "max_memory_util_pct": max(memory_util_values),
            "avg_memory_used_mb": statistics.mean(memory_used_values),
            "max_memory_used_mb": max(memory_used_values),
        }


class TrainingProfiler:
    def __init__(self, args, device: torch.device, batch_size: int,
                 setup_metrics: Dict[str, float]):
        self.args = args
        self.device = device
        self.batch_size = batch_size
        self.setup_metrics = setup_metrics
        self.enabled = args.profile
        self.finished = False
        self.started = False
        self.total_steps_seen = 0
        self.step_records: List[Dict[str, Any]] = []
        self.profiler = None
        self.gpu_monitor = None

        if args.profile_dir is None:
            base_profile_dir = os.path.join(get_project_root_dir(), "profiles")
        else:
            base_profile_dir = os.path.abspath(args.profile_dir)
        timestamp = time.strftime("%Y%m%d-%H%M%S")
        run_name = "{}_{}_{}_bs{}_ranks{}_{}".format(
            sanitize_run_component(args.model),
            sanitize_run_component(args.data),
            sanitize_run_component(args.cache or "nocache"),
            batch_size, args.world_size, timestamp)
        self.output_dir = os.path.join(base_profile_dir, run_name)
        self.rank_dir = os.path.join(self.output_dir, "rank{}".format(args.rank))
        self.trace_dir = os.path.join(self.rank_dir, "traces")
        self.summary_path = os.path.join(self.rank_dir, "summary.json")
        self.aggregate_summary_path = os.path.join(self.output_dir, "summary_all_ranks.json")

        cycle_length = args.profile_wait + args.profile_warmup + args.profile_active
        self.total_profile_steps = cycle_length * args.profile_repeat if self.enabled else 0
        if self.enabled:
            os.makedirs(self.trace_dir, exist_ok=True)

    def _phase_for_step(self, step_index: int) -> str:
        cycle_length = self.args.profile_wait + self.args.profile_warmup + self.args.profile_active
        if cycle_length <= 0 or step_index >= self.total_profile_steps:
            return "complete"
        offset = step_index % cycle_length
        if offset < self.args.profile_wait:
            return "wait"
        if offset < self.args.profile_wait + self.args.profile_warmup:
            return "warmup"
        return "active"

    def start(self):
        if not self.enabled or self.started:
            return
        activities = [ProfilerActivity.CPU]
        if self.device.type == "cuda":
            activities.append(ProfilerActivity.CUDA)
            torch.cuda.reset_peak_memory_stats(self.device)
            self.gpu_monitor = GpuStatsMonitor(
                self.device.index if self.device.index is not None else 0,
                self.args.profile_gpu_sample_interval)
            self.gpu_monitor.start()
        self.profiler = torch_profile(
            activities=activities,
            schedule=profiler_schedule(
                wait=self.args.profile_wait,
                warmup=self.args.profile_warmup,
                active=self.args.profile_active,
                repeat=self.args.profile_repeat),
            on_trace_ready=tensorboard_trace_handler(
                self.trace_dir, worker_name="rank{}".format(self.args.rank)),
            record_shapes=self.args.profile_record_shapes,
            profile_memory=True,
            with_stack=self.args.profile_with_stack,
            with_flops=self.args.profile_with_flops)
        self.profiler.start()
        self.started = True

    def begin_step(self, num_samples: int) -> Optional[Dict[str, Any]]:
        if not self.enabled or self.finished:
            return None
        maybe_synchronize(self.device)
        state = {"step_index": self.total_steps_seen,
                 "phase": self._phase_for_step(self.total_steps_seen),
                 "started_at": time.perf_counter(),
                 "num_samples": num_samples}
        return state

    def end_step(self, state: Optional[Dict[str, Any]], stage_durations: Dict[str, float]):
        if not self.enabled or self.finished or state is None:
            return
        maybe_synchronize(self.device)
        wall_time = time.perf_counter() - state["started_at"]
        step_record: Dict[str, Any] = {
            "step_index": int(state["step_index"]),
            "phase": state["phase"],
            "num_samples": int(state["num_samples"]),
            "wall_time_sec": float(wall_time),
            "throughput_samples_per_sec": float(state["num_samples"]) / wall_time if wall_time > 0 else None,
            "cpu_max_rss_bytes": get_max_rss_bytes(),
        }
        for stage_name, duration in stage_durations.items():
            step_record["{}_sec".format(stage_name)] = float(duration)
        self.step_records.append(step_record)
        self.profiler.step()
        self.total_steps_seen += 1
        if self.total_steps_seen >= self.total_profile_steps:
            self.finish()

    def is_complete(self) -> bool:
        return self.finished

    @staticmethod
    def _summarize_values(values: List[float]) -> Dict[str, Optional[float]]:
        numeric_values = [float(value) for value in values if value is not None]
        if len(numeric_values) == 0:
            return {
                "count": 0,
                "avg": None,
                "median": None,
                "min": None,
                "max": None,
                "p95": None,
            }
        return {
            "count": len(numeric_values),
            "avg": statistics.mean(numeric_values),
            "median": statistics.median(numeric_values),
            "min": min(numeric_values),
            "max": max(numeric_values),
            "p95": percentile(numeric_values, 0.95),
        }

    @staticmethod
    def _extract_summary_value(summary: Dict[str, Any], path: List[str]):
        current: Any = summary
        for key in path:
            if not isinstance(current, dict) or key not in current:
                return None
            current = current[key]
        return current

    @classmethod
    def _aggregate_metric(cls, summaries: List[Dict[str, Any]],
                          path: List[str]) -> Dict[str, Optional[float]]:
        values = [cls._extract_summary_value(summary, path) for summary in summaries]
        values = [float(value) for value in values if value is not None]
        if len(values) == 0:
            return {"avg": None, "min": None, "max": None}
        return {
            "avg": statistics.mean(values),
            "min": min(values),
            "max": max(values),
        }

    def _build_summary(self) -> Dict[str, Any]:
        profiled_steps = [step for step in self.step_records if step.get("phase") == "active"]
        if len(profiled_steps) == 0:
            profiled_steps = self.step_records

        stage_names = [
            "sampling",
            "feature_fetch",
            "memory_fetch",
            "memory_update",
            "memory_write_back",
            "model_forward",
            "loss_backward_optimizer",
        ]

        step_summary = self._summarize_values([step["wall_time_sec"] for step in profiled_steps])
        throughput_summary = self._summarize_values([
            step.get("throughput_samples_per_sec") for step in profiled_steps
            if step.get("throughput_samples_per_sec") is not None
        ])
        stage_summaries = {
            stage_name: self._summarize_values([
                step.get("{}_sec".format(stage_name)) for step in profiled_steps
                if step.get("{}_sec".format(stage_name)) is not None
            ])
            for stage_name in stage_names
        }

        summary: Dict[str, Any] = {
            "model": self.args.model,
            "dataset": self.args.data,
            "cache": self.args.cache,
            "edge_cache_ratio": self.args.edge_cache_ratio,
            "node_cache_ratio": self.args.node_cache_ratio,
            "snapshot_time_window": self.args.snapshot_time_window,
            "ingestion_batch_size": self.args.ingestion_batch_size,
            "rank": self.args.rank,
            "world_size": self.args.world_size,
            "device": str(self.device),
            "batch_size": self.batch_size,
            "profile_only": self.args.profile_only,
            "setup_metrics_sec": self.setup_metrics,
            "steps_seen": self.total_steps_seen,
            "profiled_steps": len(profiled_steps),
            "step_time_sec": step_summary,
            "throughput_samples_per_sec": throughput_summary,
            "stage_time_sec": stage_summaries,
            "cpu_memory": {
                "max_rss_bytes": max(
                    [step.get("cpu_max_rss_bytes") for step in profiled_steps
                     if step.get("cpu_max_rss_bytes") is not None],
                    default=None
                )
            },
            "step_records": self.step_records,
            "gpu_monitor": self.gpu_monitor.summarize() if self.gpu_monitor is not None else {},
        }

        if self.device.type == "cuda":
            free_bytes, total_bytes = torch.cuda.mem_get_info(self.device)
            summary["cuda_memory"] = {
                "device_name": torch.cuda.get_device_name(self.device),
                "peak_allocated_bytes": int(torch.cuda.max_memory_allocated(self.device)),
                "peak_reserved_bytes": int(torch.cuda.max_memory_reserved(self.device)),
                "free_bytes_after_profile": int(free_bytes),
                "total_device_bytes": int(total_bytes),
            }
        else:
            summary["cuda_memory"] = {}

        return summary

    def finish(self):
        if not self.enabled or self.finished:
            return
        self.finished = True
        if self.profiler is not None:
            self.profiler.stop()
        if self.gpu_monitor is not None:
            self.gpu_monitor.stop()
            self.gpu_monitor.join(timeout=2.0)

        summary = self._build_summary()
        os.makedirs(self.rank_dir, exist_ok=True)
        with open(self.summary_path, "w", encoding="utf-8") as handle:
            json.dump(summary, handle, indent=2, sort_keys=True)
        if self.args.distributed:
            summaries: List[Optional[Dict[str, Any]]] = [None] * self.args.world_size
            torch.distributed.all_gather_object(summaries, summary)
            if self.args.rank == 0:
                rank_summaries = [item for item in summaries if item is not None]
                stage_time_summary = {}
                for stage_name in (
                        "sampling", "feature_fetch", "memory_fetch",
                        "memory_update", "memory_write_back",
                        "model_forward", "loss_backward_optimizer"):
                    stage_time_summary[stage_name] = self._aggregate_metric(
                        rank_summaries, ["stage_time_sec", stage_name, "avg"])
                setup_time_summary = {}
                for setup_name in (
                        "dataset_load_sec", "graph_build_sec", "graph_ingestion_sec",
                        "feature_load_sec", "model_init_sec", "cache_init_sec"):
                    setup_time_summary[setup_name] = self._aggregate_metric(
                        rank_summaries, ["setup_metrics_sec", setup_name])
                aggregate_summary = {
                    "model": self.args.model,
                    "dataset": self.args.data,
                    "cache": self.args.cache,
                    "edge_cache_ratio": self.args.edge_cache_ratio,
                    "node_cache_ratio": self.args.node_cache_ratio,
                    "snapshot_time_window": self.args.snapshot_time_window,
                    "ingestion_batch_size": self.args.ingestion_batch_size,
                    "batch_size": self.batch_size,
                    "world_size": self.args.world_size,
                    "output_dir": self.output_dir,
                    "setup_metrics_sec": setup_time_summary,
                    "step_time_sec": self._aggregate_metric(
                        rank_summaries, ["step_time_sec", "avg"]),
                    "stage_time_sec": stage_time_summary,
                    "throughput_samples_per_sec": self._aggregate_metric(
                        rank_summaries, ["throughput_samples_per_sec", "avg"]),
                    "peak_allocated_bytes": self._aggregate_metric(
                        rank_summaries, ["cuda_memory", "peak_allocated_bytes"]),
                    "peak_reserved_bytes": self._aggregate_metric(
                        rank_summaries, ["cuda_memory", "peak_reserved_bytes"]),
                    "gpu_load_pct": self._aggregate_metric(
                        rank_summaries, ["gpu_monitor", "avg_load_pct"]),
                    "gpu_memory_util_pct": self._aggregate_metric(
                        rank_summaries, ["gpu_monitor", "avg_memory_util_pct"]),
                    "gpu_memory_used_mb": self._aggregate_metric(
                        rank_summaries, ["gpu_monitor", "avg_memory_used_mb"]),
                    "ranks": rank_summaries,
                }
                with open(self.aggregate_summary_path, "w", encoding="utf-8") as handle:
                    json.dump(aggregate_summary, handle, indent=2, sort_keys=True)

def neg_sample(target_nodes, ts, nodes):
    batch_size = len(target_nodes) // 3
    target_pos = len(target_nodes) * 2 // 3
    num_nodes = len(nodes)
    target_nodes_pos = target_nodes[:target_pos]
    ts_pos = ts[:batch_size]
    dst = target_nodes[target_pos:2 * target_pos]
    neg_sample = None
    for i in range(batch_size):
        temp = np.delete(nodes, np.where(nodes == dst[i]))
        temp = np.reshape(temp, (len(temp), 1))
        if neg_sample is None:
            neg_sample = temp
        else:
            neg_sample = np.hstack([neg_sample, temp])
    num_neg = neg_sample.shape[0]
    neg_sample = neg_sample.flatten('C')
    target_nodes = np.concatenate([target_nodes_pos, neg_sample])
    ts = np.tile(ts_pos, num_neg + 2)
    return target_nodes, ts, num_neg
    


def evaluate(dataloader, sampler, model, criterion, cache, device, nodes=None, num_neg=1):
    model.eval()
    val_losses = list()
    aps = list()
    aucs_mrrs = list()

    with torch.no_grad():
        total_loss = 0
        for target_nodes, ts, eid in dataloader:
            # if nodes is not None:
            #     target_nodes, ts, num_neg = neg_sample(target_nodes, ts, nodes)
            # logging.info('target_nodes: {}'.format(target_nodes.shape))
            # logging.info('target_nodes: {}'.format(ts.shape))
            if sampler is not None:
                model_name = type(model.module).__name__ if args.distributed else type(model).__name__
                if model_name == 'APAN':
                    mfgs = node_to_dgl_blocks(target_nodes, ts)
                    target_pos = len(target_nodes) * 2 // 3
                    block = sampler.sample(
                        target_nodes[:target_pos], ts[:target_pos], reverse=True)[0][0]
                else:
                    mfgs = sampler.sample(target_nodes, ts)
                    block = None
            else:
                mfgs = node_to_dgl_blocks(target_nodes, ts)
                block = None

            mfgs_to_cuda(mfgs, device)
            mfgs = cache.fetch_feature(
                mfgs, eid)

            if args.use_memory:
                b = mfgs[0][0]
                if args.distributed:
                    model.module.memory.prepare_input(b)
                    model.module.last_updated = model.module.memory_updater(b)
                else:
                    model.memory.prepare_input(b)
                    model.last_updated = model.memory_updater(b)

            pred_pos, pred_neg = model(mfgs, neg_samples=num_neg)

            if args.use_memory:
                # NB: no need to do backward here
                # use one function
                if args.distributed:
                    target_edge_feats = cache.target_edge_features.get()
                    model.module.memory.update_mem_mail(
                        **model.module.last_updated, edge_feats=target_edge_feats,
                        neg_sample_ratio=num_neg, block=block)
                else:
                    target_edge_feats = cache.target_edge_features.get()
                    model.memory.update_mem_mail(
                        **model.last_updated, edge_feats=target_edge_feats,
                        neg_sample_ratio=num_neg, block=block)

            total_loss += criterion(pred_pos, torch.ones_like(pred_pos))
            total_loss += criterion(pred_neg, torch.zeros_like(pred_neg))
            y_pred = torch.cat([pred_pos, pred_neg], dim=0).sigmoid().cpu()
            y_true = torch.cat(
                [torch.ones(pred_pos.size(0)),
                 torch.zeros(pred_neg.size(0))], dim=0)
            if num_neg > 1:
                aucs_mrrs.append(torch.reciprocal(torch.sum(pred_pos.squeeze() < pred_neg.squeeze().reshape(num_neg, -1), dim=0) + 1).type(torch.float))
            else:
                aucs_mrrs.append(roc_auc_score(y_true, y_pred))
            aps.append(average_precision_score(y_true, y_pred))

        val_losses.append(float(total_loss))

    ap = float(torch.tensor(aps).mean())
    if num_neg > 1:
        auc_mrr = float(torch.cat(aucs_mrrs).mean())
    else:
        auc_mrr = float(torch.tensor(aucs_mrrs).mean())
    return ap, auc_mrr


def main():
    args.distributed = int(os.environ.get('WORLD_SIZE', 0)) > 1
    if args.distributed:
        args.local_rank = int(os.environ['LOCAL_RANK'])
        args.local_world_size = int(os.environ['LOCAL_WORLD_SIZE'])
        torch.cuda.set_device(args.local_rank)
        torch.distributed.init_process_group('nccl')
        args.rank = torch.distributed.get_rank()
        args.world_size = torch.distributed.get_world_size()
    else:
        args.local_rank = args.rank = 0
        args.local_world_size = args.world_size = 1

    logging.info("rank: {}, world_size: {}".format(args.rank, args.world_size))

    model_config, data_config = get_default_config(args.model, args.data)
    model_config["snapshot_time_window"] = args.snapshot_time_window
    args.use_memory = model_config['use_memory']

    if args.distributed:
        # graph is stored in shared memory
        data_config["mem_resource_type"] = "shared"

    setup_metrics = {
        "dataset_load_sec": 0.0,
        "graph_build_sec": 0.0,
        "graph_ingestion_sec": 0.0,
        "feature_load_sec": 0.0,
        "model_init_sec": 0.0,
        "cache_init_sec": 0.0,
    }

    dataset_load_start = time.perf_counter()
    train_data, val_data, test_data, full_data = load_dataset(args.data)
    setup_metrics["dataset_load_sec"] = time.perf_counter() - dataset_load_start
    train_num_nodes = len(np.unique(np.concatenate(
        (train_data['src'], train_data['dst']))))
    full_num_nodes = len(np.unique(np.concatenate(
        (full_data['src'], full_data['dst']))))
    logging.info("train_num_nodes: {} full_num_nodes: {}".format(
        train_num_nodes, full_num_nodes))
    # train_rand_sampler = NegLinkSampler(train_num_nodes)
    # val_rand_sampler = NegLinkSampler(full_num_nodes)
    # test_rand_sampler = NegLinkSampler(full_num_nodes)
    # train_rand_sampler = DstRandEdgeSampler(
    #     train_data['dst'].to_numpy(dtype=np.int32))
    # val_rand_sampler = DstRandEdgeSampler(
    #     full_data['dst'].to_numpy(dtype=np.int32))
    # test_rand_sampler = DstRandEdgeSampler(
    #     full_data['dst'].to_numpy(dtype=np.int32))
    train_rand_sampler = DstRandEdgeSampler(
        np.concatenate((train_data['src'].to_numpy(dtype=np.int32),
                        train_data['dst'].to_numpy(dtype=np.int32))))
    val_rand_sampler = DstRandEdgeSampler(
        np.concatenate((full_data['src'].to_numpy(dtype=np.int32),
                        full_data['dst'].to_numpy(dtype=np.int32))))
    test_rand_sampler = DstRandEdgeSampler(
        np.concatenate((full_data['src'].to_numpy(dtype=np.int32),
                        full_data['dst'].to_numpy(dtype=np.int32))))

    train_ds = EdgePredictionDataset(train_data, train_rand_sampler)
    val_ds = EdgePredictionDataset(val_data, val_rand_sampler)
    test_ds = EdgePredictionDataset(test_data, test_rand_sampler)

    batch_size = args.batch_size if args.batch_size is not None else model_config['batch_size']
    # NB: learning rate is scaled by the number of workers
    args.lr = args.lr * math.sqrt(args.world_size)
    logging.info("batch size: {}, lr: {}".format(batch_size, args.lr))
    # test_batch_size = batch_size // (args.world_size * 10)
    test_batch_size = batch_size // args.world_size
    logging.info("test batch size: {}".format(test_batch_size))

    if args.distributed:
        train_sampler = DistributedBatchSampler(
            SequentialSampler(train_ds), batch_size=batch_size,
            drop_last=False, rank=args.rank, world_size=args.world_size,
            num_chunks=args.num_chunks)
        val_sampler = DistributedBatchSampler(
            SequentialSampler(val_ds),
            batch_size=batch_size, drop_last=False, rank=args.rank,
            world_size=args.world_size)
        test_sampler = DistributedBatchSampler(
            SequentialSampler(test_ds),
            batch_size=test_batch_size, drop_last=False, rank=args.rank,
            world_size=args.world_size)
    else:
        train_sampler = RandomStartBatchSampler(
            SequentialSampler(train_ds), batch_size=batch_size, drop_last=False)
        val_sampler = BatchSampler(
            SequentialSampler(val_ds), batch_size=batch_size, drop_last=False)
        test_sampler = BatchSampler(
            SequentialSampler(test_ds),
            batch_size=batch_size, drop_last=False)

    train_loader = torch.utils.data.DataLoader(
        train_ds, sampler=train_sampler,
        collate_fn=default_collate_ndarray, num_workers=args.num_workers)
    val_loader = torch.utils.data.DataLoader(
        val_ds, sampler=val_sampler,
        collate_fn=default_collate_ndarray, num_workers=args.num_workers)
    test_loader = torch.utils.data.DataLoader(
        test_ds, sampler=test_sampler,
        collate_fn=default_collate_ndarray, num_workers=args.num_workers)

    graph_build_start = time.perf_counter()
    dgraph = build_dynamic_graph(
        **data_config, device=args.local_rank)
    setup_metrics["graph_build_sec"] = time.perf_counter() - graph_build_start

    if args.distributed:
        torch.distributed.barrier()
    # insert in batch
    graph_ingestion_start = time.perf_counter()
    for i in tqdm(range(0, len(full_data), args.ingestion_batch_size)):
        batch = full_data[i:i + args.ingestion_batch_size]
        src_nodes = batch["src"].values.astype(np.int64)
        dst_nodes = batch["dst"].values.astype(np.int64)
        timestamps = batch["time"].values.astype(np.float32)
        eids = batch["eid"].values.astype(np.int64)
        dgraph.add_edges(src_nodes, dst_nodes, timestamps,
                         eids, add_reverse=False)
        if args.distributed:
            torch.distributed.barrier()
    setup_metrics["graph_ingestion_sec"] = time.perf_counter() - graph_ingestion_start

    num_nodes = dgraph.max_vertex_id() + 1
    num_edges = dgraph.num_edges()
    # put the features in shared memory when using distributed training
    feature_load_start = time.perf_counter()
    node_feats, edge_feats = load_feat(
        args.data, shared_memory=args.distributed,
        local_rank=args.local_rank, local_world_size=args.local_world_size)
    setup_metrics["feature_load_sec"] = time.perf_counter() - feature_load_start

    dim_node = 0 if node_feats is None else node_feats.shape[1]
    dim_edge = 0 if edge_feats is None else edge_feats.shape[1]

    device = torch.device('cuda:{}'.format(args.local_rank))
    logging.debug("device: {}".format(device))

    model_init_start = time.perf_counter()
    if args.model == "GRAPHSAGE":
        model = SAGE(dim_node, model_config['dim_embed'])
    elif args.model == 'GAT':
        model = DGNN(dim_node, dim_edge, **model_config, num_nodes=num_nodes,
                     memory_device=device, memory_shared=args.distributed)
    elif args.model == 'APAN':
        model = APAN(dim_node, dim_edge, **model_config, num_nodes=num_nodes,
                     memory_device=device, memory_shared=args.distributed)
    elif args.model == 'JODIE':
        model = JODIE(dim_node, dim_edge, **model_config, num_nodes=num_nodes,
                      memory_device=device, memory_shared=args.distributed)
    else:
        model = DGNN(dim_node, dim_edge, **model_config, num_nodes=num_nodes,
                     memory_device=device, memory_shared=args.distributed)
    model.to(device)
    setup_metrics["model_init_sec"] = time.perf_counter() - model_init_start

    if type(model).__name__ == 'JODIE':
        sampler = None
    else:
        sampler = TemporalSampler(dgraph, **model_config)

    if args.distributed:
        model = torch.nn.parallel.DistributedDataParallel(
            model, device_ids=[args.local_rank], find_unused_parameters=True)

    pinned_nfeat_buffs = None
    pinned_efeat_buffs = None
    # pinned_nfeat_buffs, pinned_efeat_buffs = get_pinned_buffers(
    #     model_config['fanouts'], model_config['num_snapshots'], batch_size,
    #     dim_node, dim_edge)

    # Cache
    cache = caches.__dict__[args.cache](args.edge_cache_ratio, args.node_cache_ratio,
                                        num_nodes, num_edges, device,
                                        node_feats, edge_feats,
                                        dim_node, dim_edge,
                                        pinned_nfeat_buffs,
                                        pinned_efeat_buffs,
                                        None,
                                        False)
    
    # # set pinned for memory
    # pinned_node_memory_buffs, pinned_node_memory_ts_buffs, \
    # pinned_mailbox_buffs, pinned_mailbox_ts_buffs = allocate_pinned_memory_buffers(
    #     model_config['fanouts'],
    #     model_config['num_snapshots'],
    #     batch_size, model_config['dim_memory'],
    #     2 * model_config['dim_memory'] + dim_edge)
    # if args.distributed:
    #     model.module.memory.set_pinned(pinned_node_memory_buffs, pinned_node_memory_ts_buffs, pinned_mailbox_buffs, pinned_mailbox_ts_buffs)
    # else:
    #     model.memory.set_pinned(pinned_node_memory_buffs, pinned_node_memory_ts_buffs, pinned_mailbox_buffs, pinned_mailbox_ts_buffs)

    # only gnnlab static need to pass param
    cache_init_start = time.perf_counter()
    if args.cache == 'GNNLabStaticCache':
        cache.init_cache(sampler=sampler, train_df=train_data,
                         pre_sampling_rounds=2)
    else:
        cache.init_cache()
    setup_metrics["cache_init_sec"] = time.perf_counter() - cache_init_start

    logging.info("cache mem size: {:.2f} MB".format(
        cache.get_mem_size() / 1000 / 1000))

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    criterion = torch.nn.BCEWithLogitsLoss()

    runtime_profiler = TrainingProfiler(args, device, batch_size, setup_metrics)
    best_e = train(train_loader, val_loader, sampler,
                   model, optimizer, criterion, cache, device, test_loader,
                   runtime_profiler)

    if args.profile_only:
        if args.rank == 0:
            logging.info("Profile-only run finished. Skipping checkpoint load and test evaluation.")
        return

    logging.info('Loading model at epoch {}...'.format(best_e))
    ckpt = torch.load(checkpoint_path)
    if args.distributed:
        model.module.load_state_dict(ckpt['model'])
    else:
        model.load_state_dict(ckpt['model'])
    if args.use_memory:
        if args.distributed:
            model.module.memory.restore(ckpt['memory'])
        else:
            model.memory.restore(ckpt['memory'])

    # add evaluation nodes
    all_nodes = dgraph.nodes()


    ap, auc = evaluate(test_loader, sampler, model,
                       criterion, cache, device)
    if args.distributed:
        metrics = torch.tensor([ap, auc], device=device)
        torch.distributed.all_reduce(metrics)
        metrics /= args.world_size
        ap, auc = metrics.tolist()
        if args.rank == 0:
            logging.info('Test ap:{:4f}  test auc:{:4f}'.format(ap, auc))
    else:
        logging.info('Test ap:{:4f}  test auc:{:4f}'.format(ap, auc))

    if args.distributed:
        torch.distributed.barrier()


def train(train_loader, val_loader, sampler, model, optimizer, criterion,
          cache, device, test_loader, runtime_profiler: TrainingProfiler):
    global training
    best_ap = 0
    best_e = 0
    epoch_time_sum = 0
    sampling_time_sum = 0
    feature_fetch_time_sum = 0
    memory_fetch_time_sum = 0
    memory_update_time_sum = 0
    memory_write_back_time_sum = 0
    model_train_time_sum = 0
    early_stopper = EarlyStopMonitor()

    # if args.local_rank == 0:
    #     gpu_load_thread = threading.Thread(target=gpu_load)
    #     gpu_load_thread.start()

    logging.info('Start training...')
    if args.distributed:
        torch.distributed.barrier()
    runtime_profiler.start()

    most_similar = None
    most_similar_path = os.path.join(
        get_project_root_dir(), "data", args.data, "{}_most_similar.npy".format(args.data)
    )
    if os.path.exists(most_similar_path):
        most_similar = load_most_similar(most_similar_path)
        most_similar = most_similar[:, 1:11]
    else:
        logging.warning(
            "most_similar file not found at %s; continuing without it.",
            most_similar_path,
        )

    deltas = torch.tensor([])
    avg_cos_list = []
    ind_result = []
    for e in range(args.epoch):
        model.train()
        cache.reset()
        if e > 0:
            if args.distributed:
                model.module.reset()
            else:
                model.reset()
        total_loss = 0
        cache_edge_ratio_sum = 0
        cache_node_ratio_sum = 0
        total_sampling_time = 0
        total_feature_fetch_time = 0
        total_memory_fetch_time = 0
        total_memory_update_time = 0
        total_memory_write_back_time = 0
        total_model_train_time = 0
        total_samples = 0

        total_print_time = 0

        epoch_time_start = time.time()
        for i, (target_nodes, ts, eid) in enumerate(train_loader):
            step_state = runtime_profiler.begin_step(len(target_nodes))
            stage_durations = {
                "sampling": 0.0,
                "feature_fetch": 0.0,
                "memory_fetch": 0.0,
                "memory_update": 0.0,
                "memory_write_back": 0.0,
                "model_forward": 0.0,
                "loss_backward_optimizer": 0.0,
            }
            # Sample
            sample_start_time = time.time()
            with record_function("sampling"):
                if sampler is not None:
                    model_name = type(model.module).__name__ if args.distributed else type(model).__name__
                    if model_name == 'APAN':
                        mfgs = node_to_dgl_blocks(target_nodes, ts)
                        target_pos = len(target_nodes) * 2 // 3
                        block = sampler.sample(
                            target_nodes[:target_pos], ts[:target_pos], reverse=True)[0][0]
                    else:
                        mfgs = sampler.sample(target_nodes, ts)
                        block = None
                else:
                    mfgs = node_to_dgl_blocks(target_nodes, ts)
                    block = None
            sampling_duration = time.time() - sample_start_time
            total_sampling_time += sampling_duration
            stage_durations["sampling"] = sampling_duration
            feature_start_time = time.time()
            # Feature
            mfgs_to_cuda(mfgs, device)
            with record_function("feature_fetch"):
                mfgs = cache.fetch_feature(
                    mfgs, eid)
            feature_duration = time.time() - feature_start_time
            total_feature_fetch_time += feature_duration
            stage_durations["feature_fetch"] = feature_duration

            if args.use_memory:
                b = mfgs[0][0]
                if args.distributed:
                    memory_fetch_start_time = time.time()
                    with record_function("memory_fetch"):
                        model.module.memory.prepare_input(b, most_similar)
                    memory_fetch_duration = time.time() - memory_fetch_start_time
                    total_memory_fetch_time += memory_fetch_duration
                    stage_durations["memory_fetch"] = memory_fetch_duration

                    memory_update_start_time = time.time()
                    with record_function("memory_update"):
                        model.module.last_updated = model.module.memory_updater(b)
                    memory_update_duration = time.time() - memory_update_start_time
                    total_memory_update_time += memory_update_duration
                    stage_durations["memory_update"] = memory_update_duration
                else:
                    memory_fetch_start_time = time.time()
                    with record_function("memory_fetch"):
                        model.memory.prepare_input(b, most_similar)
                    memory_fetch_duration = time.time() - memory_fetch_start_time
                    total_memory_fetch_time += memory_fetch_duration
                    stage_durations["memory_fetch"] = memory_fetch_duration

                    memory_update_start_time = time.time()
                    with record_function("memory_update"):
                        model.last_updated = model.memory_updater(b)
                    memory_update_duration = time.time() - memory_update_start_time
                    total_memory_update_time += memory_update_duration
                    stage_durations["memory_update"] = memory_update_duration

            if args.use_memory:
                # NB: no need to do backward here
                with torch.no_grad():
                    # use one function
                    memory_write_back_start_time = time.time()
                    if args.distributed:
                        target_edge_feats = cache.target_edge_features.get()
                        with record_function("memory_write_back"):
                            model.module.memory.update_mem_mail(
                                **model.module.last_updated, edge_feats=target_edge_feats,
                                neg_sample_ratio=1, block=block)
                    else:
                        target_edge_feats = cache.target_edge_features.get()
                        with record_function("memory_write_back"):
                            model.memory.update_mem_mail(
                                **model.last_updated, edge_feats=target_edge_feats,
                                neg_sample_ratio=1, block=block)
                    memory_write_back_duration = time.time() - memory_write_back_start_time
                    total_memory_write_back_time += memory_write_back_duration
                    stage_durations["memory_write_back"] = memory_write_back_duration
            
            # b = mfgs[0][0]
            # delta_ts = (b.srcdata['ts'] - b.srcdata['mem_ts'])[:b.num_dst_nodes()]
            # deltas = torch.cat((deltas, delta_ts.cpu()))
            # Train
            model_train_start_time = time.time()
            optimizer.zero_grad()
            with record_function("model_forward"):
                pred_pos, pred_neg = model(mfgs)
            model_forward_duration = time.time() - model_train_start_time
            total_model_train_time += model_forward_duration
            stage_durations["model_forward"] = model_forward_duration

            model_train_start_time = time.time()
            with record_function("loss_backward_optimizer"):
                loss = criterion(pred_pos, torch.ones_like(pred_pos))
                loss += criterion(pred_neg, torch.zeros_like(pred_neg))
                total_loss += float(loss) * len(target_nodes)
                loss.backward()
                optimizer.step()
            loss_backward_optimizer_duration = time.time() - model_train_start_time
            total_model_train_time += loss_backward_optimizer_duration
            stage_durations["loss_backward_optimizer"] = loss_backward_optimizer_duration

            cache_edge_ratio_sum += cache.cache_edge_ratio
            cache_node_ratio_sum += cache.cache_node_ratio
            total_samples += len(target_nodes)
            runtime_profiler.end_step(step_state, stage_durations)

            if args.profile_only and runtime_profiler.is_complete():
                if args.rank == 0:
                    logging.info("Collected requested profiling steps; ending early.")
                return best_e

            print_start = time.time()
            if (i+1) % args.print_freq == 0:
                if args.distributed:
                    metrics = torch.tensor([total_loss, cache_edge_ratio_sum,
                                            cache_node_ratio_sum, total_samples,
                                            total_sampling_time, total_feature_fetch_time,
                                            total_memory_update_time,
                                            total_memory_write_back_time,
                                            total_model_train_time
                                            ]).to(device)
                    torch.distributed.all_reduce(metrics)
                    metrics /= args.world_size
                    total_loss, cache_edge_ratio_sum, cache_node_ratio_sum, \
                        total_samples, total_sampling_time, total_feature_fetch_time, \
                        total_memory_update_time, total_memory_write_back_time, \
                        total_model_train_time = metrics.tolist()

                if args.rank == 0:
                    logging.info('Epoch {:d}/{:d} | Iter {:d}/{:d} | Throughput {:.2f} samples/s | Loss {:.4f} | Cache node ratio {:.4f} | Cache edge ratio {:.4f} | Total Sampling Time {:.2f}s | Total Feature Fetching Time {:.2f}s | Total Memory Fetching Time {:.2f}s | Total Memory Update Time {:.2f}s | Total Memory Write Back Time {:.2f}s | Total Model Train Time {:.2f}s | Total Time {:.2f}s'.format(e + 1, args.epoch, i + 1, int(len(
                        train_loader)/args.world_size), total_samples * args.world_size / (time.time() - epoch_time_start), total_loss / (i + 1), cache_node_ratio_sum / (i + 1), cache_edge_ratio_sum / (i + 1), total_sampling_time, total_feature_fetch_time, total_memory_fetch_time, total_memory_update_time, total_memory_write_back_time, total_model_train_time, time.time() - epoch_time_start))
            print_end = time.time()
            total_print_time += print_end - print_start
        epoch_time = time.time() - epoch_time_start - total_print_time
        epoch_time_sum += epoch_time
        sampling_time_sum += total_sampling_time
        feature_fetch_time_sum += total_feature_fetch_time
        memory_fetch_time_sum += total_memory_fetch_time
        memory_update_time_sum += total_memory_update_time
        memory_write_back_time_sum += total_memory_write_back_time
        model_train_time_sum += total_model_train_time

        # logging.info('delta ts: {}'.format(deltas))
        # np.save('{}_delta_t.npy'.format(args.data), deltas.numpy())

        # if args.distributed:
        #     memory = model.module.memory.node_memory
        # else:
        #     memory = model.memory.node_memory
        
        # np.save('{}_memory.npy'.format(args.data), memory.numpy())
        # logging.info('ind_result: {}'.format(np.array(ind_result)))
        # np.save('{}_ind.npy'.format(args.data), np.array(ind_result))

        # Validation
        val_start = time.time()
        val_ap, val_auc = evaluate(
            val_loader, sampler, model, criterion, cache, device)

        ap, auc = evaluate(test_loader, sampler, model,
                           criterion, cache, device)
        # ap, auc = [0, 0]

        if args.distributed:
            val_res = torch.tensor([val_ap, val_auc, ap, auc]).to(device)
            torch.distributed.all_reduce(val_res)
            val_res /= args.world_size
            val_ap, val_auc, ap, auc = val_res.tolist()

        val_end = time.time()
        val_time = val_end - val_start

        if args.distributed:
            metrics = torch.tensor([val_ap, val_auc, ap, auc, cache_edge_ratio_sum,
                                    cache_node_ratio_sum, total_samples,
                                    total_sampling_time, total_feature_fetch_time,
                                    total_memory_update_time,
                                    total_memory_write_back_time,
                                    total_model_train_time]).to(device)
            torch.distributed.all_reduce(metrics)
            metrics /= args.world_size
            val_ap, val_auc, ap, auc, cache_edge_ratio_sum, cache_node_ratio_sum, \
                total_samples, total_sampling_time, total_feature_fetch_time, \
                total_memory_update_time, total_memory_write_back_time, \
                total_model_train_time = metrics.tolist()

        if args.rank == 0:
            logging.info("Epoch {:d}/{:d} | Validation ap {:.4f} | Validation auc {:.4f} | Train time {:.2f} s | Validation time {:.2f} s | Train Throughput {:.2f} samples/s | Cache node ratio {:.4f} | Cache edge ratio {:.4f} | Total Sampling Time {:.2f}s | Total Feature Fetching Time {:.2f}s | Total Memory Fetching Time {:.2f}s | Total Memory Update Time {:.2f}s | Total Memory Write Back Time {:.2f}s | Total Model Train Time {:.2f}s".format(

                e + 1, args.epoch, val_ap, val_auc, epoch_time, val_time, total_samples * args.world_size / epoch_time, cache_node_ratio_sum / (i + 1), cache_edge_ratio_sum / (i + 1), total_sampling_time, total_feature_fetch_time, total_memory_fetch_time, total_memory_update_time, total_memory_write_back_time, total_model_train_time))
            logging.info('Test ap:{:4f}  test auc:{:4f}'.format(ap, auc))

        if args.rank == 0 and val_ap > best_ap:
            best_e = e + 1
            best_ap = val_ap
            if args.distributed:
                model_to_save = model.module
            else:
                model_to_save = model
            torch.save({
                'model': model_to_save.state_dict(),
                'memory': model_to_save.memory.backup() if args.use_memory else None
            }, checkpoint_path)
            logging.info(
                "Best val AP: {:.4f} & val AUC: {:.4f}".format(val_ap, val_auc))

        # if early_stopper.early_stop_check(val_ap):
        #     logging.info("Early stop at epoch {}".format(e))
        #     break

    if args.rank == 0:
        logging.info('Avg epoch time: {}'.format(epoch_time_sum / args.epoch))
        logging.info('Avg sample time: {}'.format(
            sampling_time_sum / args.epoch))
        logging.info('Avg feature fetch time: {}'.format(
            feature_fetch_time_sum / args.epoch))
        logging.info('Avg memory fetch time: {}'.format(
            memory_fetch_time_sum / args.epoch))
        logging.info('Avg memory update time: {}'.format(
            memory_update_time_sum / args.epoch))
        logging.info('Avg gnn train time: {}'.format(
            model_train_time_sum / args.epoch))
        logging.info('Avg memory write back time: {}'.format(
            memory_write_back_time_sum / args.epoch))

    if args.distributed:
        torch.distributed.barrier()

    if args.local_rank == 0:
        training = False
        # gpu_load_thread.join()

    runtime_profiler.finish()
    return best_e


if __name__ == '__main__':
    main()
