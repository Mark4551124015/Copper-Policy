#!/usr/bin/env python3
"""Dynamic LIBERO dispatcher with one resident policy model per GPU."""

import argparse
import contextlib
import json
import multiprocessing as mp
import os
import queue
import sys
import time
import traceback
from pathlib import Path

from tqdm import tqdm

# Invoking this file directly makes Python add only evaluation/libero_mot to
# sys.path. Add the repository root so package imports also work from wrappers.
REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _read_tasks(path: Path):
    tasks = []
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        suite, task_id = line.strip().split(",")
        tasks.append((suite, int(task_id)))
    return tasks


class _ActionClient:
    def __init__(self, client_id, request_queue, connection, retry_interval_s):
        self.client_id = client_id
        self.request_queue = request_queue
        self.connection = connection
        self.retry_interval_s = retry_interval_s
        self.next_request_id = 0
        self.pending_responses = {}
        self.reset_metrics()

    def reset_metrics(self):
        self.metrics = {"policy_rpc_s": 0.0, "policy_rpc_calls": 0}

    def predict(self, **request):
        started = time.perf_counter()
        try:
            return self._predict(**request)
        finally:
            self.metrics["policy_rpc_s"] += time.perf_counter() - started
            self.metrics["policy_rpc_calls"] += 1

    def _predict(self, **request):
        request_id = self.next_request_id
        self.next_request_id += 1
        message = ("request", self.client_id, request_id, request)
        # Observations include images, so use Queue's asynchronous feeder for
        # the large request and a dedicated Pipe for the small response.
        self.request_queue.put(message)
        retry_sent = False
        while True:
            if request_id in self.pending_responses:
                status, payload = self.pending_responses.pop(request_id)
                if status != "ok":
                    raise RuntimeError(payload)
                return payload
            if not self.connection.poll(self.retry_interval_s):
                if not retry_sent:
                    # One bounded replay covers a lost queue message. Do not
                    # keep appending retries when a server is genuinely stuck.
                    self.request_queue.put(message)
                    retry_sent = True
                continue
            try:
                status, response_id, payload = self.connection.recv()
            except EOFError as exc:
                raise RuntimeError("Policy server disconnected before sending an action") from exc
            # Retain server-side responses until this acknowledgement arrives;
            # a retry before that point returns the exact same action chunk.
            self.request_queue.put(("ack", self.client_id, response_id))
            if response_id < request_id:
                # A delayed duplicate from the previous RPC is no longer useful.
                continue
            self.pending_responses[response_id] = (status, payload)


def _env_client(gpu, worker_id, client_id, first_task, task_queue, request_queue, connection,
                status_queue, eval_args, cfg, rpc_retry_interval):
    # Each client owns its MuJoCo/OpenGL context. It never initializes a model.
    # Spawned clients write through the launcher pipe, not the policy log redirect.
    # Flush complete lines so episode progress remains visible under tee/tmux.
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(line_buffering=True)
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)
    # Environment clients do not run the policy. Bound native CPU pools so
    # concurrent image perturbations do not multiply BLAS/OpenCV threads.
    threads = int(eval_args.env_cpu_threads)
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        if threads > 0:
            os.environ[key] = str(threads)
    import cv2
    import torch
    from threadpoolctl import threadpool_limits
    if threads > 0:
        cv2.setNumThreads(threads)
        torch.set_num_threads(threads)
        native_limits = threadpool_limits(limits=threads)
    from evaluation.libero_mot import eval_libero
    if eval_args.fast_libero_plus_noise:
        from evaluation.libero_mot.fast_corruptions import install_exact_glass_blur
        install_exact_glass_blur()
    runtime = {
        "cfg": cfg, "suite_cache": {}, "device": "cpu",
        "replan_steps": eval_args.replan_steps if eval_args.replan_steps > 0 else int(cfg.action_per_frame),
        "denormalize": None,
        "resolved_joint_future_denoising": (
            bool(getattr(cfg, "default_joint_future_denoising", False))
            if eval_args.joint_future_denoising is None else bool(eval_args.joint_future_denoising)
        ),
        "future_semantic_steps": eval_libero._resolve_future_semantic_steps(cfg),
        "vjepa_anchor_temporal_mode": eval_libero._resolve_vjepa_anchor_temporal_mode(
            cfg, eval_args.vjepa_anchor_temporal_mode
        ),
        "vjepa_anchor_prev_offset": eval_libero._resolve_vjepa_anchor_prev_offset(
            cfg, eval_args.vjepa_anchor_prev_offset
        ),
    }
    action_client = _ActionClient(client_id, request_queue, connection, rpc_retry_interval)
    item = first_task
    while True:
        if item is None:
            item = task_queue.get()
        if item is None:
            return
        suite, task_id = item
        try:
            result = eval_libero.run_persistent_task(
                runtime, eval_args, suite, task_id,
                f"worker{worker_id}_client{client_id}_task{task_id}",
                action_client=action_client,
            )
            status_queue.put(("done", worker_id, suite, task_id, bool(result.get("skipped"))))
        except Exception:
            status_queue.put(("error", worker_id, suite, task_id, traceback.format_exc()))
            return
        item = None


def _worker(gpu, worker_id, task_queue, status_queue, eval_args, log_path, max_clients, initial_task, start_event):
    # Must happen before the first CUDA allocation in the child process.
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    from evaluation.libero_mot import eval_libero

    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", buffering=1) as log, contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
        try:
            runtime = eval_libero.create_persistent_runtime(eval_args)
            print(f"persistent worker={worker_id} physical_gpu={gpu} model loaded; env_clients={max_clients}")
            status_queue.put(("ready", worker_id, "", -1, False))
            start_event.wait()
            ctx = mp.get_context("spawn")
            request_queue = ctx.Queue()
            server_connections = []
            client_connections = []
            for _ in range(max_clients):
                server_connection, client_connection = ctx.Pipe(duplex=True)
                server_connections.append(server_connection)
                client_connections.append(client_connection)
            clients = [ctx.Process(
                target=_env_client,
                args=(gpu, worker_id, client_id, initial_task if client_id == 0 else None,
                      task_queue, request_queue, client_connections[client_id], status_queue, eval_args, runtime["cfg"],
                      eval_args.rpc_retry_interval),
                daemon=False,
            ) for client_id in range(max_clients)]
            for client in clients:
                client.start()
            for connection in client_connections:
                connection.close()
            response_cache = {}
            # The server is deliberately batch-1: one complete denoise chain per RPC.
            while any(client.is_alive() for client in clients):
                try:
                    message = request_queue.get(timeout=1)
                except queue.Empty:
                    continue
                if message[0] == "ack":
                    _, client_id, request_id = message
                    response_cache.pop((client_id, request_id), None)
                    continue
                _, client_id, request_id, request = message
                connection = server_connections[client_id]
                cache_key = (client_id, request_id)
                try:
                    if cache_key in response_cache:
                        status, payload = response_cache[cache_key]
                    else:
                        status = "ok"
                        payload = eval_libero.predict_persistent_action(runtime, eval_args, request)
                        response_cache[cache_key] = (status, payload)
                    connection.send((status, request_id, payload))
                except Exception:
                    traceback.print_exc()
                    try:
                        payload = traceback.format_exc()
                        response_cache[cache_key] = ("error", payload)
                        connection.send(("error", request_id, payload))
                    except (BrokenPipeError, EOFError):
                        pass
            for client in clients:
                client.join()
            for connection in server_connections:
                connection.close()
        except Exception:
            traceback.print_exc()
            status_queue.put(("startup_error", worker_id, "", -1, traceback.format_exc()))


def main():
    parser = argparse.ArgumentParser(description="Dynamic persistent LIBERO evaluation workers")
    parser.add_argument("--task-file", required=True, type=Path, help="Lines of suite,task_id")
    parser.add_argument("--gpu-ids", required=True, help="Comma-separated physical GPU IDs")
    parser.add_argument("--log-dir", required=True, type=Path)
    parser.add_argument("--max-tasks-per-gpu", type=int, default=1,
                        help="Maximum concurrent env clients per GPU; policy inference remains batch size 1.")
    parser.add_argument("--rpc-retry-interval", type=float, default=20.0,
                        help="Seconds before retrying an unacknowledged batch-1 policy request.")
    parser.add_argument("--env-cpu-threads", type=int, default=1,
                        help="Native CPU threads per simulation client; 0 inherits existing pools.")
    parser.add_argument("--fast-libero-plus-noise", action="store_true",
                        help="Use pixel/RNG-equivalent native glass-blur loop for LIBERO+.")
    master_args, eval_argv = parser.parse_known_args()
    if master_args.env_cpu_threads < 0:
        parser.error("--env-cpu-threads cannot be negative")
    if master_args.max_tasks_per_gpu <= 0:
        raise SystemExit("--max-tasks-per-gpu must be positive")
    if master_args.rpc_retry_interval <= 0:
        raise SystemExit("--rpc-retry-interval must be positive")
    gpu_ids = [gpu.strip() for gpu in master_args.gpu_ids.split(",") if gpu.strip()]
    if not gpu_ids:
        raise SystemExit("--gpu-ids cannot be empty")
    tasks = _read_tasks(master_args.task_file)
    if not tasks:
        print("No pending tasks.")
        return

    from evaluation.libero_mot import eval_libero
    eval_args = eval_libero.build_arg_parser().parse_args(eval_argv)
    eval_args.rpc_retry_interval = master_args.rpc_retry_interval
    eval_args.env_cpu_threads = master_args.env_cpu_threads
    eval_args.fast_libero_plus_noise = master_args.fast_libero_plus_noise
    master_args.log_dir.mkdir(parents=True, exist_ok=True)
    (master_args.log_dir / "dispatch_settings.json").write_text(json.dumps({
        "gpu_ids": gpu_ids, "env_clients_per_gpu": master_args.max_tasks_per_gpu,
        "env_cpu_threads": master_args.env_cpu_threads,
        "fast_libero_plus_noise": master_args.fast_libero_plus_noise,
        "policy_batch_size": 1, "pending_tasks": len(tasks),
        "compile_inference": eval_args.compile_inference,
    }, indent=2))
    ctx = mp.get_context("spawn")
    task_queue = ctx.Queue()
    status_queue = ctx.Queue()
    start_event = ctx.Event()
    initial_tasks = tasks[:len(gpu_ids)]
    for task in tasks[len(initial_tasks):]:
        task_queue.put(task)
    for _ in range(len(gpu_ids) * master_args.max_tasks_per_gpu):
        task_queue.put(None)
    workers = [
        ctx.Process(
            target=_worker,
            args=(gpu, idx, task_queue, status_queue, eval_args, master_args.log_dir / f"persistent_gpu{gpu}.log", master_args.max_tasks_per_gpu, initial_tasks[idx] if idx < len(initial_tasks) else None, start_event),
            daemon=False,
        )
        for idx, gpu in enumerate(gpu_ids)
    ]
    for process in workers:
        process.start()

    ready_workers = 0
    while ready_workers < len(workers):
        kind, worker_id, suite, task_id, detail = status_queue.get()
        if kind in {"error", "startup_error"}:
            raise RuntimeError(f"worker {worker_id} failed on {suite}:{task_id}\n{detail}")
        if kind == "ready":
            ready_workers += 1
    start_event.set()

    completed = 0
    progress = tqdm(total=len(tasks), desc="LIBERO tasks", unit="task", dynamic_ncols=True)
    try:
        while completed < len(tasks):
            try:
                status = status_queue.get(timeout=10)
            except queue.Empty:
                failed = [p for p in workers if not p.is_alive() and p.exitcode not in (None, 0)]
                if failed:
                    raise RuntimeError(f"persistent worker exited: {[p.pid for p in failed]}")
                continue
            kind, worker_id, suite, task_id, detail = status
            if kind in {"error", "startup_error"}:
                raise RuntimeError(f"worker {worker_id} failed on {suite}:{task_id}\n{detail}")
            if kind == "ready":
                continue
            completed += 1
            progress.update(1)
            progress.set_postfix_str(f"gpu={worker_id} {suite}:{task_id}" + (" skip" if detail else ""))
    except KeyboardInterrupt:
        print("Interrupted; stopping persistent workers.", file=sys.stderr)
        raise
    finally:
        progress.close()
        for process in workers:
            if process.is_alive():
                process.terminate()
        for process in workers:
            process.join()


if __name__ == "__main__":
    main()
