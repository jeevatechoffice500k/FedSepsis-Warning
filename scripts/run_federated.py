"""Run one federated experiment with real processes, then evaluate it like the baselines.

Starts a Flower SuperLink (server side) and one SuperNode per hospital (client side),
each a separate OS process holding only its own hospital's data, submits the app with
`flwr run`, waits for it to finish, shuts everything down and writes the report.

Usage:
  python scripts/run_federated.py --name fedavg --strategy fedavg
  python scripts/run_federated.py --name fedprox_mu0.01 --strategy fedprox --mu 0.01
"""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data.fast_windows import WindowStore  # noqa: E402
from src.eval.report import report  # noqa: E402
from src.models.bilstm import BiLSTM  # noqa: E402

BIN = Path(sys.executable).parent
DATA = (ROOT / "data" / "processed" / "cinc2019" / "windows_ready.parquet").as_posix()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--strategy", default="fedavg", choices=["fedavg", "fedprox"])
    ap.add_argument("--mu", type=float, default=0.0)
    ap.add_argument("--rounds", type=int, default=20)
    ap.add_argument("--local_epochs", type=int, default=1)
    ap.add_argument("--hospitals", nargs="+", default=["A", "B"])
    ap.add_argument("--client_threads", type=int, default=1)
    ap.add_argument("--eval_threads", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dp", action="store_true", help="patient-level DP-SGD on each client")
    ap.add_argument("--epsilon", type=float, default=8.0, help="target epsilon; 0 = no noise")
    ap.add_argument("--clip", type=float, default=1.0, help="per-patient clip; 0 = no clipping")
    ap.add_argument("--local_steps", type=int, default=40)
    ap.add_argument("--batch_patients", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--device", default="cuda", choices=["cuda", "cpu"],
                    help="cuda: DP clients and evaluation use the GPU when available")
    args = ap.parse_args()

    out = ROOT / "experiments" / args.name
    out.mkdir(parents=True, exist_ok=True)
    logs = out / "logs"
    logs.mkdir(exist_ok=True)
    env = {**os.environ, "PYTHONIOENCODING": "utf8",
           "PYTHONPATH": str(ROOT), "OMP_NUM_THREADS": str(args.client_threads),
           # SuperLink launches flower-superexec by name, so the venv must be on PATH.
           "PATH": str(BIN) + os.pathsep + os.environ.get("PATH", "")}
    if args.device == "cpu":
        env["CUDA_VISIBLE_DEVICES"] = ""      # hide the GPU from every process

    procs = []
    def start(name, cmd):
        f = open(logs / f"{name}.log", "w")
        procs.append((name, subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=f, stderr=subprocess.STDOUT), f))

    t0 = time.time()
    try:
        start("superlink", [str(BIN / "flower-superlink"), "--insecure"])
        time.sleep(5)
        for i, h in enumerate(args.hospitals):
            start(f"client_{h}", [
                str(BIN / "flower-supernode"), "--insecure", "--superlink", "127.0.0.1:8000",
                "--host", "127.0.0.1", "--port", str(9094 + 10 * (i + 1)),
                "--node-config", f'hospital="{h}" data-path="{DATA}" threads={args.client_threads}'])
        time.sleep(5)
        run_cfg = (f'strategy="{args.strategy}" proximal-mu={args.mu} '
                   f'num-server-rounds={args.rounds} num-clients={len(args.hospitals)} '
                   f'local-epochs={args.local_epochs} seed={args.seed} out-dir="{out.as_posix()}" '
                   f'dp={str(args.dp).lower()} target-epsilon={args.epsilon} clip={args.clip} '
                   f'local-steps={args.local_steps} batch-patients={args.batch_patients} lr={args.lr}')
        print(f"Submitting {args.name}: {run_cfg}", flush=True)
        subprocess.run([str(BIN / "flwr"), "run", ".", "local", "--run-config", run_cfg, "--stream"],
                       cwd=ROOT, env=env, check=True)
    finally:
        for name, p, f in procs:
            p.terminate()
        for name, p, f in procs:
            try:
                p.wait(10)
            except subprocess.TimeoutExpired:
                p.kill()
            f.close()
    print(f"federated training done in {(time.time() - t0) / 60:.1f} min", flush=True)

    # ---- evaluation, identical to the baselines --------------------------------
    torch.set_num_threads(args.eval_threads)
    store = WindowStore(DATA, drop_features=["ICULOS"])
    model = BiLSTM(store.n_features, dp=args.dp)
    model.load_state_dict(torch.load(out / "model.pt"))
    if args.device == "cuda" and torch.cuda.is_available():
        model.to("cuda")
    tag = args.strategy + (f", DP eps={args.epsilon or 'none'}" if args.dp else "")
    report(model, store, out, args.name, trained_on="+".join(args.hospitals) + f" ({tag})")
    info = json.load(open(out / "run.json"))
    th = info.get("train_history", {})
    if args.dp and th:
        last = th[max(th, key=int)]
        print(f"noise multiplier {last.get('noise_multiplier')} | epsilon spent after all rounds "
              f"(mean over clients) {last.get('epsilon_spent')}")
    print(f"best round {info['best_round']} | total {(time.time() - t0) / 60:.1f} min -> {out}")


if __name__ == "__main__":
    main()
