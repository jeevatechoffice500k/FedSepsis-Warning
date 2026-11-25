"""Flower ServerApp: FedAvg or FedProx over the hospital clients.

Each round the global weights are saved; clients report validation AUPRC on their own
early-stop patients, and the round with the best example-weighted AUPRC is kept as
model.pt (federated early stopping, no data leaves the clients).
"""
import json
import shutil
from pathlib import Path

import torch
from flwr.app import ArrayRecord, ConfigRecord, Context, MetricRecord
from flwr.serverapp import Grid, ServerApp
from flwr.serverapp.strategy import FedAvg, FedProx

from src.models.bilstm import BiLSTM

app = ServerApp()


@app.main()
def main(grid: Grid, context: Context) -> None:
    rc = context.run_config
    out = Path(str(rc["out-dir"]))
    (out / "rounds").mkdir(parents=True, exist_ok=True)
    torch.manual_seed(int(rc["seed"]))
    model = BiLSTM(int(rc["n-features"]), hidden=int(rc["hidden"]), dp=bool(rc["dp"]))

    n_clients = int(rc["num-clients"])
    common = dict(fraction_train=1.0, fraction_evaluate=1.0, min_train_nodes=n_clients,
                  min_evaluate_nodes=n_clients, min_available_nodes=n_clients)
    if str(rc["strategy"]) == "fedprox":
        strategy = FedProx(proximal_mu=float(rc["proximal-mu"]), **common)
    else:
        strategy = FedAvg(**common)

    def save_round(server_round: int, arrays: ArrayRecord) -> MetricRecord:
        torch.save(arrays.to_torch_state_dict(), out / "rounds" / f"round_{server_round:03d}.pt")
        return MetricRecord({})

    result = strategy.start(
        grid=grid,
        initial_arrays=ArrayRecord(model.state_dict()),
        num_rounds=int(rc["num-server-rounds"]),
        train_config=ConfigRecord({}),
        evaluate_fn=save_round,
    )

    hist = {r: dict(m) for r, m in result.evaluate_metrics_clientapp.items()}
    best = max(hist, key=lambda r: hist[r]["val_auprc"])
    shutil.copy(out / "rounds" / f"round_{best:03d}.pt", out / "model.pt")
    json.dump({"run_config": {k: rc[k] for k in rc}, "best_round": best,
               "val_history": hist,
               "train_history": {r: dict(m) for r, m in result.train_metrics_clientapp.items()}},
              open(out / "run.json", "w"), indent=1, default=str)
    print(f"best round {best}: val AUPRC {hist[best]['val_auprc']:.4f} -> {out / 'model.pt'}")
