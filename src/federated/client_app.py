"""Flower ClientApp: one hospital. Its data never leaves this process; only weights do.

Node config (set when starting the SuperNode):
  hospital="A"   data-path="D:/.../windows_ready.parquet"   threads=1

Run config "dp" = true switches to patient-level DP-SGD (see task.train_local_dp).
Each client derives its own noise level from the target epsilon, its patient count and
the total number of local steps over all rounds, and reports the epsilon spent so far.
"""
import torch
from flwr.app import ArrayRecord, Context, Message, MetricRecord, RecordDict
from flwr.clientapp import ClientApp

from src.federated.task import (epsilon_spent, load_client, noise_for_epsilon, patient_rows,
                                train_local, train_local_dp, validate)
from src.models.bilstm import BiLSTM

app = ClientApp()


def _setup(msg: Message, context: Context):
    nc, rc = context.node_config, context.run_config
    torch.set_num_threads(int(nc.get("threads", 1)))
    store, tr_rows, va_rows = load_client(str(nc["data-path"]), str(nc["hospital"]))
    model = BiLSTM(store.n_features, hidden=int(rc["hidden"]), dp=bool(rc["dp"]))
    model.load_state_dict(msg.content["arrays"].to_torch_state_dict())
    return model, store, tr_rows, va_rows


@app.train()
def train(msg: Message, context: Context) -> Message:
    model, store, tr_rows, _ = _setup(msg, context)
    cfg, rc, nc = msg.content["config"], context.run_config, context.node_config
    rnd = int(cfg["server-round"])
    seed = int(rc["seed"]) * 1000 + rnd * 10 + ord(str(nc["hospital"])[0])

    if bool(rc["dp"]):
        all_rows, pos_rows = patient_rows(str(nc["data-path"]), str(nc["hospital"]))
        n = len(all_rows)
        q = int(rc["batch-patients"]) / n
        steps, delta = int(rc["local-steps"]), float(rc["delta"])
        total_steps = steps * int(rc["num-server-rounds"])
        sigma = noise_for_epsilon(float(rc["target-epsilon"]), delta, q, total_steps)
        loss, _, _ = train_local_dp(
            model, store, all_rows, pos_rows, steps=steps,
            batch_patients=int(rc["batch-patients"]), sigma=sigma, clip=float(rc["clip"]),
            lr=float(rc["lr"]), pos_frac=float(rc["pos-frac"]), seed=seed)
        metrics = MetricRecord({
            "train_loss": loss, "num-examples": n, "noise_multiplier": sigma,
            "epsilon_spent": epsilon_spent(sigma, q, steps * rnd, delta) if sigma > 0 else -1.0})
    else:
        loss, n = train_local(
            model, store, tr_rows,
            epochs=int(rc["local-epochs"]), lr=float(rc["lr"]),
            mu=float(cfg.get("proximal-mu", 0.0)), batch=int(rc["batch"]),
            neg_ratio=float(rc["neg-ratio"]), seed=seed)
        metrics = MetricRecord({"train_loss": loss, "num-examples": n})
    content = RecordDict({"arrays": ArrayRecord(model.state_dict()), "metrics": metrics})
    return Message(content=content, reply_to=msg)


@app.evaluate()
def evaluate(msg: Message, context: Context) -> Message:
    model, store, _, va_rows = _setup(msg, context)
    return Message(content=RecordDict({"metrics": MetricRecord(validate(model, store, va_rows))}),
                   reply_to=msg)
