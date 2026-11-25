"""Federated XGBoost by tree bagging (the scheme of Flower's XGBoost examples).

Each round, every client starts from the current global booster, grows `k` new trees on
its own data, and sends only those trees. The server appends all clients' new trees to
the global model. Nothing but tree structures (split features, thresholds, leaf values)
leaves a client. To keep the step size comparable to one learner, each client uses
learning rate eta / n_clients (the new trees of all clients are summed).
"""
from __future__ import annotations

import json

import xgboost as xgb


def _model(js: dict) -> dict:
    return js["learner"]["gradient_booster"]["model"]


def n_trees(raw: bytes | bytearray) -> int:
    return len(_model(json.loads(bytes(raw)))["trees"])


def local_round(global_raw: bytes, dtrain: xgb.DMatrix, params: dict, k: int) -> list[dict]:
    """Client: k boosting rounds on top of the global model; return only the new trees."""
    bst = xgb.Booster(params)
    bst.load_model(bytearray(global_raw))
    n0 = n_trees(global_raw)
    bst = xgb.train(params, dtrain, num_boost_round=k, xgb_model=bst)
    return _model(json.loads(bytes(bst.save_raw("json"))))["trees"][n0:]


def merge(global_raw: bytes, client_trees: list[list[dict]]) -> bytes:
    """Server: append every client's new trees to the global model (one tree per iteration)."""
    js = json.loads(bytes(global_raw))
    m = _model(js)
    for trees in client_trees:
        for t in trees:
            t = dict(t)
            t["id"] = len(m["trees"])
            m["trees"].append(t)
            m["tree_info"].append(0)
            m["iteration_indptr"].append(m["iteration_indptr"][-1] + 1)
    m["gbtree_model_param"]["num_trees"] = str(len(m["trees"]))
    return json.dumps(js).encode()


def empty_model(params: dict, dtrain: xgb.DMatrix) -> bytes:
    """Global model with no trees (base_score is fixed in params so all clients agree)."""
    return bytes(xgb.train(params, dtrain, num_boost_round=0).save_raw("json"))


def booster(raw: bytes, params: dict) -> xgb.Booster:
    b = xgb.Booster(params)
    b.load_model(bytearray(raw))
    return b
