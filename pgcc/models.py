"""Lazy imports let each backbone run in its own environment."""

import importlib
import os
from pathlib import Path

from .context import CFG

WEIGHTS = {
    "tabpfn35": (
        "Prior-Labs/tabpfn_3_5",
        "b0662010dd17679509f42326e2f9ba37a6f58818",
        "tabpfn-v3.5-20260909.safetensors",
        CFG["checkpoint_sha256"],
    ),
    "tabiclv2": (
        "jingang/TabICL",
        "4dcd344ece2c00be9e831fdd35bed57b5ad83e19",
        "tabicl-classifier-v2-20260212.ckpt",
        "bdc7dbd5e4ff21f8f0456fcf90c6b7cdf72dbea960f2d05b19bec19f9b3d4ed0",
    ),
    "tabdpt": (
        "Layer6/TabDPT",
        "a5ca6e01c0fa09ec68c73e958e5199d1932abb3a",
        "tabdpt1_2.safetensors",
        "06680220fd66c4524051706b98c1c659a674d19d3a766cd0bb276505e99faccd",
    ),
}


class Demo:
    """Small CPU classifier used only to exercise the pipeline without weights."""

    def __init__(self):
        from sklearn.naive_bayes import GaussianNB

        self.clf = GaussianNB()
        self.events = []
        self.device = "cpu"
        self.seed = CFG["seed"]

    def fit(self, X, y, *, phase, cache=False):
        self.clf.fit(X, y)
        self.classes_ = self.clf.classes_
        self.events.append([phase, "fit"])

    def predict_proba(self, X, *, phase):
        self.events.append([phase, "predict_proba"])
        return self.clf.predict_proba(X)

    def synchronize(self):
        pass

    def audit(self):
        return {"demo": True, "events": self.events}


def create(args):
    if args.model == "demo":
        if args.device != "cpu":
            raise ValueError("The demo is CPU only")
        return Demo()
    os.environ.setdefault("TABPFN_DISABLE_TELEMETRY", "1")
    cls = importlib.import_module("." + args.model, __package__).FrozenTFM
    path = args.checkpoint or Path("weights") / WEIGHTS[args.model][2]
    return cls(path, CFG["seed"], args.device, CFG["precision"], CFG["threads"])


def download(name):
    from huggingface_hub import hf_hub_download

    from data_prep.fetch import digest

    repo, revision, filename, expected = WEIGHTS[name]
    path = Path(hf_hub_download(repo, filename=filename, revision=revision, local_dir="weights"))
    if digest(path) != expected:
        raise ValueError("Checkpoint checksum mismatch")
    print(path)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Fetch an authorized, pinned checkpoint")
    parser.add_argument("model", choices=WEIGHTS)
    download(parser.parse_args().model)
