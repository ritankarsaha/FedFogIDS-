"""Privacy sweep: evaluate FL performance across a range of epsilon values."""

import logging

import numpy as np

from fedfogids.privacy.sigma_calculator import compute_sigma

logger = logging.getLogger(__name__)

_EPSILON_VALUES = [0.1, 0.5, 1.0, 2.0, 5.0, float("inf")]


def run_privacy_sweep(
    dataset_name: str,
    data_dir: str,
    config: dict,
    epsilon_values: list[float] | None = None,
) -> list[dict]:
    """Run federated training for each epsilon value and record final metrics.

    Returns a list of result dicts, one per epsilon value.
    """
    if epsilon_values is None:
        epsilon_values = _EPSILON_VALUES

    from fedfogids.data.loader import load_dataset
    from fedfogids.data.preprocessor import preprocess
    from fedfogids.data.partitioner import dirichlet_partition
    from fedfogids.privacy.dp_mechanism import DPMechanism
    from fedfogids.privacy.moments_accountant import MomentsAccountant
    from fedfogids.blockchain.ledger import ProvenanceLedger
    from fedfogids.fog.fog_node import FogNode
    from fedfogids.server.federated_server import FederatedServer
    from fedfogids.server.aggregator import fedavg
    from fedfogids.server.early_stopper import EarlyStopper

    logger.info("Loading dataset '%s' for privacy sweep", dataset_name)
    df = load_dataset(dataset_name, data_dir)
    X, y = preprocess(df)

    n_nodes = config.get("n_nodes", 5)
    seed = config.get("seed", 42)
    n_rounds = config.get("n_rounds", 30)
    delta = float(config.get("delta", 1e-5))
    clip_c = float(config.get("clip_c", 1.0))
    alpha = float(config.get("alpha", 0.5))

    partition = dirichlet_partition(
        X, y,
        n_nodes=n_nodes,
        alpha=alpha,
        val_fraction=float(config.get("val_fraction", 0.15)),
        test_fraction=float(config.get("test_fraction", 0.15)),
        seed=seed,
    )

    n_total = sum(len(nd["X_train"]) for nd in partition["nodes"])
    sampling_rate = 1.0 / max(1, n_nodes)

    results = []
    for eps in epsilon_values:
        logger.info("Privacy sweep: ε=%.3f", eps)
        sigma = compute_sigma(eps, delta, clip_c, n_rounds, sampling_rate)

        dp = DPMechanism(clip_c=clip_c, sigma=sigma)
        accountant = MomentsAccountant()
        ledger = ProvenanceLedger()
        stopper = EarlyStopper(
            patience=config.get("early_stop_patience", 3),
            epsilon_cap=config.get("epsilon_cap"),
        )

        fog_nodes = []
        for i, node_data in enumerate(partition["nodes"]):
            node = FogNode(
                node_id=i,
                local_data=node_data,
                dp_mechanism=dp,
                afso_params=config,
                seed=seed + i,
            )
            node.initialize()
            fog_nodes.append(node)

        server = FederatedServer(
            fog_nodes=fog_nodes,
            global_test=partition["global_test"],
            aggregator_fn=fedavg,
            blockchain=ledger,
            accountant=accountant,
            early_stopper=stopper,
            n_rounds=n_rounds,
            sampling_rate=sampling_rate,
            delta=delta,
            epsilon=eps,
            dp_sigma=sigma,
        )
        history = server.run()
        fm = history["final_global_metrics"]

        results.append({
            "epsilon": eps,
            "sigma": sigma,
            "f1_macro": fm.get("f1_macro", 0.0),
            "auc_ovr": fm.get("auc_ovr", 0.0),
            "mcc": fm.get("mcc", 0.0),
            "accuracy": fm.get("accuracy", 0.0),
            "total_rounds": history["total_rounds"],
        })
        logger.info("ε=%.3f → F1=%.4f AUC=%.4f", eps, results[-1]["f1_macro"], results[-1]["auc_ovr"])

    return results
