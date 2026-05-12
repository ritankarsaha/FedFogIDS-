"""Ablation study: compare FedFogIDS components in isolation."""

import logging

import numpy as np

logger = logging.getLogger(__name__)


def run_ablation(dataset_name: str, data_dir: str, config: dict) -> dict:
    """Run 4 ablation configurations on shared data partition.

    Configs: baseline, smote_only, afso_only, full.
    Returns mapping config_name → metrics dict.
    """
    from fedfogids.data.loader import load_dataset
    from fedfogids.data.preprocessor import preprocess
    from fedfogids.data.partitioner import dirichlet_partition
    from fedfogids.privacy.dp_mechanism import DPMechanism
    from fedfogids.privacy.moments_accountant import MomentsAccountant
    from fedfogids.privacy.sigma_calculator import compute_sigma
    from fedfogids.blockchain.ledger import ProvenanceLedger
    from fedfogids.fog.fog_node import FogNode
    from fedfogids.server.federated_server import FederatedServer
    from fedfogids.server.aggregator import fedavg
    from fedfogids.server.early_stopper import EarlyStopper

    logger.info("Loading dataset '%s' for ablation", dataset_name)
    df = load_dataset(dataset_name, data_dir)
    X, y = preprocess(df)

    n_nodes = config.get("n_nodes", 5)
    seed = config.get("seed", 42)
    n_rounds = config.get("n_rounds", 30)
    delta = float(config.get("delta", 1e-5))
    clip_c = float(config.get("clip_c", 1.0))
    epsilon = float(config.get("epsilon", 1.0))
    alpha = float(config.get("alpha", 0.5))
    sampling_rate = 1.0 / max(1, n_nodes)

    partition = dirichlet_partition(
        X, y,
        n_nodes=n_nodes,
        alpha=alpha,
        val_fraction=float(config.get("val_fraction", 0.15)),
        test_fraction=float(config.get("test_fraction", 0.15)),
        seed=seed,
    )

    sigma = compute_sigma(epsilon, delta, clip_c, n_rounds, sampling_rate)

    ablation_configs = {
        "baseline": {"use_smote": False, "use_afso": False},
        "smote_only": {"use_smote": True,  "use_afso": False},
        "afso_only":  {"use_smote": False, "use_afso": True},
        "full":       {"use_smote": True,  "use_afso": True},
    }

    results = {}

    for config_name, flags in ablation_configs.items():
        logger.info("Ablation: %s (use_smote=%s use_afso=%s)",
                    config_name, flags["use_smote"], flags["use_afso"])

        dp = DPMechanism(clip_c=clip_c, sigma=sigma)
        accountant = MomentsAccountant()
        ledger = ProvenanceLedger()
        stopper = EarlyStopper(
            patience=config.get("early_stop_patience", 3),
            epsilon_cap=config.get("epsilon_cap"),
        )

        ablation_cfg = dict(config)
        ablation_cfg["_use_smote"] = flags["use_smote"]
        ablation_cfg["_use_afso"] = flags["use_afso"]

        fog_nodes = []
        for i, node_data in enumerate(partition["nodes"]):
            node = FogNode(
                node_id=i,
                local_data=node_data,
                dp_mechanism=dp,
                afso_params=ablation_cfg,
                seed=seed + i,
            )
            if flags["use_afso"]:
                node.initialize()
            else:
                node.best_params = {
                    "learning_rate": 0.1,
                    "max_depth": 6,
                    "n_estimators": 100,
                    "subsample": 0.8,
                    "reg_alpha": 0.0,
                    "reg_lambda": 1.0,
                }
            fog_nodes.append(node)

        if not flags["use_smote"]:
            # Monkey-patch balance to be a no-op for this config
            import fedfogids.data.smote_balancer as _sb
            _orig_balance = _sb.balance
            _sb.balance = lambda X, y, seed: (X, y)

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
            epsilon=epsilon,
            dp_sigma=sigma,
        )
        history = server.run()

        if not flags["use_smote"]:
            _sb.balance = _orig_balance

        results[config_name] = history["final_global_metrics"]
        logger.info("Ablation '%s': F1=%.4f", config_name,
                    results[config_name].get("f1_macro", 0))

    return results
