"""FedFogIDS entry point: orchestrate a complete federated IDS run."""

import argparse
import json
import logging
import os
import random
import sys

import numpy as np
import yaml

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments, with config file as base."""
    p = argparse.ArgumentParser(description="FedFogIDS — Federated Fog IDS with DP")
    p.add_argument("--dataset",    default="bot_iot",
                   choices=["bot_iot", "ton_iot", "cicids_2018"])
    p.add_argument("--data-dir",   default="data/raw/")
    p.add_argument("--nodes",      type=int,   default=None)
    p.add_argument("--rounds",     type=int,   default=None)
    p.add_argument("--epsilon",    type=float, default=None)
    p.add_argument("--delta",      type=float, default=None)
    p.add_argument("--alpha",      type=float, default=None)
    p.add_argument("--seed",       type=int,   default=None)
    p.add_argument("--output-dir", default=None)
    p.add_argument("--sweep",      action="store_true",
                   help="Run full privacy sweep across all epsilon values")
    p.add_argument("--ablation",   action="store_true",
                   help="Run ablation study")
    p.add_argument("--config",     default="configs/default.yaml")
    return p.parse_args()


def _set_seed(seed: int) -> None:
    """Set global random seeds for reproducibility."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)


def main() -> None:
    """Main entry point for FedFogIDS."""
    args = parse_args()

    # 1. Load config yaml, override with CLI args
    config: dict = {}
    if os.path.exists(args.config):
        with open(args.config) as f:
            config = yaml.safe_load(f) or {}
    else:
        logger.warning("Config file %s not found, using defaults.", args.config)

    if args.nodes is not None:
        config["n_nodes"] = args.nodes
    if args.rounds is not None:
        config["n_rounds"] = args.rounds
    if args.epsilon is not None:
        config["epsilon"] = args.epsilon
    if args.delta is not None:
        config["delta"] = args.delta
    if args.alpha is not None:
        config["alpha"] = args.alpha
    if args.seed is not None:
        config["seed"] = args.seed
    if args.output_dir is not None:
        config["output_dir"] = args.output_dir
    config["dataset"] = args.dataset
    config["data_dir"] = args.data_dir

    output_dir = config.get("output_dir", "results/")
    os.makedirs(output_dir, exist_ok=True)
    raw_dir = os.path.join(output_dir, "raw")
    os.makedirs(raw_dir, exist_ok=True)

    # 2. Set global seed
    seed = int(config.get("seed", 42))
    _set_seed(seed)

    # 3. Load + preprocess dataset
    from fedfogids.data.loader import load_dataset
    from fedfogids.data.preprocessor import preprocess
    logger.info("Loading dataset: %s", args.dataset)
    df = load_dataset(args.dataset, args.data_dir)
    X, y = preprocess(df)
    logger.info("Data shape: X=%s classes=%d", X.shape, len(np.unique(y)))

    # 4. Partition data
    from fedfogids.data.partitioner import dirichlet_partition
    n_nodes = int(config.get("n_nodes", 5))
    partition = dirichlet_partition(
        X, y,
        n_nodes=n_nodes,
        alpha=float(config.get("alpha", 0.5)),
        val_fraction=float(config.get("val_fraction", 0.15)),
        test_fraction=float(config.get("test_fraction", 0.15)),
        seed=seed,
    )

    # 5. Compute sigma from epsilon
    from fedfogids.privacy.sigma_calculator import compute_sigma
    n_rounds = int(config.get("n_rounds", 30))
    epsilon = float(config.get("epsilon", 1.0))
    delta = float(config.get("delta", 1e-5))
    clip_c = float(config.get("clip_c", 1.0))
    sampling_rate = 1.0 / max(1, n_nodes)
    sigma = compute_sigma(epsilon, delta, clip_c, n_rounds, sampling_rate)
    logger.info("Computed sigma=%.4f for ε=%.4f δ=%.2e", sigma, epsilon, delta)

    # 6. Initialise DP components
    from fedfogids.privacy.dp_mechanism import DPMechanism
    from fedfogids.privacy.moments_accountant import MomentsAccountant
    from fedfogids.blockchain.ledger import ProvenanceLedger
    dp = DPMechanism(clip_c=clip_c, sigma=sigma)
    accountant = MomentsAccountant()
    ledger = ProvenanceLedger()

    # 7. Initialise FogNodes (runs AFSO per node)
    from fedfogids.fog.fog_node import FogNode
    fog_nodes = []
    for i, node_data in enumerate(partition["nodes"]):
        node = FogNode(
            node_id=i,
            local_data=node_data,
            dp_mechanism=dp,
            afso_params=config,
            seed=seed + i,
        )
        logger.info("Initialising node %d (running AFSO)...", i)
        node.initialize()
        fog_nodes.append(node)

    # 8. Initialise FederatedServer
    from fedfogids.server.federated_server import FederatedServer
    from fedfogids.server.aggregator import fedavg
    from fedfogids.server.early_stopper import EarlyStopper

    epsilon_cap = config.get("epsilon_cap")
    if epsilon_cap is not None:
        epsilon_cap = float(epsilon_cap)

    stopper = EarlyStopper(
        patience=int(config.get("early_stop_patience", 3)),
        epsilon_cap=epsilon_cap,
    )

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

    # 9. Run federated training
    logger.info("Starting federated training: %d nodes, up to %d rounds", n_nodes, n_rounds)
    history = server.run()

    round_history = history["rounds"]
    final_metrics = history["final_global_metrics"]
    total_rounds = history["total_rounds"]

    # Save raw round history
    with open(os.path.join(raw_dir, "round_history.json"), "w") as f:
        json.dump(round_history, f, indent=2, default=str)
    with open(os.path.join(raw_dir, "blockchain_chain.json"), "w") as f:
        json.dump(ledger.to_dict(), f, indent=2, default=str)

    # 10. Privacy sweep
    sweep_results = None
    if args.sweep:
        logger.info("Running privacy sweep...")
        from fedfogids.eval.privacy_sweep import run_privacy_sweep
        sweep_results = run_privacy_sweep(args.dataset, args.data_dir, config)
        with open(os.path.join(raw_dir, "privacy_sweep.json"), "w") as f:
            json.dump(sweep_results, f, indent=2, default=str)

    # 11. Ablation study
    ablation_results = None
    if args.ablation:
        logger.info("Running ablation study...")
        from fedfogids.eval.ablation import run_ablation
        ablation_results = run_ablation(args.dataset, args.data_dir, config)
        with open(os.path.join(raw_dir, "ablation.json"), "w") as f:
            json.dump(ablation_results, f, indent=2, default=str)

    # 12. Save all plots
    from fedfogids.eval.plotter import Plotter
    plotter = Plotter(output_dir)
    plotter.plot_convergence(round_history)
    plotter.plot_blockchain_latency(round_history)
    plotter.plot_resource_usage(round_history)

    # Global confusion matrix + ROC if we have predictions
    X_test = partition["global_test"]["X"]
    y_test = partition["global_test"]["y"]
    if len(X_test) > 0 and fog_nodes:
        try:
            y_pred, y_prob = fog_nodes[0].predict(X_test)
            plotter.plot_confusion_matrix(y_test, y_pred, "global")
            plotter.plot_roc_curves(y_test, y_prob, "global")
        except Exception as exc:
            logger.warning("Could not generate confusion/ROC plots: %s", exc)

    if sweep_results:
        plotter.plot_privacy_utility(sweep_results)
    if ablation_results:
        plotter.plot_ablation(ablation_results)

    # 13. Generate HTML report
    from fedfogids.eval.report import generate_report
    report_path = os.path.join(output_dir, "report.html")
    generate_report(
        run_config=config,
        round_history=round_history,
        final_metrics=final_metrics,
        privacy_sweep=sweep_results,
        ablation=ablation_results,
        plot_dir=os.path.join(output_dir, "plots"),
        output_path=report_path,
    )

    # 14. Print summary table
    blockchain_verified = history["blockchain_verified"]
    avg_latency = (
        sum(r.get("block_latency_ms", 0) for r in round_history) / max(1, len(round_history))
    )
    current_epsilon = round_history[-1].get("epsilon_total", 0) if round_history else 0

    early_stop_str = (
        f"{total_rounds} / {n_rounds} (early stop)" if total_rounds < n_rounds
        else f"{total_rounds} / {n_rounds}"
    )

    print()
    print("=== FedFogIDS Results ===")
    print(f"Dataset:        {args.dataset}")
    print(f"Nodes:          {n_nodes}")
    print(f"Rounds:         {early_stop_str}")
    print(f"Privacy:        ε={epsilon:.2f}, δ={delta:.0e}")
    print("─" * 33)
    print(f"Global F1-macro:    {final_metrics.get('f1_macro', 0)*100:.2f}%")
    print(f"Global AUC:         {final_metrics.get('auc_ovr', 0):.4f}")
    print(f"Global MCC:         {final_metrics.get('mcc', 0):.4f}")
    print(f"Global Accuracy:    {final_metrics.get('accuracy', 0)*100:.2f}%")
    print("─" * 33)
    print(f"Blockchain blocks:  {len(ledger)}")
    print(f"Chain verified:     {blockchain_verified}")
    print(f"Avg block latency:  {avg_latency:.1f} ms")
    print("─" * 33)
    print(f"Report saved:       {report_path}")
    print(f"Plots saved:        {os.path.join(output_dir, 'plots')}/")
    print()

    sys.exit(0)


if __name__ == "__main__":
    main()
