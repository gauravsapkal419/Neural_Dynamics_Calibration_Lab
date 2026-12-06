"""Re-score a saved transcript with no search method involved."""
from .sims.wilson_cowan import simulate
from .scoring import summary_stats, error


def replay_record(record, task):
    errs = [error(summary_stats(simulate(r["params"], seed=task["sim_seed"])), task["target"])
            for r in record["transcript"]]
    return min(errs)
