# -*- coding: utf-8 -*-
"""
Author: Tencent AI Arena Authors
"""

from kaiwudrl.common.monitor.metrics_utils import collect_training_metrics


def get_training_metrics():
    """Fetch training metrics for robot_vacuum project."""
    metrics_dict = {
        "basic": {
            "train_global_step": "sum",
            "actor_predict_succ_cnt": "sum",
            "sample_production_and_consumption_ratio": "avg",
            "episode_cnt": "sum",
            "sample_receive_cnt": "sum",
            "actor_load_last_model_succ_cnt": "sum",
        },
        "algorithm": {
            "reward": "avg",
            "total_loss": "avg",
            "value_loss": "avg",
            "policy_loss": "avg",
            "entropy_loss": "avg",
        },
        "env": {
            "total_score": "avg",
            "clean_score": "avg",
            "total_map": "avg",
            "map_random": "avg",
            "max_steps": "avg",
            "finished_steps": "avg",
            "total_charger": "avg",
            "charge_count": "avg",
            "remaining_charge": "avg",
        },
    }
    return collect_training_metrics(metrics_dict)
