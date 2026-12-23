"""CPU regression checks for evaluation outputs, scoring and checkpoint statistics."""
import copy
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from evaluation.libero_mot.summarize import print_summary
from tools.eval_output import bind_output


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def test_resume_requires_matching_content_and_settings(self):
        folder = self.root / "run"
        folder.mkdir()
        ckpt = self.root / "model.pt"
        ckpt.write_bytes(b"version 1")
        bind_output(folder, ckpt, False, ["seed=7"])
        bind_output(folder, ckpt, True, ["seed=7"])
        for resume, settings in [(False, ["seed=7"]), (True, ["seed=8"])]:
            with self.assertRaises(ValueError):
                bind_output(folder, ckpt, resume, settings)
        ckpt.write_bytes(b"version 2")
        with self.assertRaises(ValueError):
            bind_output(folder, ckpt, True, ["seed=7"])
        (folder / "evaluation_run.json").unlink()
        (folder / "summary.json").write_text("{}")
        with self.assertRaises(ValueError):
            bind_output(folder, ckpt, True, ["seed=7"])

    def test_plus_groups_across_suites_and_weights_by_episode(self):
        suites = ["libero_goal", "libero_10"]
        categories = {suites[0]: ["Noise"], suites[1]: ["Noise", "Light"]}
        (self.root / "plus_categories.json").write_text(json.dumps(categories))
        for suite, task, wins, trials in [(suites[0], 0, 1, 1), (suites[1], 0, 0, 2), (suites[1], 1, 1, 1)]:
            parts = self.root / suite / "_parts"
            parts.mkdir(parents=True, exist_ok=True)
            result = dict(task_id=task, successes=wins, total_episodes=trials, episode_indices=list(range(trials)))
            (parts / f"task{task}_results.json").write_text(json.dumps(result))
        print_summary(self.root, suites)
        summary = json.loads((self.root / "summary.json").read_text())
        self.assertEqual(summary["overall"]["success_rate"], 50.0)
        self.assertAlmostEqual(summary["perturbation_stats"]["Noise"]["success_rate"], 100 / 3)
        self.assertEqual(summary["perturbation_stats"]["Light"]["success_rate"], 100.0)
        (parts / "duplicate_results.json").write_text(json.dumps(result))
        with self.assertRaisesRegex(ValueError, "Duplicate episode"):
            print_summary(self.root, suites)

    def test_normalization_is_selected_at_training_or_checkpoint_load(self):
        from copper_config import libero_config, robotwin_config, prepare_training_norm
        from wan_va.modules.policy_checkpoint import configure_policy, checkpoint_stats

        (self.root / "vjepa_spatial_norm.json").write_text("{}")
        with patch.dict(os.environ, {"DATASET_DIR": str(self.root), "ROBOTWIN_DATASET_DIR": str(self.root)}):
            for cfg in [libero_config(), robotwin_config()]:
                with self.assertRaisesRegex(ValueError, "checkpoint_normalization"):
                    configure_policy(cfg, {}, views=cfg.num_views, action_dim=cfg.action_dim)
                with self.assertRaisesRegex(ValueError, "action"):
                    checkpoint_stats(cfg, "action")
                with self.assertRaisesRegex(ValueError, "proprio"):
                    checkpoint_stats(cfg, "proprio")
                train = copy.deepcopy(cfg)
                train.dataset_path = str(self.root / "missing")
                with patch.dict(os.environ, {"MODE": "online"}):
                    prepare_training_norm(train)
                self.assertEqual(len(train.dino_spatial_mean), train.teacher_dim)
                self.assertNotIn("dino_spatial_mean", cfg)
