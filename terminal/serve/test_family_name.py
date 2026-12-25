"""serve/test_family_name.py - the API's model name per model family (NEW-MODELS-PLAN.md T0): the config's
"model_name" wins; without one, the family's ("arch": qwen4exp -> qwen3.8-flash-next, qwen35moe -> qwen3.6-35b-a3b),
and Flash-Next's for a config that names neither (every config setup wrote before).

    python -m unittest serve.test_family_name
"""
from __future__ import annotations

import unittest

from serve.server import FAMILY_MODEL_NAMES, default_model_name


class FamilyName(unittest.TestCase):
    def test_config_name_wins(self):
        self.assertEqual(default_model_name({"model_name": "qwen3.8-flash-next-q2_0", "arch": "qwen35moe"}),
                         "qwen3.8-flash-next-q2_0")

    def test_per_family(self):
        self.assertEqual(default_model_name({"arch": "qwen35moe"}), "qwen3.6-35b-a3b")
        self.assertEqual(default_model_name({"arch": "qwen4exp"}), "qwen3.8-flash-next")

    def test_old_configs(self):
        self.assertEqual(default_model_name({}), "qwen3.8-flash-next")
        self.assertEqual(default_model_name({"arch": "something-else"}), "qwen3.8-flash-next")
        self.assertEqual(set(FAMILY_MODEL_NAMES), {"qwen4exp", "qwen35moe", "glimmer15", "nemochonk"})

    def test_shape_kinds(self):
        # Muse Glimmer 1.5 and NemoChonk-Nano-95B-A7B (serve/glimmer_kind.py, serve/nemochonk_kind.py): the family's name when the config names none
        self.assertEqual(default_model_name({"arch": "glimmer15"}), "muse-glimmer-1.5")
        self.assertEqual(default_model_name({"arch": "nemochonk"}), "nemochonk-nano-95b-a7b")
        self.assertEqual(default_model_name({"arch": "nemochonk", "model_name": "nemochonk-ultra"}), "nemochonk-ultra")


if __name__ == "__main__":
    unittest.main()
