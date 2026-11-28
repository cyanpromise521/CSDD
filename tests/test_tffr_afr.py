import unittest

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from attacks import afr
from fl.client import build_client
from fl.server import FLServer


class TffrAfrTest(unittest.TestCase):
    def setUp(self):
        afr.reset_attackers()
        self.addCleanup(afr.reset_attackers)
        self.params = {"num_clients": 4, "selected_param_fraction": 0.5, "seed": 17}
        features = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
        self.loader = DataLoader(TensorDataset(features, torch.tensor([0, 1])), batch_size=2)

    def client(self, client_type, attack_name=None, start=1, enabled=True):
        return build_client(
            client_id=1, model=nn.Linear(2, 2), train_loader=self.loader,
            device=torch.device("cpu"), lr=0.1, local_steps=2,
            is_malicious=attack_name is not None, attack_name=attack_name,
            client_type=client_type, metadata={
                "attack_params": self.params, "attack_start_round": start,
                "attack_enabled": enabled,
            },
        )

    def assert_states_equal(self, actual, expected):
        self.assertEqual(actual.keys(), expected.keys())
        for key in expected:
            torch.testing.assert_close(actual[key], expected[key], rtol=0, atol=0)

    def test_client_trains_and_uploads_the_afr_sequence(self):
        ordinary = self.client("free_rider", "afr")
        honest = self.client("standard")
        attacker = self.client("tffr_afr", "tffr_afr")
        server = FLServer(nn.Linear(2, 2), [attacker], torch.device("cpu"))
        broadcasts = [
            {"weight": torch.full((2, 2), i / 8), "bias": torch.tensor([i / 4, 0.0])}
            for i in range(4)
        ]
        expected = []
        for index, broadcast in enumerate(broadcasts, 1):
            ordinary_upload = ordinary.local_update(broadcast, index)
            self.assertEqual(ordinary_upload["metrics"]["num_local_steps"], 0)
            results, summary = server.inject_attacks(
                [ordinary_upload], broadcast, index,
                {"enabled": True, "type": "afr", "params": self.params},
            )
            info = summary["per_client"][0]["attack_info"]
            self.assertEqual(info["formula_ready"], index >= 3)
            expected.append(results[0])

        afr.reset_attackers()
        for index, (broadcast, reference) in enumerate(zip(broadcasts, expected), 1):
            with self.subTest(round=index):
                genuine = honest.local_update(broadcast, index)
                upload = attacker.local_update(broadcast, index)
                self.assertEqual(upload["metrics"]["num_local_steps"], 2)
                self.assertGreater(genuine["metrics"]["trained_delta_l2_norm"], 0)
                self.assert_states_equal(attacker.get_model_state(), genuine["trained_state_dict"])
                self.assertFalse(torch.equal(upload["updated_state_dict"]["weight"],
                                             genuine["trained_state_dict"]["weight"]))
                self.assertNotIn("trained_state_dict", upload)
                self.assertNotIn("trained_delta_state_dict", upload)
                self.assert_states_equal(upload["delta_state_dict"], reference["delta_state_dict"])
                self.assert_states_equal(upload["updated_state_dict"], reference["updated_state_dict"])
                results, summary = server.inject_attacks(
                    [upload], broadcast, index,
                    {"enabled": True, "type": "tffr_afr", "params": self.params},
                )
                self.assertEqual(summary["per_client"][0]["attack_name"], "tffr_afr")
                aggregated = server.aggregator.aggregate(broadcast, results, strategy="fedavg_delta")
                self.assert_states_equal(aggregated, reference["updated_state_dict"])

    def test_inactive_attack_uploads_the_genuine_update(self):
        broadcast = {"weight": torch.zeros(2, 2), "bias": torch.zeros(2)}
        genuine = self.client("standard").local_update(broadcast, 1)
        for enabled, start in [(False, 1), (True, 2)]:
            with self.subTest(enabled=enabled, start=start):
                attacker = self.client("tffr_afr", "tffr_afr", enabled=enabled, start=start)
                upload = attacker.local_update(broadcast, 1)
                self.assert_states_equal(upload["delta_state_dict"], genuine["delta_state_dict"])

    def test_server_rejects_a_genuine_upload_in_an_active_attack_round(self):
        broadcast = {"weight": torch.zeros(2, 2), "bias": torch.zeros(2)}
        client = self.client("standard", "tffr_afr")
        server = FLServer(nn.Linear(2, 2), [client], torch.device("cpu"))
        genuine = client.local_update(broadcast, 1)
        with self.assertRaises(ValueError):
            server.inject_attacks(
                [genuine], broadcast, 1, {"enabled": True, "type": "tffr_afr"},
            )


if __name__ == "__main__":
    unittest.main()
