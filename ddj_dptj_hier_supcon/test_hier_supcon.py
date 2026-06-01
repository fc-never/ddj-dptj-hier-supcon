import math
import unittest

import torch

from hier_supcon_ddj_dptj import (
    HierSupConNet,
    label_to_jammer_presence,
    supervised_contrastive_loss,
)


class LabelMappingTests(unittest.TestCase):
    def test_label_to_jammer_presence_maps_four_classes(self):
        labels = torch.tensor([0, 1, 2, 3])

        jammer, presence = label_to_jammer_presence(labels)

        self.assertEqual(jammer.tolist(), [0, 0, 1, 1])
        self.assertEqual(presence.tolist(), [0, 1, 0, 1])


class SupConLossTests(unittest.TestCase):
    def test_supervised_contrastive_loss_is_lower_for_clustered_same_class_features(self):
        labels = torch.tensor([0, 0, 1, 1])
        clustered = torch.tensor(
            [
                [1.0, 0.0],
                [0.98, 0.02],
                [0.0, 1.0],
                [0.02, 0.98],
            ],
            dtype=torch.float32,
        )
        mixed = torch.tensor(
            [
                [1.0, 0.0],
                [0.0, 1.0],
                [0.98, 0.02],
                [0.02, 0.98],
            ],
            dtype=torch.float32,
        )

        clustered_loss = supervised_contrastive_loss(clustered, labels, temperature=0.2)
        mixed_loss = supervised_contrastive_loss(mixed, labels, temperature=0.2)

        self.assertTrue(math.isfinite(float(clustered_loss)))
        self.assertLess(float(clustered_loss), float(mixed_loss))


class ModelShapeTests(unittest.TestCase):
    def test_model_forward_returns_all_training_heads(self):
        model = HierSupConNet(num_classes=4, feature_dim=10, pretrained=False)
        images = torch.randn(2, 1, 64, 64)
        features = torch.randn(2, 10)

        out = model(images, features)

        self.assertEqual(out["class_logits"].shape, (2, 4))
        self.assertEqual(out["jammer_logits"].shape, (2, 2))
        self.assertEqual(out["presence_logits"].shape, (2, 2))
        self.assertEqual(out["projection"].shape[0], 2)
        self.assertAlmostEqual(float(out["projection"].norm(dim=1).mean()), 1.0, places=5)


if __name__ == "__main__":
    unittest.main()
