"""Unit tests for DPO loss functions."""

import torch
import pytest

from src.training.losses import dpo_loss, dpo_norm_loss, simpo_loss, wpo_loss, compute_loss
from src.training.reference_cache import TensorCache


@pytest.fixture
def logprobs():
    """Create synthetic log-probabilities for testing."""
    torch.manual_seed(42)
    return {
        "policy_chosen": torch.randn(4),
        "policy_rejected": torch.randn(4),
        "ref_chosen": torch.randn(4),
        "ref_rejected": torch.randn(4),
    }


class TestDPOLoss:
    def test_output_shape(self, logprobs):
        losses, c_rew, r_rew = dpo_loss(
            logprobs["policy_chosen"],
            logprobs["policy_rejected"],
            logprobs["ref_chosen"],
            logprobs["ref_rejected"],
            beta=0.1,
        )
        assert losses.shape == (4,)
        assert c_rew.shape == (4,)
        assert r_rew.shape == (4,)

    def test_loss_positive(self, logprobs):
        losses, _, _ = dpo_loss(
            logprobs["policy_chosen"],
            logprobs["policy_rejected"],
            logprobs["ref_chosen"],
            logprobs["ref_rejected"],
            beta=0.1,
        )
        assert (losses >= 0).all(), "DPO loss should be non-negative"

    def test_perfect_preference(self):
        """When chosen >> rejected, loss should be near zero."""
        chosen = torch.tensor([0.0, 0.0])
        rejected = torch.tensor([-10.0, -10.0])
        ref_c = torch.tensor([0.0, 0.0])
        ref_r = torch.tensor([-10.0, -10.0])

        losses, c_rew, r_rew = dpo_loss(chosen, rejected, ref_c, ref_r, beta=1.0)
        assert losses.mean().item() < 0.01

    def test_beta_scaling(self, logprobs):
        """Higher beta should amplify loss differences."""
        l1, _, _ = dpo_loss(
            logprobs["policy_chosen"], logprobs["policy_rejected"],
            logprobs["ref_chosen"], logprobs["ref_rejected"],
            beta=0.1,
        )
        l2, _, _ = dpo_loss(
            logprobs["policy_chosen"], logprobs["policy_rejected"],
            logprobs["ref_chosen"], logprobs["ref_rejected"],
            beta=5.0,
        )
        # Higher beta should generally produce different (often larger) losses.
        assert not torch.allclose(l1, l2)


class TestSimPOLoss:
    def test_no_reference_needed(self, logprobs):
        losses, c_rew, r_rew = simpo_loss(
            logprobs["policy_chosen"],
            logprobs["policy_rejected"],
            beta=1.0,
            gamma_beta_ratio=0.5,
        )
        assert losses.shape == (4,)

    def test_loss_positive(self, logprobs):
        losses, _, _ = simpo_loss(
            logprobs["policy_chosen"],
            logprobs["policy_rejected"],
            beta=1.0,
        )
        assert (losses >= 0).all()


class TestWPOLoss:
    def test_output_shape(self, logprobs):
        losses, c_rew, r_rew = wpo_loss(
            logprobs["policy_chosen"],
            logprobs["policy_rejected"],
            logprobs["ref_chosen"],
            logprobs["ref_rejected"],
            beta=0.1,
        )
        assert losses.shape == (4,)


class TestComputeLoss:
    def test_dispatch_dpo(self, logprobs):
        cache = TensorCache({
            "reference_chosen_logps": logprobs["ref_chosen"],
            "reference_rejected_logps": logprobs["ref_rejected"],
        })
        batch = {"index": torch.arange(4)}

        losses, c_rew, r_rew = compute_loss(
            loss_type="dpo",
            beta=0.1,
            policy_chosen_logps=logprobs["policy_chosen"],
            policy_rejected_logps=logprobs["policy_rejected"],
            reference_cache=cache,
            batch=batch,
        )
        assert losses.shape == (4,)

    def test_dispatch_simpo(self, logprobs):
        batch = {"index": torch.arange(4)}

        losses, c_rew, r_rew = compute_loss(
            loss_type="simpo",
            beta=1.0,
            policy_chosen_logps=logprobs["policy_chosen"],
            policy_rejected_logps=logprobs["policy_rejected"],
            reference_cache=None,
            batch=batch,
        )
        assert losses.shape == (4,)

    def test_missing_cache_raises(self, logprobs):
        batch = {"index": torch.arange(4)}
        with pytest.raises(AssertionError):
            compute_loss(
                loss_type="dpo",
                beta=0.1,
                policy_chosen_logps=logprobs["policy_chosen"],
                policy_rejected_logps=logprobs["policy_rejected"],
                reference_cache=None,
                batch=batch,
            )


class TestTensorCache:
    def test_indexing(self):
        cache = TensorCache({
            "a": torch.arange(10, dtype=torch.float),
            "b": torch.arange(10, 20, dtype=torch.float),
        })
        result = cache[torch.tensor([0, 5, 9])]
        assert result["a"].tolist() == [0.0, 5.0, 9.0]
        assert result["b"].tolist() == [10.0, 15.0, 19.0]

    def test_save_load(self, tmp_path):
        cache = TensorCache({
            "x": torch.randn(5),
        })
        path = str(tmp_path / "cache.pt")
        cache.to_disk(path)
        loaded = TensorCache.from_disk(path)
        assert torch.allclose(cache.tensors["x"], loaded.tensors["x"])
