"""Unit tests for configuration loading."""

import pytest
from src.utils.config import DPOConfig, DPOLossType, load_config


class TestDPOLossType:
    def test_is_average_loss(self):
        assert DPOLossType.dpo_norm.is_average_loss is True
        assert DPOLossType.simpo.is_average_loss is True
        assert DPOLossType.dpo.is_average_loss is False
        assert DPOLossType.wpo.is_average_loss is False

    def test_needs_reference_model(self):
        assert DPOLossType.dpo.needs_reference_model is True
        assert DPOLossType.dpo_norm.needs_reference_model is True
        assert DPOLossType.wpo.needs_reference_model is True
        assert DPOLossType.simpo.needs_reference_model is False


class TestDPOConfig:
    def test_defaults(self):
        config = DPOConfig()
        assert config.loss_type == "dpo_norm"
        assert config.beta == 5.0
        assert config.per_device_train_batch_size == 1

    def test_effective_batch_size(self):
        config = DPOConfig(per_device_train_batch_size=2, gradient_accumulation_steps=8)
        assert config.effective_batch_size == 16

    def test_dpo_loss_type_property(self):
        config = DPOConfig(loss_type="simpo")
        assert config.dpo_loss_type == DPOLossType.simpo


class TestLoadConfig:
    def test_load_yaml(self, tmp_path):
        yaml_content = """
model_name_or_path: "test-model"
beta: 3.0
loss_type: "dpo"
num_epochs: 2
"""
        path = tmp_path / "config.yaml"
        path.write_text(yaml_content)

        config = load_config(str(path))
        assert config.model_name_or_path == "test-model"
        assert config.beta == 3.0
        assert config.loss_type == "dpo"
        assert config.num_epochs == 2
        # Non-overridden defaults should remain.
        assert config.max_seq_length == 2048

    def test_unknown_keys_ignored(self, tmp_path):
        yaml_content = """
model_name_or_path: "test-model"
unknown_key: "should_be_ignored"
"""
        path = tmp_path / "config.yaml"
        path.write_text(yaml_content)

        config = load_config(str(path))
        assert config.model_name_or_path == "test-model"
        assert not hasattr(config, "unknown_key")
