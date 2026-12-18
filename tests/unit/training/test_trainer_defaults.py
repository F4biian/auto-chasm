"""TrainingConfig is the single source of training defaults.

A trainer built without a config must resolve every hyperparameter exactly like one
built with ``TrainingConfig()``, on both backends, and the config seed must reach
the batch shuffle.
"""

from __future__ import annotations

import pytest

from auto_chasm import JointLoss, Model, ProbeConfig
from auto_chasm.config import TrainingConfig
from auto_chasm.trainers.trainer import Trainer

_FIELDS = (
    "learning_rate",
    "weight_decay",
    "grad_clip_norm",
    "batch_size",
    "grad_accum_steps",
    "logging_steps",
    "save_steps",
    "eval_steps",
    "output_dir",
    "lr_schedule",
    "warmup_ratio",
    "seed",
)


def _mlx_model() -> Model:
    from tests.unit.training.test_mixed_precision_oracle import _Cfg, _TinyMlp

    m = Model(_TinyMlp(), None, "mlx")
    m.model.config = _Cfg()
    m.attach_probe(ProbeConfig(name="p", layers=[0]))
    return m


def _torch_model() -> Model:
    pytest.importorskip("torch")
    from tests.unit.training.test_mixed_precision_torch import _model

    return _model()


def _loss() -> JointLoss:
    return JointLoss(weights={"lm_head": 0.0}, losses={"p": "bce"})


def _resolved(trainer: object) -> dict[str, object]:
    return {f: getattr(trainer, f) for f in _FIELDS}


@pytest.mark.parametrize("make", [_mlx_model, _torch_model], ids=["mlx", "torch"])
def test_no_config_equals_default_config(make) -> None:  # noqa: ANN001
    plain = Trainer(model=make(), loss_fn=_loss(), verbose=False)
    configured = Trainer(model=make(), loss_fn=_loss(), config=TrainingConfig(), verbose=False)
    assert _resolved(plain) == _resolved(configured)
    assert plain._mixed_precision == configured._mixed_precision == "fp32"


def test_joint_trainer_no_config_equals_default_config() -> None:
    from auto_chasm.trainers.base import JointTrainer

    plain = JointTrainer(model=_mlx_model(), loss_fn=_loss(), verbose=False)
    configured = JointTrainer(
        model=_mlx_model(), loss_fn=_loss(), config=TrainingConfig(), verbose=False
    )
    fields = [
        f
        for f in _FIELDS
        if f not in ("learning_rate", "weight_decay", "lr_schedule", "warmup_ratio")
    ]
    assert {f: getattr(plain, f) for f in fields} == {f: getattr(configured, f) for f in fields}
    assert plain._base_lr == configured._base_lr == TrainingConfig().learning_rate


def test_setting_one_config_field_keeps_every_other_default() -> None:
    """``TrainingConfig(mixed_precision="bf16")`` changes precision and nothing else."""
    plain = Trainer(model=_mlx_model(), loss_fn=_loss(), verbose=False)
    bf16 = Trainer(
        model=_mlx_model(),
        loss_fn=_loss(),
        config=TrainingConfig(mixed_precision="bf16"),
        verbose=False,
    )
    assert _resolved(plain) == _resolved(bf16)


def test_explicit_kwarg_beats_config() -> None:
    t = Trainer(
        model=_mlx_model(),
        loss_fn=_loss(),
        learning_rate=1e-3,
        config=TrainingConfig(learning_rate=5e-5, batch_size=2),
        verbose=False,
    )
    assert t.learning_rate == 1e-3
    assert t.batch_size == 2


def test_config_seed_makes_the_batch_order_reproducible() -> None:
    data = [{"tokens": [i, i + 1, i + 2], "labels": [1, 1, 1]} for i in range(1, 25)]

    def first_batches(seed: int) -> list[list[int]]:
        t = Trainer(
            model=_mlx_model(),
            loss_fn=_loss(),
            config=TrainingConfig(seed=seed, batch_size=4),
            verbose=False,
        )
        it = t.iterate(data)
        return [next(it)[0].tolist() for _ in range(4)]

    assert first_batches(7) == first_batches(7)
    assert first_batches(7) != first_batches(8)
