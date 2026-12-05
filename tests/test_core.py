"""Fast CPU unit tests verifying the core math, masking, delta I/O, grading, and CIs."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from fisher_drift.data import grade_boxed_math, last_boxed
from fisher_drift.eval.behavior import extract_mmlu_pro_choice
from fisher_drift.eval.bfcl import grade_bfcl_response
from fisher_drift.eval.kl import exact_kl_rows
from fisher_drift.fisher import fisher_share, split_half_top_overlap
from fisher_drift.masks import (
    build_controlled_five_masks,
    build_random_baselines,
    forecast_relative_drift,
)
from fisher_drift.modeling import FlatParams, apply_delta, save_delta, verify_delta
from fisher_drift.stats import paired_bootstrap_diff, paired_bootstrap_kl_ratio


def test_flat_params_and_delta_roundtrip(tmp_path: Path) -> None:
    torch.manual_seed(0)
    base = nn.Sequential(nn.Linear(8, 16), nn.Linear(16, 4))
    trained = nn.Sequential(nn.Linear(8, 16), nn.Linear(16, 4))
    trained.load_state_dict(base.state_dict())

    flat_base = FlatParams(base)
    flat_trained = FlatParams(trained)
    mask = np.array([0, 5, 17, 42, 100], dtype=np.int64)

    with torch.no_grad():
        for idx in mask:
            for p, off in zip(flat_trained.params, flat_trained.offsets):
                if off <= idx < off + p.numel():
                    p.view(-1)[idx - off] += 0.25

    delta_path = tmp_path / "delta.f32"
    save_delta(delta_path, flat_trained, reference_flat=flat_base)
    sha = verify_delta(delta_path, flat_base.numel, mask_indices=mask)
    assert len(sha) == 64

    reconstructed = nn.Sequential(nn.Linear(8, 16), nn.Linear(16, 4))
    reconstructed.load_state_dict(base.state_dict())
    apply_delta(reconstructed, delta_path)
    for p1, p2 in zip(trained.parameters(), reconstructed.parameters()):
        assert torch.allclose(p1, p2, atol=1e-6)


def test_exact_kl_rows_properties() -> None:
    z0 = torch.randn(10, 50)
    assert torch.allclose(exact_kl_rows(z0, z0), torch.zeros(10, dtype=torch.float64), atol=1e-6)
    z1 = z0 + 0.5 * torch.randn(10, 50)
    kl = exact_kl_rows(z0, z1)
    assert (kl > 0).all()


def test_controlled_five_masks_and_forecast() -> None:
    rng = np.random.default_rng(7)
    n_params = 20_000
    segments = [
        ("layer0.q", 0, 5_000),
        ("layer0.k", 5_000, 10_000),
        ("layer1.up", 10_000, 15_000),
        ("layer1.down", 15_000, 20_000),
    ]
    f_math = rng.exponential(scale=1.0, size=n_params).astype(np.float32)
    f_chat = rng.exponential(scale=1.0, size=n_params).astype(np.float32)

    masks = build_controlled_five_masks(
        f_math=f_math,
        f_chat_build=f_chat,
        segments=segments,
        trainable_fraction=0.01,
        candidate_fraction=0.10,
        band_targets=(0.25, 0.75),
        seed=0,
    )
    assert set(masks) == {"protect", "low_band", "high_band", "layout", "anti"}

    starts = np.array([s[1] for s in segments])
    ref_counts = np.bincount(np.searchsorted(starts, masks["protect"], side="right") - 1, minlength=4)
    for name, ix in masks.items():
        assert ix.size == 200
        assert np.unique(ix).size == 200
        counts = np.bincount(np.searchsorted(starts, ix, side="right") - 1, minlength=4)
        assert np.array_equal(counts, ref_counts), f"{name} broke per-matrix count matching"

    fc = forecast_relative_drift(masks, f_math, f_chat, reference_mask="layout")
    assert fc["layout"]["predicted_chat_drift_vs_ref"] == 1.0
    assert (
        fc["protect"]["predicted_chat_drift_vs_ref"]
        < fc["low_band"]["predicted_chat_drift_vs_ref"]
        < fc["high_band"]["predicted_chat_drift_vs_ref"]
        < fc["anti"]["predicted_chat_drift_vs_ref"]
    )

    rands = build_random_baselines(f_math, trainable_fraction=0.01, candidate_fraction=0.10, seed=0)
    assert rands["same_pool_random"].size == 200
    assert rands["data_free_random"].size == 200


def test_fisher_helpers() -> None:
    f = np.arange(1, 1001, dtype=np.float32)
    assert abs(fisher_share(f, np.arange(1000)) - 1.0) < 1e-6
    assert split_half_top_overlap(f, f, fraction=0.01) == 1.0


def test_graders_and_bootstrap() -> None:
    assert last_boxed(r"Therefore \boxed{\frac{1}{2}}.") == r"\frac{1}{2}"
    assert grade_boxed_math(r"Final: \boxed{42}", "42") == 1.0
    assert grade_boxed_math(r"Final: \boxed{41}", "42") == 0.0

    gold = [{"get_weather": {"city": ["Boston"], "unit": ["celsius", ""]}}]
    good = '<tool_call>\n{"name": "get_weather", "arguments": {"city": "Boston"}}\n</tool_call>'
    bad = '<tool_call>\n{"name": "wrong_fn", "arguments": {"city": "Boston"}}\n</tool_call>'
    assert grade_bfcl_response(good, gold)["pass"] == 1.0
    assert grade_bfcl_response(bad, gold)["pass"] == 0.0

    ci = paired_bootstrap_diff([1, 1, 1, 1, 1], [0, 0, 0, 0, 0], n_resamples=200, confidence=0.90)
    assert ci["mean"] == 100.0 and ci["ci"] == [100.0, 100.0]

    kl_ci = paired_bootstrap_kl_ratio([2.0, 2.0, 2.0], [1.0, 1.0, 1.0], n_resamples=200)
    assert kl_ci["ratio"] == 2.0

    assert extract_mmlu_pro_choice("Step by step... The answer is (G).") == "G"

    cfg_path = Path(__file__).resolve().parents[1] / "configs" / "paper_defaults.json"
    cfg = json.loads(cfg_path.read_text())
    assert cfg["student_model"] == "Qwen/Qwen3-1.7B"
    assert cfg["table1_five_mask"]["seeds"] == [0, 1, 2]
    assert len(cfg["table2_methods"]) == 6
