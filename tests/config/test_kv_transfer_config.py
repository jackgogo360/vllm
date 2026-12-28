# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for KVTransferConfig and hisparse_host_pool_gib validation."""

import math

import pytest

from vllm.config.kv_transfer import KVTransferConfig, hisparse_host_pool_gib

pytestmark = pytest.mark.cpu_test


def _hisparse_config(extra_config: dict) -> KVTransferConfig:
    return KVTransferConfig(
        kv_connector="HiSparseConnector",
        kv_role="kv_both",
        kv_connector_extra_config=extra_config,
    )


def test_hisparse_host_pool_gib_returns_none_when_unconfigured():
    assert hisparse_host_pool_gib(None) is None
    assert (
        hisparse_host_pool_gib(
            KVTransferConfig(kv_connector="NixlConnector", kv_role="kv_both")
        )
        is None
    )


@pytest.mark.parametrize(("value", "expected"), [(1, 1.0), (0.5, 0.5), ("2.5", 2.5)])
def test_hisparse_host_pool_gib_accepts_positive_finite_numbers(value, expected):
    assert hisparse_host_pool_gib(_hisparse_config({"host_pool_gib": value})) == (
        expected
    )


@pytest.mark.parametrize(
    ("extra_config", "match"),
    [
        ({}, "requires host_pool_gib"),
        ({"host_pool_gib": None}, "requires host_pool_gib"),
        ({"host_pool_gib": True}, "must be a number"),
        ({"host_pool_gib": False}, "must be a number"),
        ({"host_pool_gib": "invalid"}, "must be a number"),
        ({"host_pool_gib": 0}, "must be positive and finite"),
        ({"host_pool_gib": -1}, "must be positive and finite"),
        ({"host_pool_gib": math.nan}, "must be positive and finite"),
        ({"host_pool_gib": math.inf}, "must be positive and finite"),
        ({"host_pool_gib": -math.inf}, "must be positive and finite"),
        ({"host_pool_gib": "nan"}, "must be positive and finite"),
        ({"host_pool_gib": "inf"}, "must be positive and finite"),
    ],
)
def test_hisparse_host_pool_gib_rejects_invalid_values(extra_config, match):
    with pytest.raises(ValueError, match=match):
        hisparse_host_pool_gib(_hisparse_config(extra_config))


def test_hisparse_host_pool_gib_rejects_invalid_value_in_multi_connector():
    cfg = KVTransferConfig(
        kv_connector="MultiConnector",
        kv_role="kv_both",
        kv_connector_extra_config={
            "connectors": [
                {
                    "kv_connector": "HiSparseConnector",
                    "kv_role": "kv_both",
                    "kv_connector_extra_config": {"host_pool_gib": True},
                }
            ]
        },
    )
    with pytest.raises(ValueError, match="must be a number"):
        hisparse_host_pool_gib(cfg)
