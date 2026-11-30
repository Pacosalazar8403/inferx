"""Tests for per-backend prices in the gateway config."""

import textwrap
from pathlib import Path

import pytest
from pydantic import ValidationError

from inferx.cost import Pricing
from inferx.gateway_config import DEFAULT_CONFIG, build_prices, load_config

REPO_ROOT = Path(__file__).resolve().parent.parent

PRICED_CONFIG = """
[routing]
small_backend = "small"
large_backend = "large"
max_small_prompt_chars = 100

[[backends]]
type = "mock"
name = "small"

[backends.pricing]
usd_per_million_input_tokens = 0.15
usd_per_million_output_tokens = 0.60

[[backends]]
type = "openai"
name = "large"
base_url = "http://model-server.test/v1"
model = "big-model"

[backends.pricing]
usd_per_million_input_tokens = 2.5
usd_per_million_output_tokens = 10.0

[[backends]]
type = "mock"
name = "unpriced"
"""


def write_config(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "gateway.toml"
    path.write_text(textwrap.dedent(text))
    return path


def test_loads_prices_for_each_backend(tmp_path: Path) -> None:
    config = load_config(write_config(tmp_path, PRICED_CONFIG))

    prices = build_prices(config)

    assert prices["small"] == Pricing(
        usd_per_million_input_tokens=0.15, usd_per_million_output_tokens=0.60
    )
    assert prices["large"] == Pricing(
        usd_per_million_input_tokens=2.5, usd_per_million_output_tokens=10.0
    )


def test_backend_without_prices_has_unknown_cost(tmp_path: Path) -> None:
    config = load_config(write_config(tmp_path, PRICED_CONFIG))

    assert "unpriced" not in build_prices(config)


def test_zero_prices_are_allowed(tmp_path: Path) -> None:
    text = PRICED_CONFIG.replace("= 0.15", "= 0").replace("= 0.60", "= 0")
    config = load_config(write_config(tmp_path, text))

    assert build_prices(config)["small"] == Pricing(
        usd_per_million_input_tokens=0.0, usd_per_million_output_tokens=0.0
    )


@pytest.mark.parametrize(
    ("old", "new"),
    [
        pytest.param("= 0.15", "= -0.15", id="negative"),
        pytest.param("= 0.15", "= inf", id="infinite"),
        pytest.param("= 0.15", "= nan", id="not-a-number"),
        pytest.param("usd_per_million_output_tokens = 0.60\n", "", id="missing-output-price"),
        pytest.param("usd_per_million_input_tokens = 0.15", "usd_per_milion_input_tokens = 0.15", id="misspelled"),
    ],
)
def test_rejects_invalid_pricing(tmp_path: Path, old: str, new: str) -> None:
    text = PRICED_CONFIG.replace(old, new)
    assert text != PRICED_CONFIG, "the replacement did not change the config"

    with pytest.raises(ValidationError):
        load_config(write_config(tmp_path, text))


def test_default_config_prices_both_mock_backends() -> None:
    assert set(build_prices(DEFAULT_CONFIG)) == {"mock-small", "mock-large"}


@pytest.mark.parametrize("name", ["ollama.toml", "compose-demo.toml"])
def test_example_configs_price_every_backend(name: str) -> None:
    config = load_config(REPO_ROOT / "config" / name)

    assert set(build_prices(config)) == {backend.name for backend in config.backends}
