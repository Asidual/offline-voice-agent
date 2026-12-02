import pytest


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        "--run-models",
        action="store_true",
        default=False,
        help="run tests marked 'models' (need real models and binaries)",
    )


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    if config.getoption("--run-models"):
        return
    skip = pytest.mark.skip(reason="needs real models/binaries; pass --run-models")
    for item in items:
        if "models" in item.keywords:
            item.add_marker(skip)
