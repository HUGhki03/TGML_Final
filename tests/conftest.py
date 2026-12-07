"""Shared fixtures for the real recording."""

import pytest


@pytest.fixture(scope="session")
def session():
    from tgml.config import load_config, project_root
    from tgml.data import load_session

    data = load_config()["data"]
    return load_session(
        str(project_root() / data["nwb_path"]),
        bin_s=data["bin_s"],
        min_samples=data["min_tracking_samples"],
    )
