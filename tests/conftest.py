import shutil

import pytest

from quadarena.params import Quad


@pytest.fixture
def quad():
    return Quad()


def pytest_collection_modifyitems(config, items):
    if shutil.which("nvcc") and shutil.which("nvidia-smi"):
        return
    skip = pytest.mark.skip(reason="no NVIDIA GPU or nvcc")
    for item in items:
        if "gpu" in item.keywords:
            item.add_marker(skip)
