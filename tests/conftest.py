import pytest

from system_app.demo import build_demo_repository, write_demo_bundle


@pytest.fixture
def repository():
    return build_demo_repository(size=60)


@pytest.fixture
def bundle(tmp_path, repository):
    write_demo_bundle(repository, tmp_path, "test-synthetic")
    return tmp_path
