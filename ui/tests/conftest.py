import pytest
from django.contrib.auth.models import Group

from ai_udf_transpile import conf
from ai_udf_transpile.backends.fake import FakeBackend, greet
from ai_udf_transpile.catalog import AWAITING_APPROVAL
from ai_udf_transpile.catalog.sqlite import SqliteCatalog
from ai_udf_transpile.keys import canonical_source_from_func
from ai_udf_transpile.worker import process_row


@pytest.fixture(autouse=True)
def _settings(settings):
    settings.SECURE_SSL_REDIRECT = False
    conf.reset_runtime()
    yield
    conf.reset_runtime()


@pytest.fixture
def catalog_path(tmp_path, settings):
    path = tmp_path / "catalog.sqlite"
    settings.AI_UDF_CATALOG_PATH = str(path)
    return path


@pytest.fixture
def parked(catalog_path):
    """A catalog with one row ('k') parked in awaiting_approval, as requireApproval=all leaves it."""
    conf.set_value(conf.REQUIRE_APPROVAL, "all")
    cat = SqliteCatalog(catalog_path)
    cat.insert_pending(
        udf_key="k",
        source_text=canonical_source_from_func(greet),
        param_names=["name"],
        input_types=["string"],
        input_categories=["string"],
        return_type="string",
        spark_version="test",
        closure_fingerprint="",
        captures={},
    )
    assert cat.claim("k", "fake")
    process_row(cat, cat.get("k"), FakeBackend(), spark=None, verify_fn=lambda **k: (True, None))
    assert cat.get("k").status == AWAITING_APPROVAL
    yield cat
    cat.close()


@pytest.fixture
def reviewer(django_user_model):
    user = django_user_model.objects.create_user("alice", password="pw")
    user.groups.add(Group.objects.get(name="reviewers"))
    return user


@pytest.fixture
def reader(django_user_model):
    return django_user_model.objects.create_user("bob", password="pw")


@pytest.fixture
def reviewer_client(client, reviewer):
    client.force_login(reviewer)
    return client


@pytest.fixture
def reader_client(client, reader):
    client.force_login(reader)
    return client
