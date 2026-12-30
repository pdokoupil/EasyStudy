import os
import tempfile

import pytest

# Isolate DB/secret so the tests never touch a real deployment. This has to happen before any
# test module is imported, because config.py reads the environment at import time.
os.environ["SECRET_KEY"] = "test-secret"
os.environ["DATABASE_URL"] = (
    f"sqlite:///{os.path.join(tempfile.mkdtemp(), 'test.sqlite')}"
)

from app import create_app  # noqa: E402


# Session-scoped: create_app() uses module-level singletons (db/sess/pm), so it must be
# called once per process, not per test (module).
@pytest.fixture(scope="session")
def app():
    application = create_app()
    application.config.update(TESTING=True)
    return application
