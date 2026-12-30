"""Studies, results and participants' details must only be visible to those who manage them.

The guid is part of every participant's join link, so it must never be enough on its own.
"""

import io

import pytest


@pytest.fixture(scope="module", autouse=True)
def studies(app):
    from app import _seed_user, db
    from models import Participation, UserStudy

    csrf_enabled = app.config.get("WTF_CSRF_ENABLED", True)
    app.config["WTF_CSRF_ENABLED"] = False
    with app.app_context():
        for email, admin in [
            ("owner@x.cz", False),
            ("other@x.cz", False),
            ("admin@x.cz", True),
        ]:
            _seed_user(email, "password", admin=admin)
        for i in (1001, 1002):
            db.session.add(
                UserStudy(
                    id=i,
                    creator="owner@x.cz",
                    guid=f"guid-{i}",
                    parent_plugin="fastcompare",
                    settings="{}",
                    active=True,
                    initialized=True,
                )
            )
        db.session.commit()
        db.session.add(
            Participation(participant_email="p@x.cz", user_study_id=1001, gender="f")
        )
        db.session.commit()
    yield
    app.config["WTF_CSRF_ENABLED"] = csrf_enabled


def _client(app, email=None):
    client = app.test_client()
    if email:
        resp = client.post("/login", data={"email": email, "password": "password"})
        assert resp.status_code == 302
    return client


LISTINGS = [
    "/existing-user-studies",
    "/user-studies",
    "/participations",
    "/user-study-participants?user_study_id=1001",
    "/user-participated-user-studies?user_email=p@x.cz",
]
SINGLE_STUDY = [
    "/user-study?user_study_id=1001",
    "/results/fastcompare/guid-1001",
    "/fastcompare/results?guid=guid-1001",
    "/fastcompare/fetch-results/guid-1001",
    "/fastcompare/initialize?guid=guid-1001&continuation_url=/",
]


@pytest.mark.parametrize("url", LISTINGS + SINGLE_STUDY)
def test_reads_need_login(app, url):
    assert _client(app).get(url).status_code == 401


@pytest.mark.parametrize("url", LISTINGS)
def test_listings_only_cover_managed_studies(app, url):
    assert _client(app, "other@x.cz").get(url).get_json() == []
    assert _client(app, "owner@x.cz").get(url).get_json()
    assert _client(app, "admin@x.cz").get(url).get_json()


@pytest.mark.parametrize("url", SINGLE_STUDY)
def test_single_study_is_forbidden_to_others(app, url):
    assert _client(app, "other@x.cz").get(url).status_code == 403


@pytest.mark.parametrize("email", ["owner@x.cz", "admin@x.cz"])
def test_results_are_available_to_managers(app, email):
    client = _client(app, email)
    assert (
        client.get("/user-study?user_study_id=1001").get_json()["guid"] == "guid-1001"
    )
    assert client.get("/results/fastcompare/guid-1001").status_code == 302
    assert client.get("/fastcompare/results?guid=guid-1001").status_code == 200


@pytest.mark.parametrize("email,expected", [(None, 401), ("other@x.cz", 403)])
def test_changes_are_rejected(app, email, expected):
    client = _client(app, email)
    deactivate = {"user_study_id": 1001, "active": False}
    assert client.delete("/user-study/1001").status_code == expected
    assert client.post("/user-study-active", json=deactivate).status_code == expected
    assert client.delete("/fastcompare/dispose?guid=guid-1001").status_code == expected
    study = _client(app, "owner@x.cz").get("/user-study?user_study_id=1001").get_json()
    assert study["active"] is True


def test_owner_can_deactivate_and_delete(app):
    client = _client(app, "owner@x.cz")
    resp = client.post(
        "/user-study-active", json={"user_study_id": 1002, "active": False}
    )
    assert resp.status_code == 200
    assert client.get("/user-study?user_study_id=1002").get_json()["active"] is False
    resp = client.delete("/user-study/1002")
    assert client.delete(resp.headers["Location"]).status_code == 200
    assert client.get("/user-study?user_study_id=1002").status_code == 404


@pytest.mark.parametrize("guid", ["", "..", "../../static", "a/b"])
def test_dispose_rejects_paths(app, guid):
    resp = _client(app, "owner@x.cz").delete(
        "/fastcompare/dispose", query_string={"guid": guid}
    )
    assert resp.status_code == 400


def test_participants_can_still_join_without_login(app):
    client = _client(app)
    with client.session_transaction() as session:
        session["uuid"] = "u1"
    resp = client.post(
        "/add-participant",
        json={
            "user_study_guid": "guid-1001",
            "user_email": "",
            "age_group": "",
            "gender": "",
            "education": "",
            "ml_familiar": False,
            "lang": "en",
        },
    )
    assert resp.status_code == 200


def test_login_rejects_external_next(app):
    form = {"email": "owner@x.cz", "password": "password"}
    assert (
        app.test_client().post("/login?next=//evil.com", data=form).status_code == 400
    )
    resp = app.test_client().post("/login?next=/notify", data=form)
    assert resp.headers["Location"].endswith("/notify")


def _upload(client, plugin_name):
    data = {"file": (io.BytesIO(b"<p>q</p>"), "q.html"), "plugin_name": plugin_name}
    return client.post("/utils/upload", data=data, content_type="multipart/form-data")


def test_upload_needs_login(app):
    assert _upload(_client(app), "fastcompare").status_code == 401


@pytest.mark.parametrize(
    "plugin_name,folder",
    [("fastcompare", "fastcompare"), ("../../x", "x"), ("..", "utils")],
)
def test_upload_stays_in_the_cache_folder(
    app, tmp_path, monkeypatch, plugin_name, folder
):
    client = _client(app, "owner@x.cz")
    monkeypatch.chdir(tmp_path)
    name = _upload(client, plugin_name).get_json()["upload_name"]
    assert (tmp_path / "cache" / folder / "uploads" / name).is_file()
