import glob
import json
import os
import functools

from flask import abort, current_app, request, session
from flask_login import current_user

from models import UserStudy

from pathlib import Path

from urllib.parse import urlparse, urlsplit

# Get absolute path of the project root
def get_abs_project_root_path():
    return Path(__file__).parent.absolute()


def get_data_root():
    """Root directory for WRITABLE runtime data (static/datasets/, cache/, …).

    Historically this was always ``get_abs_project_root_path()`` (i.e. wherever this file's
    directory lives). For the installed `easystudy` package that directory is inside
    site-packages — not an appropriate place to write fetched datasets or caches (read-only
    on some installs; wiped on every reinstall/upgrade). The `easystudy` CLI sets
    ``EASYSTUDY_DATA_ROOT`` to the user's chosen project directory (their CWD) so fetched
    data lands there instead. Unset (source checkouts, Docker) keeps the original behavior.
    """
    override = os.environ.get("EASYSTUDY_DATA_ROOT")
    return Path(override).absolute() if override else get_abs_project_root_path()


def gen_url_prefix():
    p = urlparse(request.url, ".")
    return f"{p.scheme}://{p.netloc}"

def is_safe_redirect_url(url):
    """True only for redirect targets that stay on this site (paths without scheme/host)."""
    if not url or url != url.strip() or any(ord(c) < 32 or ord(c) == 127 for c in url):
        return False
    # Browsers treat backslashes as slashes, and "//host" (or "///host") as another host
    url = url.replace("\\", "/")
    if url.startswith("//"):
        return False
    try:
        parts = urlsplit(url)
    except ValueError:
        return False
    return not parts.scheme and not parts.netloc


def can_manage_study(user_study):
    """True if the logged-in user created the study or is an admin."""
    if not current_user.is_authenticated:
        return False
    return bool(current_user.is_admin()) or user_study.creator == current_user.get_id()


def study_owner_required(func):
    """Restrict an endpoint taking the study's ``guid`` (URL or query) to its creator/admins.

    The guid is part of the participants' join link, so knowing it must not be enough to see
    results or to (re)initialize a study. Put it below ``@bp.route(...)``.
    """

    @functools.wraps(func)
    def inner(*args, **kwargs):
        if not current_user.is_authenticated:
            return current_app.login_manager.unauthorized()
        guid = kwargs.get("guid") or request.args.get("guid")
        user_study = UserStudy.query.filter(UserStudy.guid == guid).first()
        if user_study is None:
            abort(404)
        if not can_manage_study(user_study):
            abort(403)
        return func(*args, **kwargs)

    return inner


def load_languages(base_path):
    res = {}
    for lang in [x
                    for x in os.listdir(os.path.join(base_path, "static/languages"))
                    if os.path.isdir(os.path.join(base_path, "static/languages", x))
                ]:
        for x in glob.glob(os.path.join(base_path, f"static/languages/{lang}/*.json")):
            with open(x, "r", encoding="utf8") as f:
                if lang not in res:
                    res[lang] = dict()
                res[lang].update(json.loads(f.read()))
    return res

# Returns translator function for translating phrases to given language
def get_tr(languages, lang):
    def tr(phrase, alternative_phrase=None):
        if lang in languages and phrase in languages[lang]:
            return languages[lang][phrase]
        return alternative_phrase or phrase # Otherwise, if there is no translation, return alternative phrase (if specified) or original phrase.
    return tr

def multi_lang(func):
    @functools.wraps(func)
    def inner(*args, **kwargs):
        lang = request.args.get('lang')
        print(f"### Language = '{lang}'")
        if lang:
            session["lang"] = lang
        return func(*args, **kwargs)
    return inner

def load_user_study_config(user_study_id):
    user_study = UserStudy.query.filter(UserStudy.id == user_study_id).first()
    if not user_study:
        return None
    return json.loads(user_study.settings)

def load_user_study_config_by_guid(guid):
    user_study = UserStudy.query.filter(UserStudy.guid == guid).first()
    if not user_study:
        return None
    return json.loads(user_study.settings)