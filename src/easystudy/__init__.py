"""EasyStudy: a framework for deploying customizable interactive user studies.

This top-level `easystudy` package is a thin CLI + loader around the actual application
code, which lives in the `server/` directory of the source repository and is vendored
here (unmodified) as `easystudy._vendor_server` — see `easystudy._bootstrap` for why.
"""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("easystudy")
except PackageNotFoundError:  # running from a checkout that was never installed
    __version__ = "unknown"
