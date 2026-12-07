"""HTML views."""
from flask import Blueprint, render_template

from . import __version__

bp = Blueprint("views", __name__)


@bp.get("/")
def index():
    return render_template("index.html", version=__version__)
