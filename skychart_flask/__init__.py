"""skychart-flask: a Python/Flask port of the core of Cartes du Ciel (SkyChart)."""
__version__ = "0.1.0"


def create_app(config: dict | None = None):
    """Application factory (``flask --app skychart_flask run``)."""
    from flask import Flask, jsonify

    app = Flask(__name__)
    app.config.update(JSON_SORT_KEYS=False)
    app.json.sort_keys = False
    if config:
        app.config.update(config)

    from . import api, views
    app.register_blueprint(api.bp)
    app.register_blueprint(views.bp)

    @app.errorhandler(404)
    def _not_found(_):
        return jsonify(error="not found"), 404

    @app.errorhandler(500)
    def _server_error(err):
        app.logger.exception("unhandled error: %s", err)
        return jsonify(error="internal server error"), 500

    return app
