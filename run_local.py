"""Start the PAI website and its Flask prediction API on the same local port."""

import os
from pathlib import Path

from flask import send_from_directory
from flask.cli import ScriptInfo


ROOT = Path(__file__).resolve().parent
PUBLIC = ROOT / "public"


def create_app():
    """Load the project's existing API, then add the local website."""
    for path in (ROOT / "api" / "index.py", PUBLIC / "index.html"):
        if not path.is_file():
            raise SystemExit(
                f"Cannot find {path}.\n"
                "Place run_local.py next to requirements.txt in the project folder."
            )

    # Use the same app discovery as: python -m flask --app api.index routes
    app = ScriptInfo(app_import_path="api.index").load_app()

    @app.get("/")
    @app.get("/<path:filename>")
    def local_website(filename="index.html"):
        # Limit the website to public files. The API keeps its existing POST routes.
        return send_from_directory(PUBLIC, filename)

    return app


if __name__ == "__main__":
    # Keep relative model paths working even if launched from another folder.
    os.chdir(ROOT)
    application = create_app()
    print("Open http://127.0.0.1:5000/ in your browser. Press Ctrl+C to stop.")
    application.run(host="127.0.0.1", port=5000, debug=False, use_reloader=False)
