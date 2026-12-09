"""
Build the static site: every app in apps/<name>/app.py is exported with
shinylive into _site/<name>/, sharing one copy of the shinylive/Pyodide
runtime, and _site/index.html lists them.

    python scripts/build_site.py            # build into _site/
    python -m http.server -d _site 8008     # preview at http://localhost:8008
"""

import ast
import html
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
APPS = ROOT / "apps"
SITE = ROOT / "_site"
COURSE_TITLE = "Hydrology Course: interactive apps"


def app_description(app_py):
    """Title (first docstring line) and summary (first paragraph after it)."""
    doc = ast.get_docstring(ast.parse(app_py.read_text(encoding="utf-8"))) or ""
    parts = [p.strip() for p in doc.split("\n\n") if p.strip()]
    title = parts[0].splitlines()[0] if parts else app_py.parent.name
    title = title.split(" - ", 1)[-1].rstrip(".")
    summary = " ".join(parts[1].split()) if len(parts) > 1 else ""
    return title, summary


def shinylive_cli():
    """The shinylive command installed alongside the running Python."""
    exe = shutil.which("shinylive", path=str(Path(sys.executable).parent)) or shutil.which(
        "shinylive"
    )
    if not exe:
        sys.exit("shinylive is not installed: pip install -r requirements-dev.txt")
    return exe


def main():
    apps = sorted(p.parent for p in APPS.glob("*/app.py"))
    if not apps:
        sys.exit("No apps found in apps/*/app.py")

    if SITE.exists():
        shutil.rmtree(SITE)

    cards = []
    for app_dir in apps:
        print(f"Exporting {app_dir.name} ...", flush=True)
        subprocess.run(
            [shinylive_cli(), "export", str(app_dir), str(SITE),
             "--subdir", app_dir.name],
            check=True,
        )
        title, summary = app_description(app_dir / "app.py")
        cards.append(
            f'<a class="card" href="{app_dir.name}/">'
            f"<h2>{html.escape(title)}</h2><p>{html.escape(summary)}</p></a>"
        )

    (SITE / "index.html").write_text(INDEX.format(title=COURSE_TITLE, cards="\n".join(cards)),
                                     encoding="utf-8")
    print(f"Site written to {SITE}")


INDEX = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title>
<style>
  body {{ font-family: system-ui, sans-serif; max-width: 60rem; margin: 3rem auto;
          padding: 0 1.5rem; color: #222; }}
  h1 {{ font-weight: 600; }}
  .lead {{ color: #555; }}
  .grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(18rem, 1fr));
           gap: 1rem; margin-top: 2rem; }}
  .card {{ display: block; padding: 1.25rem; border: 1px solid #ddd; border-radius: 0.5rem;
           text-decoration: none; color: inherit; }}
  .card:hover {{ border-color: #0d6efd; box-shadow: 0 2px 8px rgba(0,0,0,.08); }}
  .card h2 {{ font-size: 1.1rem; margin: 0 0 0.5rem; color: #0d6efd; }}
  .card p {{ margin: 0; font-size: 0.9rem; color: #555; }}
</style>
</head>
<body>
<h1>{title}</h1>
<p class="lead">Each app runs entirely in your browser (Python via
<a href="https://shiny.posit.co/py/docs/shinylive.html">shinylive</a>). The first
load downloads the Python runtime and can take a little while.</p>
<div class="grid">
{cards}
</div>
</body>
</html>
"""

if __name__ == "__main__":
    main()
