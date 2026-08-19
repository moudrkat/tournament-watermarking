"""Emit static/theme.css from theme.py so the Gradio app and the static Space
share one palette. Run after touching theme.py."""
import pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import theme

out = pathlib.Path(__file__).resolve().parents[1] / "static" / "theme.css"
out.write_text("/* GENERATED from theme.py by tools/build_css.py -- do not edit. */\n" + theme.CSS)
print(f"wrote {out.relative_to(out.parents[1])}, {len(theme.CSS)} chars")
