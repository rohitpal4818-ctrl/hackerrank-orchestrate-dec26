"""Evaluator entry point (stub location provided by the starter repo).

Run from repo root:  python code/evaluation/main.py
Equivalent to:       python code/evaluator.py
"""
import pathlib
import runpy

here = pathlib.Path(__file__).resolve().parent
runpy.run_path(str(here.parent / "evaluator.py"), run_name="__main__")
