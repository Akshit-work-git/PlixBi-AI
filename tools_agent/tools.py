import ast
import json
import subprocess
import sys
import tempfile
from pathlib import Path
import requests


def calculator(expression: str):
    allowed = (ast.Expression, ast.Constant, ast.BinOp, ast.UnaryOp, ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv, ast.Mod, ast.Pow, ast.USub, ast.UAdd)
    tree = ast.parse(expression, mode="eval")
    if any(not isinstance(node, allowed) for node in ast.walk(tree)): raise ValueError("unsupported expression")
    return eval(compile(tree, "<calculator>", "eval"), {"__builtins__": {}}, {})


def search(query: str):
    response = requests.get("https://en.wikipedia.org/w/api.php", params={"action": "query", "list": "search", "srsearch": query, "format": "json", "utf8": 1}, timeout=10)
    response.raise_for_status(); rows = response.json()["query"]["search"][:5]
    return [{"title": r["title"], "snippet": r["snippet"]} for r in rows]


def code(source: str):
    tree = ast.parse(source)
    forbidden = (ast.Import, ast.ImportFrom, ast.Attribute)
    if any(isinstance(n, forbidden) or (isinstance(n, ast.Name) and n.id.startswith("__")) for n in ast.walk(tree)): raise ValueError("imports, attributes, and dunder names are disabled")
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "run.py"; path.write_text(source, encoding="utf-8")
        result = subprocess.run([sys.executable, "-I", str(path)], capture_output=True, text=True, timeout=3, cwd=d)
        return {"stdout": result.stdout[-8000:], "stderr": result.stderr[-8000:], "exit_code": result.returncode}


TOOLS = {"calculator": calculator, "search": search, "code": code}


def execute(call: dict):
    name = call.get("name"); args = call.get("arguments", {})
    if name not in TOOLS: raise ValueError(f"unknown tool {name}")
    return TOOLS[name](**args)
