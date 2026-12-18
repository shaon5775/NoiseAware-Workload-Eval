"""Build sens_kaggle.py + paper8-sens.ipynb: embed small inputs (halves, unit keys, RSME) into sens_body.py."""
import base64, json, os
H = os.path.dirname(os.path.abspath(__file__)); D = os.path.join(H, "..", "data")
files = {"ab_halves": "ab_halves.npz", "ab_halves_block": "ab_halves_block.npz", "unit_keys": "unit_keys.npz", "RSME": "cog/RSME.txt"}
E = {k: base64.b64encode(open(os.path.join(D, v), "rb").read()).decode() for k, v in files.items()}
body = open(os.path.join(H, "sens_body.py"), encoding="utf-8").read()
code = "EMB = " + json.dumps(E) + "\n" + body
open(os.path.join(H, "sens_kaggle.py"), "w", encoding="utf-8").write(code)
nb = {"cells": [{"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": code.splitlines(True)}],
      "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}}, "nbformat": 4, "nbformat_minor": 4}
json.dump(nb, open(os.path.join(H, "paper8-sens.ipynb"), "w", encoding="utf-8"))
print("script chars", len(code))
