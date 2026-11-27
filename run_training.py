"""Execute the training cells and save their outputs after each completed cell."""
import os
import sys
from pathlib import Path
os.environ["OPENBLAS_NUM_THREADS"] = "1"
from nbclient import NotebookClient
import nbformat

ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)
notebook_path = ROOT / "lr3_recommendation.ipynb"
log_path = ROOT / "outputs/goodbooks/training.log"
log_path.parent.mkdir(parents=True, exist_ok=True)
log = log_path.open("w", encoding="utf-8", buffering=1)
def report(text):
    print(text, flush=True)
    print(text, file=log, flush=True)

class ProgressClient(NotebookClient):
    def process_message(self, msg, cell, cell_index):
        if msg["msg_type"] == "stream":
            report(msg["content"]["text"].rstrip())
        return super().process_message(msg, cell, cell_index)

if __name__ == "__main__":
    import traceback
    try:
        n = nbformat.read(notebook_path, 4)
        client = ProgressClient(n, timeout=None, kernel_name="python3")
        with client.setup_kernel():
            for idx, cell in enumerate(n.cells):
                if cell.cell_type == "markdown" and cell.source.startswith("## Эксперимент с языковыми моделями"):
                    break
                if cell.cell_type != "code":
                    continue
                report(f"Cell {idx + 1} | {cell.source.splitlines()[0]}")
                client.execute_cell(cell, idx)
                temp = notebook_path.with_suffix(".tmp")
                nbformat.write(n, temp)
                temp.replace(notebook_path)
        report("Training and test evaluation completed.")
    except Exception:
        report(traceback.format_exc())
        raise
