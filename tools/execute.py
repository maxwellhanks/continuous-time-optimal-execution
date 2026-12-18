"""Execute notebook cells in an in-process IPython session, with no network ports."""
from pathlib import Path
import sys
import nbformat
from IPython.core.interactiveshell import InteractiveShell
from IPython.utils.capture import capture_output


def run(path):
    doc = nbformat.read(path, as_version=4)
    shell = InteractiveShell.instance()
    n = 0
    for cell in doc.cells:
        if cell.cell_type != "code":
            continue
        n += 1
        print(f"Running cell {n}  {cell.source.splitlines()[0][:64]}", flush=True)
        with capture_output() as output:
            result = shell.run_cell(cell.source, store_history=False)
        result.raise_error()
        cell.execution_count = n
        cell.outputs = []
        for name, stream in [("stdout", output.stdout), ("stderr", output.stderr)]:
            if stream:
                cell.outputs.append(nbformat.v4.new_output("stream", name=name, text=stream))
        for display in output.outputs:
            cell.outputs.append(nbformat.v4.new_output(
                "display_data", data=display.data, metadata=display.metadata
            ))
    nbformat.validate(doc)
    nbformat.write(doc, path)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
