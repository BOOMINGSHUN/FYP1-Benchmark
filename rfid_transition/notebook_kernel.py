"""Run one notebook in a local Jupyter kernel inside a fresh worker process."""
from io import StringIO
from pathlib import Path
import sys

import nbformat
from ipykernel.inprocess.blocking import BlockingInProcessKernelClient
from ipykernel.inprocess.manager import InProcessKernelManager
from nbclient import NotebookClient


class NotebookKernelClient(BlockingInProcessKernelClient):
    """Adapt the local kernel client's execution and stream handling for nbclient."""
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.captured = []

    def execute(self, code, *, stop_on_error=True, **kwargs):
        # nbclient stops on a failed execute reply. This local client executes one cell at a time.
        stdout = self.kernel.stdout = StringIO()
        stderr = self.kernel.stderr = StringIO()
        try:
            return super().execute(code, **kwargs)
        finally:
            self.captured.append({"stdout": stdout.getvalue(), "stderr": stderr.getvalue()})


def execute_notebook(source, output):
    book = nbformat.read(source, as_version=4)
    nbformat.validate(book)
    for cell in book.cells:
        if cell.cell_type == "code":
            cell.outputs = []
            cell.execution_count = None

    manager = InProcessKernelManager()
    manager.start_kernel()
    client = NotebookKernelClient(kernel=manager.kernel, session=manager.session)
    client.start_channels()
    client.allow_stdin = False
    executor = NotebookClient(book, km=manager)
    executor.kc = client
    try:
        executor.execute(cleanup_kc=False)
    finally:
        executed = (cell for cell in book.cells if cell.cell_type == "code" and cell.source.strip())
        for cell, streams in zip(executed, client.captured):
            cell.outputs[:0] = [nbformat.v4.new_output("stream", name=name, text=content)
                                for name, content in streams.items() if content]
        client.stop_channels()
        manager.shutdown_kernel()
        nbformat.validate(book)
        nbformat.write(book, output)


if __name__ == "__main__":
    execute_notebook(*(Path(arg) for arg in sys.argv[1:]))
