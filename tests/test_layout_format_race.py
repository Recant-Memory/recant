"""A store's FORMAT.json is never seen half-written: parallel writers (the memory eval's scopes share a meter store)
once read it mid-write and failed with a JSONDecodeError."""
from __future__ import annotations

import json
import threading
from pathlib import Path

from recant.store.layout import STORE_FORMAT, StoreLayout


def test_a_reader_never_sees_the_format_file_half_written(tmp_path, monkeypatch):
    """The first writer stops halfway through the file until a second ensure has finished; that one must not fail."""
    layout = StoreLayout(tmp_path / "s")
    real = Path.write_text
    halfway, second_done = threading.Event(), threading.Event()
    writes = [0]

    def paused(self, data, *a, **kw):            # the first FORMAT write: half, wait for the second ensure, the rest
        if "FORMAT.json" in self.name:
            writes[0] += 1
            if writes[0] == 1:
                with open(self, "w", encoding=kw.get("encoding")) as f:
                    f.write(data[: len(data) // 2])
                    f.flush()
                    halfway.set()
                    assert second_done.wait(5), "the second ensure never finished"
                    f.write(data[len(data) // 2:])
                return len(data)
        return real(self, data, *a, **kw)

    monkeypatch.setattr(Path, "write_text", paused)
    errors: list[BaseException] = []

    def first():
        try:
            layout.ensure("t1")
        except BaseException as exc:            # noqa: BLE001
            errors.append(exc)

    def second():
        try:
            assert halfway.wait(5), "the first write never started"
            layout.ensure("t1")
        except BaseException as exc:            # noqa: BLE001
            errors.append(exc)
        finally:
            second_done.set()

    a, b = threading.Thread(target=first), threading.Thread(target=second)
    a.start(); b.start(); a.join(); b.join()
    assert errors == []
    assert json.loads(layout.format_path.read_text()) == STORE_FORMAT
    assert [p.name for p in layout.root.iterdir() if p.name.startswith(".FORMAT")] == []   # no temp file left


def test_many_threads_ensure_one_store_at_once(tmp_path):
    for n in range(20):
        layout = StoreLayout(tmp_path / f"s{n}")
        gate = threading.Barrier(8)
        errors: list[BaseException] = []

        def go():
            gate.wait()
            try:
                layout.ensure("t1")
            except BaseException as exc:        # noqa: BLE001
                errors.append(exc)

        ts = [threading.Thread(target=go) for _ in range(8)]
        for t in ts:
            t.start()
        for t in ts:
            t.join()
        assert errors == [], errors[0]
