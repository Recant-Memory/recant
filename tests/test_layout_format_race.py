"""A store's FORMAT.json is never seen half-written: parallel writers (the memory eval's scopes share a meter store)
once read it mid-write and failed with a JSONDecodeError."""
from __future__ import annotations

import json
import threading
import time
from pathlib import Path

from recant.store.layout import STORE_FORMAT, StoreLayout


def test_a_reader_never_sees_the_format_file_half_written(tmp_path, monkeypatch):
    layout = StoreLayout(tmp_path / "s")
    real = Path.write_text
    started = threading.Event()

    def slow(self, data, *a, **kw):              # write the first half, wait, then the rest
        if "FORMAT.json" in self.name:
            with open(self, "w", encoding=kw.get("encoding")) as f:
                f.write(data[: len(data) // 2])
                f.flush()
                started.set()
                time.sleep(0.2)
                f.write(data[len(data) // 2:])
            return len(data)
        return real(self, data, *a, **kw)

    monkeypatch.setattr(Path, "write_text", slow)
    errors: list[BaseException] = []

    def first():
        layout.ensure("t1")

    def second():
        started.wait(5)
        try:
            layout.ensure("t1")
        except BaseException as exc:            # noqa: BLE001
            errors.append(exc)

    a, b = threading.Thread(target=first), threading.Thread(target=second)
    a.start(); b.start(); a.join(); b.join()
    assert errors == []
    assert json.loads(layout.format_path.read_text()) == STORE_FORMAT
    assert sorted(p.name for p in layout.root.iterdir() if p.name.startswith(".FORMAT")) == []   # no temp file left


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
