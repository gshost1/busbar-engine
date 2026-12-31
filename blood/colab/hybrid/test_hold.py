"""The launcher without a GPU: what it plans, and what it hands to the holder."""
import os

import pytest

from blood.colab import stage
from blood.colab.hybrid import hfjob, hold


@pytest.fixture(autouse=True)
def same_chunk(monkeypatch):
    monkeypatch.setattr(stage.fleet_fetch, "CHUNK", stage.fleet_fetch.CHUNK)


def test_plan_of_the_colab_g4(tmp_path):
    sp, h = hold.plan(100_806_492_160, 170 << 30, 34*hfjob.GB, 24, tmp_path)
    assert (sp.H, h, sp.engram_mode, sp.disk_weights) == (122, 143, "skip", 0)
    assert sp.ram_peak < 170 << 30
    assert hold.plan(100_806_492_160, 170 << 30, 34*hfjob.GB, 24, tmp_path, h=130)[1] == 130


def test_wants_the_engram_first(tmp_path, capsys):
    with pytest.raises(SystemExit):
        hold.main(["--path", str(tmp_path/"h"), "--engram-dir", str(tmp_path)])
    assert "stage engram" in capsys.readouterr().err


def test_hands_over(tmp_path, monkeypatch):
    src = stage.default_source()
    name = src["files"][stage._inspect_source(src)["engram_tensor"]["part"]]["name"] + ".engram8"
    (tmp_path/name).touch()
    seen = {}
    monkeypatch.setattr(stage, "available_ram", lambda: 170 << 30)
    monkeypatch.setattr(hold.signal, "signal", lambda *_: None)
    monkeypatch.setattr(hold.os, "umask", lambda _: 0)
    monkeypatch.setenv("HFJOB_ROOM", "")
    monkeypatch.setattr(hold.holder, "serve", lambda args, loader: seen.update(vars(args), loader=loader))
    monkeypatch.setattr(hfjob, "load_holder", lambda args, fd, plan: plan(100_806_492_160, 170 << 30, 34*hfjob.GB, 24, args.root))
    hold.main(["--path", str(tmp_path/"h"), "--engram-dir", str(tmp_path)])
    assert (seen["command"], seen["path"], seen["root"], seen["spares"]) == ("serve", tmp_path/"h", tmp_path, 6)
    assert int(os.environ["HFJOB_ROOM"].split()[0]) == 170 << 30
    assert seen["loader"](type("A", (), dict(root=tmp_path)), 0)[1] == 143
