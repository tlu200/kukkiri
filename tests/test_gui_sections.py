import json
import os

import pytest

gui = pytest.importorskip("kukkiri.gui")


@pytest.fixture
def win(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])
    monkeypatch.setattr(gui, "missing", lambda *_a: [])
    w = gui.MainWindow()
    (tmp_path / "a.mp4").write_bytes(b"")
    w.add_files([str(tmp_path / "a.mp4")], check=False)
    yield w
    w.proc = None
    w.close()
    app.processEvents()


def test_one_row_works_as_before(win):
    d = gui.SectionDialog(win, win.jobs[0])
    assert len(d.rows) == 1 and d.rows[0][2].isHidden() and not d.into.isChecked()
    d.start.setText("1:00")
    d.duration.setText("30")
    d._ok()
    assert d.result() == gui.QDialog.DialogCode.Accepted and d.parts() == [("1:00", "30")] and d.into_file() == ""


def test_several_rows_need_an_earlier_result(win, tmp_path):
    prev = tmp_path / "a.kukkiri-kiyo-v4.mp4"
    prev.write_bytes(b"x")
    d = gui.SectionDialog(win, win.jobs[0])
    d.start.setText("1:00")
    d.duration.setText("30")
    d._add_row("5:00", "0:20")
    d._add_row("", "")
    assert all(not r[2].isHidden() for r in d.rows)
    d._ok()
    assert d.result() != gui.QDialog.DialogCode.Accepted and "Replace these parts" in d.error.text()
    d.into.setChecked(True)
    d.into_path.setText(str(tmp_path / "nope.mp4"))
    d._ok()
    assert d.result() != gui.QDialog.DialogCode.Accepted and "earlier restore" in d.error.text()
    d.into_path.setText(str(tmp_path / "a.mp4"))
    d._ok()
    assert "not the video itself" in d.error.text()
    d.into_path.setText(str(prev))
    d._drop_row(d.rows[-1])
    d._ok()
    assert d.result() == gui.QDialog.DialogCode.Accepted
    assert d.parts() == [("1:00", "30"), ("5:00", "0:20")] and d.into_file() == str(prev)


def test_parts_are_kept_in_the_queue_and_passed_on(win, tmp_path, monkeypatch):
    prev = tmp_path / "a.kukkiri-kiyo-v4.mp4"
    prev.write_bytes(b"x")
    win.set_section(0, "1:00", "30", [("5:00", "0:20"), ("7:00", "")], str(prev))
    assert win.table.item(0, gui._SECTION).text() == "3 parts, into an earlier result"
    saved = json.loads(win.settings.value("queue"))[0]
    assert saved["extra"] == [["5:00", "0:20"], ["7:00", ""]] and saved["into"] == str(prev)
    again = gui.MainWindow()
    again.load_queue()
    job = again.jobs[-1]
    assert (job.start, job.duration, job.extra, job.into) == ("1:00", "30", [("5:00", "0:20"), ("7:00", "")], str(prev))
    again.close()
    (tmp_path / "a.kukkiri-kiyo-v4.fixed.mp4").write_bytes(b"")
    started = []
    monkeypatch.setattr(gui.QProcess, "start", lambda self, prog, args: started.append(args))
    win.previews.setChecked(True)
    win.patch.setChecked(True)
    win._start_queue()
    args = started[-1]
    assert [args[i + 1] for i, a in enumerate(args) if a == "--section"] == ["1:00+30", "5:00+0:20", "7:00"]
    assert args[args.index("--into") + 1] == str(prev) and "--start" not in args
    assert "--previews" not in args and "--patch" not in args
    assert args[args.index("-o") + 1] == str(tmp_path / "a.kukkiri-kiyo-v4.fixed (2).mp4")


def test_one_part_into_an_earlier_result(win, tmp_path):
    prev = tmp_path / "prev.mp4"
    prev.write_bytes(b"x")
    win.set_section(0, "", "0:40", [], str(prev))
    assert win.table.item(0, gui._SECTION).text() == "0:00 - 0:40, into an earlier result"
    win.set_section(0, "", "", [], str(prev))
    assert win.jobs[0].into == "" and win.table.item(0, gui._SECTION).text() == "whole video"


def test_the_earlier_result_is_found_next_to_the_video(win, tmp_path, monkeypatch):
    from kukkiri import video_io

    lengths = {"a.mp4": 60.0, "a.kukkiri-kiyo-v4.mp4": 60.0, "a.kukkiri-kiyo-v4.0-10_0-20.mp4": 20.0}
    for name in lengths:
        (tmp_path / name).write_bytes(b"x")
    os.utime(tmp_path / "a.kukkiri-kiyo-v4.mp4", (1, 1))
    monkeypatch.setattr(video_io, "probe", lambda p: {"video_duration": lengths[os.path.basename(p)]})
    assert gui._earlier_result(win.jobs[0]) == str(tmp_path / "a.kukkiri-kiyo-v4.mp4")
