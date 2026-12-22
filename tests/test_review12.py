"""Regressions for what the twelfth independent review found outside the
first-run script.

Three things the eleventh round's fixes relied on had no test holding them:
the lock that makes "the pipe is empty" mean "everything read is kept", the
name of the file a claim is written to before it is linked into place, and
the sync of the journal's directory. A worker's leftover process had its
output read into memory for as long as it lived. A filesystem without hard
links could start no run, and was told the run was saved. An owner whose
login begins with a digit was refused."""

import errno
import os
import signal
import stat
import threading
import time

import pytest

from conductor import live, threads
from conductor.cli import main
from conductor.live import left_in_group, run_worker
from test_live import FAKES, Rig  # noqa: F401
from test_review10 import journal, wait_until


@pytest.fixture
def rig(tmp_path, monkeypatch):
    return lambda prs, **kw: Rig(tmp_path, monkeypatch, prs, **kw)


def kill_all(pid: int) -> None:
    for target in [pid, *left_in_group(pid)]:
        try:
            os.kill(target, signal.SIGKILL)
        except ProcessLookupError:
            pass


# --- the reader's lock ----------------------------------------------------------------

def test_what_the_reader_has_taken_out_of_the_pipe_is_in_the_outcome_told(monkeypatch):
    """The reader takes bytes out of the pipe and then keeps them. Looked at
    between the two, the pipe is empty and nothing is kept yet: without the
    lock around both, a fixer's BLOCKED was told as no output at all."""
    real = os.read

    def slow(fd, n):
        got = real(fd, n)
        if got:
            time.sleep(0.2)  # between the pipe and what is kept
        return got
    monkeypatch.setattr(live.os, "read", slow)
    told, pids = [], []
    try:
        run_worker('sleep 30 & echo "BLOCKED. Needs the owner."; exit 3', {}, 20, pids.append,
                   lambda code, out, err: told.append((code, out)))
    finally:
        monkeypatch.undo()
        kill_all(pids[0])
    assert told == [(3, "BLOCKED. Needs the owner.\n")]


# --- what a leftover process prints after the wait ------------------------------------

def test_what_comes_after_the_wait_is_read_and_not_kept():
    """Something a worker left running went on being read for as long as it
    lived, and every byte was held in memory. It is still read, so the
    writer is never held up by a full pipe, and dropped."""
    r, w = os.pipe()
    pipe = live._Pipe(os.fdopen(r, "rb", buffering=0))
    try:
        os.write(w, b"the worker's own words\n")
        assert pipe.so_far() == "the worker's own words\n"
        assert pipe.text(time.monotonic() + 0.1) == "the worker's own words\n"
        late = threading.Thread(target=lambda: [os.write(w, b"x" * 65536) for _ in range(8)], daemon=True)
        late.start()
        late.join(10)
        assert not late.is_alive()  # eight pipes' worth went through: it was read
        assert wait_until(lambda: pipe.lock.acquire(timeout=1) and (pipe.lock.release() or True))
        time.sleep(0.1)
        assert b"".join(pipe.chunks) == b"the worker's own words\n"
    finally:
        os.close(w)
    pipe.join(5)
    assert not pipe.is_alive()


def test_a_worker_returns_only_what_was_printed_by_the_end_of_the_wait(monkeypatch):
    monkeypatch.setattr(live, "DRAIN", 0.3)
    pids = []
    try:
        code, out, _ = run_worker('(sleep 1; echo late; sleep 30) & echo first', {}, 20, pids.append)
        assert (code, out) == (0, "first\n")
    finally:
        kill_all(pids[0])


# --- the journal's directory ----------------------------------------------------------

def test_saving_the_journal_syncs_the_file_and_then_its_directory(rig, monkeypatch):
    r = rig({"atlas#3": {}})
    world = r.world(fixer_cmd="true", worker=lambda *a, **k: (0, "New head.", ""))
    synced, real = [], os.fsync

    def spy(fd):
        synced.append("dir" if _is_dir(fd) else "file")
        return real(fd)
    monkeypatch.setattr(os, "fsync", spy)
    world._save()
    assert synced == ["file", "dir"]


def _is_dir(fd: int) -> bool:
    return stat.S_ISDIR(os.fstat(fd).st_mode)


def test_a_directory_that_cannot_be_synced_does_not_stop_the_save(rig, monkeypatch):
    r = rig({"atlas#3": {}})
    world = r.world(fixer_cmd="true", worker=lambda *a, **k: (0, "New head.", ""))
    real = os.fsync

    def no_dirs(fd):
        if _is_dir(fd):
            raise OSError(errno.EINVAL, "not here")
        return real(fd)
    monkeypatch.setattr(os, "fsync", no_dirs)
    world.inflight["9:z"] = {"role": "fixer", "pr": "atlas#3", "pid": 0, "born": "", "at": 1}
    world._save()
    assert "9:z" in journal(r)["inflight"]


# --- claiming a run's name ------------------------------------------------------------

def test_two_claims_at_once_each_write_a_file_of_their_own(tmp_path, monkeypatch):
    """Had both claims written to one file before linking it into place,
    the one that linked first would have put the other's words under the
    name: it goes ahead as one run, and the file says it is another."""
    sd = threads.state_dir(tmp_path / "state")
    real, other_wrote, first_linked, lost = os.link, threading.Event(), threading.Event(), []

    def other_claim():
        try:
            threads.claim_meta(sd, "t", {"kind": "sim", "model": "naive"})
        except threads.Taken:
            lost.append(1)
    other = threading.Thread(target=other_claim, daemon=True)

    def link(src, dst):
        if threading.current_thread() is other:  # it has written, and links only after the first has
            other_wrote.set()
            assert first_linked.wait(10)
            return real(src, dst)
        other.start()
        assert other_wrote.wait(10)
        try:
            return real(src, dst)
        finally:
            first_linked.set()
    monkeypatch.setattr(os, "getpid", lambda: 424242 if threading.current_thread() is other else 111111)
    monkeypatch.setattr(os, "link", link)
    threads.claim_meta(sd, "t", {"kind": "sim", "model": "reference"})
    other.join(10)
    monkeypatch.undo()
    assert lost == [1] and threads.load_meta(sd, "t")["model"] == "reference"
    assert sorted(p.name for p in (sd / "threads").iterdir() if p.name.startswith(".t.") or p.name == "t.json") \
        == ["t.json"]


def no_hard_links(src, dst):
    raise PermissionError(errno.EPERM, "Operation not permitted", str(src))


def test_a_filesystem_without_hard_links_can_still_start_a_run_and_only_one(tmp_path, monkeypatch):
    sd = threads.state_dir(tmp_path / "state")
    monkeypatch.setattr(os, "link", no_hard_links)
    threads.claim_meta(sd, "t", {"kind": "sim", "model": "reference"})
    assert threads.load_meta(sd, "t")["model"] == "reference"
    with pytest.raises(threads.Taken):
        threads.claim_meta(sd, "t", {"kind": "sim", "model": "naive"})
    assert threads.load_meta(sd, "t")["model"] == "reference"
    assert [p.name for p in (sd / "threads").iterdir() if "claim" in p.name] == []


@pytest.mark.parametrize("live_run", [False, True], ids=["sim", "live"])
def test_a_run_that_could_not_be_saved_is_not_said_to_be_saved(rig, monkeypatch, capsys, live_run):
    """A claim that failed for the filesystem's own reasons came out as
    "the run is saved; continue it with: conductor resume t", with nothing
    saved."""
    r = rig({"atlas#3": {}})

    def fails(sd, thread, meta):
        raise OSError(errno.EROFS, "Read-only file system")
    monkeypatch.setattr(threads, "claim_meta", fails)
    if live_run:
        code = main(["run", "--pipeline-dir", str(r.pdir), "--repos", "atlas,birch", "--owner", "octo", "--execute",
                     "--reviewer-cmd", "true", "--thread", "t", "--state-dir", str(r.sd)])
    else:
        code = main(["sim", "clean_approve", "--thread", "t", "--state-dir", str(r.sd)])
    err = capsys.readouterr().err
    assert code == 2 and "could not be saved, so it was not started" in err and "Read-only" in err
    assert "the run is saved" not in err
    assert not (r.sd / "threads" / "t.json").exists()


# --- an owner's name ------------------------------------------------------------------

@pytest.mark.parametrize("owner", ["0cto", "9", "octo-2", "Octo_corp"])
def test_an_owner_may_begin_with_a_digit_as_a_github_login_may(rig, capsys, owner):
    r = rig({"atlas#3": {}})
    r.file_review("atlas#3", 1, "APPROVE")
    code = main(["run", "--pipeline-dir", str(r.pdir), "--repos", "atlas,birch", "--owner", owner,
                 "--state-dir", str(r.sd)])
    got = capsys.readouterr()
    assert "not a GitHub owner or repo name" not in got.err and code == 0, got.err


@pytest.mark.parametrize("owner", ["-octo", "--repo=x", "oc to", "octo/atlas", ".octo", "o" * 101, "осто"])
def test_an_owner_that_could_be_read_as_something_else_is_refused(rig, capsys, owner):
    r = rig({"atlas#3": {}})
    code = main(["run", "--pipeline-dir", str(r.pdir), "--repos", "atlas,birch", f"--owner={owner}",
                 "--state-dir", str(r.sd)])
    assert code == 2 and "not a GitHub owner or repo name" in capsys.readouterr().err


@pytest.mark.parametrize("repo", ["0atlas", "_atlas", ".atlas"])
def test_a_repository_name_keeps_its_stricter_rule(rig, capsys, repo):
    r = rig({"atlas#3": {}})
    code = main(["run", "--pipeline-dir", str(r.pdir), "--repos", repo, "--owner", "octo", "--state-dir", str(r.sd)])
    assert code == 2 and f"not a GitHub owner or repo name: {repo}" in capsys.readouterr().err


def test_the_mcp_plan_tool_takes_the_same_owners_and_refuses_the_same(rig):
    from test_review8 import mcp
    r = rig({"atlas#3": {}})
    r.file_review("atlas#3", 1, "APPROVE")
    sd = threads.state_dir(r.sd)
    got = mcp(sd, "plan", {"pipeline_dir": str(r.pdir), "owner": "0cto", "repos": "atlas"})
    assert not got.is_error, got.content[0].text
    for owner, repos in (("-octo", "atlas"), ("octo", "0atlas")):
        got = mcp(sd, "plan", {"pipeline_dir": str(r.pdir), "owner": owner, "repos": repos})
        assert got.is_error and "not a GitHub owner or repo name" in got.content[0].text
