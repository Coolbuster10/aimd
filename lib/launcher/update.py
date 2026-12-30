"""Keeps the models that are here up to date, in the folder and under the name they have.

Once a week a systemd timer compares them with the files of one uploader on Hugging Face, by SHA-256. Nothing is downloaded before the
owner says so. A download stays beside the model under a name that is no model file, so Unsloth does not list it. When it is complete,
verified, and no model is loaded, it takes the old file's place. The old one stays, hidden the same way, until the new one has loaded and
answered. If it does not, the old one comes back.
"""
import concurrent.futures
import contextlib
import errno
import fcntl
import hashlib
import http.client
import json
import os
import re
import shutil
import ssl
import subprocess
import tempfile
import threading
import time
import typing
import urllib.error
import urllib.request

from . import citron, config, core, gguf, memory, needs, nemochonk, notify, table, turn
from .name import COMMAND, NAME

SITE = "https://huggingface.co"
AUTHOR = "ISTA-DASLab"
STATE = f"~/.local/state/{COMMAND}"
NEW, OLD = f".{COMMAND}-new", f".{COMMAND}-old"
BESIDE = ("mmproj", "mtp-", "dflash")  # parts that go with a model
PIECE = 4 << 20
SPARE = 1 << 30  # stays free on the drive
LONGEST_HEADER = 512 << 20
SIMILAR = 64 << 20  # two files with the same table differ only in their headers
EVERY = 6 * 86400  # seconds. The timer may come a little early
NO_CONNECTION = (urllib.error.URLError, http.client.HTTPException, TimeoutError, ConnectionError)
PATIENCE = 8 * 3600  # seconds until an unanswered notification is taken away
AGAIN = 75  # the exit status after which systemd starts this again half an hour later
TRIES = 3  # starts without an answer before the old version comes back

UNIT = f"{COMMAND}-updates"
UNITS = "~/.config/systemd/user"
MARK = f"# Written by {NAME}. `{COMMAND} updates off` removes it.\n"


class Problem(Exception):
    """Why this update does not go on. The old files are untouched."""


class Interrupted(Exception):
    """It goes on later from where it is."""


class File(typing.NamedTuple):
    path: str  # here
    url: str
    size: int
    sha: str


# --- what is remembered

def place(name):
    return os.path.join(os.path.expanduser(STATE), name)


@contextlib.contextmanager
def remembered():
    """What this module knows, to read and change: hashes of files, updates that are under way, versions that did not work."""
    os.makedirs(place(""), exist_ok=True)
    with open(place("updates.lock"), "w", encoding="ascii") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            with open(place("updates.json"), encoding="utf-8") as file:
                state = json.load(file)
        except (FileNotFoundError, ValueError):
            state = {}
        before = json.dumps(state)
        for name, empty in (("hashes", {}), ("updates", {}), ("refused", [])):
            state.setdefault(name, empty)
        yield state
        if json.dumps(state) != before:
            with open(place("updates.json.new"), "w", encoding="utf-8") as file:
                json.dump(state, file, indent=1)
            os.replace(place("updates.json.new"), place("updates.json"))


def digest(path, first=b"", start=0, length=None, zeros=0):
    """SHA-256 of `first`, then of this part of the file, then of so many zeros. The file does not stay in the memory."""
    sha = hashlib.sha256(first)
    with open(path, "rb", buffering=0) as file:
        left = os.fstat(file.fileno()).st_size - start if length is None else length
        file.seek(start)
        while left:
            data = file.read(min(PIECE, left))
            if not data:
                raise OSError(f"{path} is shorter than expected")
            sha.update(data)
            left -= len(data)
            os.posix_fadvise(file.fileno(), 0, file.tell(), os.POSIX_FADV_DONTNEED)
    sha.update(bytes(zeros))
    return sha.hexdigest()


def kept(path, kind, calculate):
    """A result for this file that is calculated once, until the file changes."""
    info = os.stat(path)
    stamp, key = [info.st_size, info.st_mtime_ns], f"{kind} {path}"
    with remembered() as state:
        known = state["hashes"].get(key)
    if known and known[:2] == stamp:
        return known[2]
    result = calculate()
    with remembered() as state:
        state["hashes"][key] = [*stamp, result]
    return result


# --- what the uploader has

def get(url, start=0, end=None):
    request = urllib.request.Request(url, headers={"User-Agent": "model-updates"})
    if start or end:
        request.add_header("Range", f"bytes={start}-{end - 1 if end else ''}")
    return urllib.request.urlopen(request, timeout=60)


def listing():
    """{repository: (version, names of its model files)}"""
    with get(f"{SITE}/api/models?author={AUTHOR}&filter=gguf&full=true&limit=500") as answer:
        found = json.load(answer)
    return {one["id"]: (one["sha"], [file["rfilename"] for file in one["siblings"] if file["rfilename"].endswith(".gguf")]) for one in found}


def contents(repository, version):
    """{name: (address, size, SHA-256)} of the model files in it."""
    with get(f"{SITE}/api/models/{repository}/tree/{version}?recursive=true") as answer:
        found = json.load(answer)
    return {file["path"]: (f"{SITE}/{repository}/resolve/{version}/{file['path']}", file["lfs"]["size"], file["lfs"]["oid"])
            for file in found if file["path"].endswith(".gguf") and re.fullmatch("[0-9a-f]{64}", file.get("lfs", {}).get("oid", ""))}


def fetch_header(url, size, path):
    """Writes the header of a remote file and a hole as large as the rest. Returns where the weights begin."""
    want = 8 << 20
    with open(path, "wb") as file:
        while True:
            want = min(want, size)
            with get(url, file.tell(), want) as answer:
                if file.tell() and answer.status != 206:
                    raise Problem("the server does not send parts of a file")
                file.write(answer.read(want - file.tell()))
            file.flush()
            begin = None
            with contextlib.suppress(gguf.BadModel):  # not all of it is here yet
                header = gguf.Header(path)
                begin = min(map(header.start, header.names()), default=file.tell())
            if begin is not None and begin <= file.tell():
                break
            if want >= min(size, LONGEST_HEADER):
                raise Problem("its header cannot be read")
            want = max(want * 4, begin or 0)
    os.truncate(path, size)
    return begin


# --- what is here

def own_files():
    """{folder: names of the model files that are really in it}. The Hugging Face cache is left out: Unsloth updates that itself."""
    found = {}
    for top in config.model_folders():
        for root, inner, names in os.walk(top):  # nothing if the drive is not there
            inner[:] = sorted(name for name in inner if name[0] != "." and not name.startswith("models--"))
            here = [name for name in sorted(names) if name.endswith(".gguf") and not os.path.islink(os.path.join(root, name))]
            if here:
                found[root] = here
    return found


def second(path):
    """The second file of a model in two files, if it is really here."""
    files = gguf.shards(path)
    return files[1] if len(files) == 2 and os.path.isfile(files[1]) and not os.path.islink(files[1]) else None


def newer_table(path, remote, scratch):
    """The uploader's version of this lookup table if the table itself is another one, else None. A new header alone is no reason."""
    ours, own = table.kind(path), gguf.Header(path)
    length = table.ROW[ours] * table.SHAPE[1]
    for name, (url, size, sha) in remote.items():
        if abs(size - os.path.getsize(path)) > SIMILAR:
            continue
        head = os.path.join(scratch, "table.gguf")
        begin = fetch_header(url, size, head)
        if table.kind(head) != ours:
            continue
        with open(head, "rb") as file:
            first = file.read(begin)
        # The uploader's file would be exactly its header and our table.
        same = kept(path, f"with the header of {sha}", lambda: digest(path, first, own.start(table.NAME), length, size - begin - length)) == sha
        return None if same else File(path, url, size, sha)
    return None


def newer(say=lambda text: None):
    """[(model file, [File], what the owner is told)] for every model that has another version now."""
    offers, repositories = [], None
    os.makedirs(place(""), exist_ok=True)
    for folder, names in own_files().items():
        for name in names:
            shard = gguf.SHARD.search(name)
            if name.startswith(BESIDE) or shard and int(shard[1]) != 1:
                continue
            repositories = listing() if repositories is None else repositories
            repository = next((one for one, (_, files) in repositories.items() if name in map(os.path.basename, files)), None)
            if not repository:
                continue
            path, taken = os.path.join(folder, name), {file.path for _, files, _ in offers for file in files}
            try:
                with tempfile.TemporaryDirectory(dir=place("")) as scratch:
                    files = [file for file in changed(path, names, contents(repository, repositories[repository][0]), scratch) if file.path not in taken]
                    with remembered() as state:
                        refused = version(files) in state["refused"]
                    if files and not refused:
                        offers.append((path, files, about(path, files, scratch)))
            except Problem as error:
                say(f"{name}: cannot be compared, {error} ({repository})")
                continue
            say(f"{name}: " + ("the new version did not work here, so nothing is offered until there is another one" if refused else
                               "there is a new version" if files else "up to date") + f" ({repository})")
    return offers


def changed(path, names, remote, scratch):
    """[File] of this model, with the parts beside it, that the uploader has in another version."""
    files, folder = [], os.path.dirname(path)
    for part in [os.path.basename(path), *(other for other in names if other.startswith(BESIDE))]:
        there = sorted((other for other in remote if os.path.basename(other) == part), key=len)
        if there:
            mine, (url, size, sha) = os.path.join(folder, part), remote[there[0]]
            if size != os.path.getsize(mine) or kept(mine, "file", lambda mine=mine: digest(mine)) != sha:
                files.append(File(mine, url, size, sha))
    other = second(path)
    found = newer_table(other, remote, scratch) if other and table.kind(other) else None
    return [*files, found] if found else files


def version(files):
    return " ".join(sorted(file[3] for file in files))


def about(path, files, scratch):
    """What the owner has to know before saying yes."""
    for part in {path, *(file.path for file in files), *([second(path)] if second(path) else [])}:
        file = next((file for file in files if file.path == part), None)
        if file:
            fetch_header(file.url, file.size, os.path.join(scratch, os.path.basename(part)))
        else:
            os.symlink(part, os.path.join(scratch, os.path.basename(part)))
    if gguf.SHARD.search(path) and not second(path):
        for part in gguf.shards(path)[1:]:
            if os.path.exists(part):
                os.symlink(part, os.path.join(scratch, os.path.basename(part)))
    before, _ = engine(path)
    after, why = engine(os.path.join(scratch, os.path.basename(path)))
    size = sum(file.size for file in files) / 2**30
    what = "a new version" if any(file.path == path for file in files) else "a new " + " and ".join(
        "lookup table" if gguf.SHARD.search(file.path) else os.path.basename(file.path) for file in files)
    speed = f"It keeps its fast engine, {after}" if after == before != SLOW else f"It runs on {after}, as now" if after == before else f"It would run on {after}" + (f": {why}" if why else "")
    also = sorted({link for file in files for link in linked_to(file.path)})
    return f"{os.path.basename(path)}: {what}, {size:.1f} GiB. {speed}" + (f". {', '.join(also)} uses the same file" if also else "")


def linked_to(path):
    """Other models that use this file through a link."""
    return [os.path.basename(os.path.dirname(link)) for top in config.model_folders() for root, _, names in os.walk(top) for name in names
            if name.endswith(".gguf") and os.path.islink(link := os.path.join(root, name)) and os.path.realpath(link) == os.path.realpath(path)]


SLOW = "llama.cpp"


def engine(path):
    """(the engine that can run this file, why not a faster one). How much memory is free now does not matter."""
    try:
        if citron.is_it([path]) and config.path("citron"):
            citron.check_model(path)
            citron.ask([citron.program(), "--model", path, "--context-size", "4096"], config.path("citron"), "qwen4")
            return citron.NAME, None
        if nemochonk.is_it([path]) and config.path("nemochonk_engine"):
            nemochonk.check_model([path])
            said = json.loads(citron.ask([nemochonk.engine(), "--model", path, "--context-size", str(nemochonk.ENGINE_CONTEXTS[-1])], config.path("nemochonk_engine"), "nemochonk"))
            if said["gpu_bytes"] + nemochonk.ENGINE_ITSELF + memory.mode().start > needs.ram():
                raise nemochonk.No("it is too large for this computer")
            return f"the {nemochonk.ENGINE}", None
    except (citron.No, nemochonk.No, ValueError) as error:
        return SLOW, str(error)
    return ("the patched llama.cpp", None) if core.build_for([path])[0] else (SLOW, None)


# --- the update itself

def accept(path, files):
    """The owner said yes."""
    with remembered() as state:
        before = state["updates"].get(path)
        if before and before["phase"] != "download":
            raise Problem(f"an earlier update is not finished: load {os.path.basename(path)} once")
        wanted = {file.path: file.sha for file in files}
        for old in before["files"] if before else []:
            if wanted.get(old[0]) != old[3]:
                remove(old[0] + NEW)  # a part of another version
        state["updates"][path] = {"phase": "download", "files": files, "tries": 0}


def drop(path, refuse=False):
    with remembered() as state:
        entry = state["updates"].pop(path, None)
        if entry and refuse:
            state["refused"].append(version(entry["files"]))


def phase(path, name):
    with remembered() as state:
        state["updates"][path]["phase"] = name


def remove(path):
    with contextlib.suppress(FileNotFoundError):
        os.remove(path)


def size_of(path):
    return os.path.getsize(path) if os.path.exists(path) else 0


def download(file, say):
    """All of it, or what is still missing."""
    path, stuck = file.path + NEW, 0
    if size_of(path) > file.size:
        remove(path)
    while (have := size_of(path)) < file.size:
        try:
            with get(file.url, have) as answer, open(path, "ab") as into:
                if have and answer.status != 206:
                    into.truncate(0)  # it starts again
                while data := answer.read(PIECE):
                    into.write(data)
                    say(os.path.basename(file.path), into.tell(), file.size)
                into.flush()
                os.fsync(into.fileno())
        except urllib.error.HTTPError as error:
            raise (Interrupted if error.code >= 500 or error.code == 429 else Problem)(f"the server answered {error.code}") from None
        except (*NO_CONNECTION, ssl.SSLError) as error:
            problem = str(error)
        else:
            problem = "the connection ended"
        stuck = 0 if size_of(path) > have else stuck + 1
        if stuck == 3:
            raise Interrupted(problem)
        if stuck:
            time.sleep(RETRY)


RETRY = 5  # seconds


def finish(path, say=lambda *_: None):
    """Goes on with an accepted update as far as possible. Returns whether the new version is in place."""
    with remembered() as state:
        entry = state["updates"][path]
    files = [File(*file) for file in entry["files"]]
    if entry["phase"] == "download":
        missing = sum(file.size - size_of(file.path + NEW) for file in files)
        free = shutil.disk_usage(os.path.dirname(path)).free
        try:
            if free < missing + SPARE:
                raise Problem(f"the drive has {free / 2**30:.1f} GiB free, and {(missing + SPARE) / 2**30:.1f} are needed")
            for file in files:
                download(file, say)
                if digest(file.path + NEW) != file.sha:
                    raise Problem(f"the checksum of the downloaded {os.path.basename(file.path)} is wrong")
        except (Problem, OSError) as error:
            if isinstance(error, OSError) and error.errno not in (errno.ENOSPC, errno.EDQUOT, errno.EFBIG):
                raise Interrupted(str(error)) from None  # the drive is gone, for example
            for file in files:
                remove(file.path + NEW)
            drop(path)
            raise Problem(str(error) if isinstance(error, Problem) else "the drive is full") from None
        phase(path, "ready")
    elif entry["phase"] == "trial":
        return True
    with turn.nothing_loaded() as free:
        if free:
            swap(path)
    return free


def swap(path):
    """Only while no model is loaded. Can be repeated if it was interrupted anywhere."""
    with remembered() as state:
        entry = state["updates"][path]
        files = [File(*file) for file in entry["files"]]
        if entry["phase"] == "ready" and any(os.path.exists(file.path + OLD) for file in files):
            raise Problem(f"there is still an old version beside {os.path.basename(path)}, with the ending {OLD}")
    phase(path, "swapping")
    for file in files:
        if os.path.exists(file.path + NEW):
            if not os.path.exists(file.path + OLD):
                os.rename(file.path, file.path + OLD)
            os.rename(file.path + NEW, file.path)
    with remembered() as state:
        for file in files:
            info = os.stat(file.path)
            state["hashes"][f"file {file.path}"] = [info.st_size, info.st_mtime_ns, file.sha]
    phase(path, "trial")


def put_back(path):
    """The old version again, and the new one is not offered any more."""
    with remembered() as state:
        files = state["updates"][path]["files"]
    for file, *_ in files:
        if os.path.exists(file + OLD):
            os.replace(file + OLD, file)
    drop(path, refuse=True)


def worked(path):
    """The new version has loaded and answered."""
    with remembered() as state:
        files = state["updates"][path]["files"]
    for file, *_ in files:
        remove(file + OLD)
    drop(path)


# --- when a model is loaded. The caller has made sure that no other model is loaded.

def before_launch(files):
    """The updated model that these files belong to if it has not answered yet, else None. Puts a finished download in place first."""
    if not os.path.exists(place("updates.json")):
        return None
    with remembered() as state:
        real = set(map(os.path.realpath, files))
        found = [(path, entry["phase"], entry["tries"], os.path.realpath(path) in real) for path, entry in state["updates"].items()
                 if any(os.path.realpath(file) in real for file in [path, *(file[0] for file in entry["files"])])]
    for path, now, tries, this in found:
        if now in ("ready", "swapping"):
            swap(path)
            now = "trial"
        if not this:
            continue  # another model that uses the same lookup table. It says nothing about this one
        if now == "bad" or now == "trial" and tries >= TRIES:
            failed(path, "it did not answer")
        elif now == "trial":
            return path
    return None


def failed(path, why):
    put_back(path)
    name = os.path.basename(path)
    notify.problem("update", name, f"{name}: the new version did not work, the old one is back ({why})")


def try_out(path, port, key):
    """Asks the model that has just loaded for a few words, in the background."""
    with remembered() as state:
        state["updates"][path]["tries"] += 1
    threading.Thread(target=judge, args=(path, port, key), daemon=True).start()


def judge(path, port, key):
    body = json.dumps({"messages": [{"role": "user", "content": "Say hello."}], "max_tokens": 16, "temperature": 0}).encode()
    request = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", body, {"Content-Type": "application/json", **({"Authorization": f"Bearer {key}"} if key else {})})
    try:
        with urllib.request.urlopen(request, timeout=300) as answer:
            message = json.load(answer)["choices"][0]["message"]
        good = bool(message.get("content") or message.get("reasoning_content"))
    except urllib.error.HTTPError as error:
        good = False
        if error.code in (401, 403, 429):  # that says nothing about the model
            return
    except (OSError, http.client.HTTPException):
        return  # it was unloaded meanwhile, or it crashed. The next start counts
    except (ValueError, LookupError, TypeError):
        good = False
    name = os.path.basename(path)
    if good:
        worked(path)
        notify.fixed(name, "update")
        notify.news(f"{name}: the new version works")
    else:
        phase(path, "bad")
        notify.problem("update", name, f"{name}: the new version does not answer. Load it again to get the old one back")


# --- the timer, and the commands

@contextlib.contextmanager
def alone():
    """Only one download at a time. Yields False if another one is running."""
    os.makedirs(place(""), exist_ok=True)
    with open(place("download.lock"), "w", encoding="ascii") as lock:
        yield turn.locked(lock)


def ask(text):
    """Whether the owner clicked Update. No answer means later."""
    if notify.level() == "off":
        return False
    env = {k: v for k, v in os.environ.items() if not k.startswith("LD_")}
    command = ["notify-send", "--app-name", NAME, "--print-id", "--action=update=Update", "--action=later=Later", "--", "Model update", text]
    try:
        asking = subprocess.Popen(command, env=env, text=True, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    except OSError:
        return False
    try:
        return "update" in asking.communicate(timeout=PATIENCE)[0].split()
    except subprocess.TimeoutExpired:
        asking.kill()
        number = (asking.communicate()[0].split() or [""])[0]
        if number.isdigit():  # else buttons would stay that do nothing
            with contextlib.suppress(OSError, subprocess.SubprocessError):
                subprocess.run(["gdbus", "call", "--session", "--dest", "org.freedesktop.Notifications", "--object-path", "/org/freedesktop/Notifications",
                                "--method", "org.freedesktop.Notifications.CloseNotification", number], env=env, timeout=5, capture_output=True)
        return False


def under_way():
    """Accepted updates whose drive is there."""
    with remembered() as state:
        return [path for path, entry in state["updates"].items() if entry["phase"] in ("download", "ready", "swapping") and os.path.isdir(os.path.dirname(path))]


def carry_on(path):
    """For the timer. Returns whether something is left to do later."""
    name = os.path.basename(path)
    with alone() as mine:
        if not mine:
            return False  # the other one does it
        try:
            done = finish(path)
        except Interrupted as error:
            print(f"{name}: interrupted, it goes on later ({error})")
            return True
        except Problem as error:
            notify.problem("update", name, f"{name} was not updated: {error}")
            print(f"{name} was not updated: {error}")
            return False
    notify.fixed(name, "update")
    text = f"{name} is updated. Load it once: the old version is deleted after the first answer" if done else f"{name} is downloaded. The new version runs the next time you load it"
    print(text)
    notify.show(text)
    return not done


def by_timer():
    """Returns the exit status."""
    left = [path for path in under_way() if carry_on(path)]
    if left:
        return AGAIN
    with remembered() as state:
        if time.time() - state.get("checked", 0) < EVERY:
            return 0
    if turn.others():
        return AGAIN  # reading so many files would slow the model down
    try:
        offers = newer(print)
    except NO_CONNECTION:
        return 0  # offline. The next start of the computer or the next week will do
    with remembered() as state:
        state["checked"] = time.time()
    later = False
    with concurrent.futures.ThreadPoolExecutor(max(1, len(offers))) as threads:
        asked = {threads.submit(ask, text): (path, files) for path, files, text in offers}
        for answer in concurrent.futures.as_completed(asked):
            path, files = asked[answer]
            if answer.result():
                try:
                    accept(path, files)
                except Problem as error:
                    print(error)
                    continue
                later |= carry_on(path)
    return AGAIN if later else 0


def progress(name, have, size):
    print(f"\r{name}: {have / 2**30:.2f} of {size / 2**30:.2f} GiB", end="", flush=True)


def by_hand(question):
    """`models update`: the same in the terminal. Returns the exit status."""
    def go_on(path):
        name = os.path.basename(path)
        with alone() as mine:
            if not mine:
                print("Another update is downloading now.")
                return False
            try:
                done = finish(path, progress)
            except (Problem, Interrupted) as error:
                print(f"\n{name}: {error}." + (" Run this again to go on." if isinstance(error, Interrupted) else " The old version is untouched."))
                return False
        print(f"\n{name} is " + ("updated. Load it once: the old version is deleted after its first answer." if done else
                                 "downloaded. A model is loaded, so the new version is put in place the next time you load it."))
        return True
    good = all([go_on(path) for path in under_way()])
    try:
        offers = newer(print)
    except NO_CONNECTION as error:
        raise OSError(f"Hugging Face cannot be reached ({error})") from None
    with remembered() as state:
        state["checked"] = time.time()
    for path, files, text in offers:
        print(f"\n{text}")
        if question("Download it now? yes or no [no]: ").strip().lower() in ("yes", "y"):
            try:
                accept(path, files)
            except Problem as error:
                print(error)
                good = False
                continue
            good &= go_on(path)
    if not offers:
        print("Nothing to update.")
    return 0 if good else 1


# --- the timer's units

def systemctl(*args):
    try:
        done = subprocess.run(["systemctl", "--user", *args], capture_output=True, text=True, timeout=30, stdin=subprocess.DEVNULL)
    except (OSError, subprocess.SubprocessError) as error:
        raise Problem(f"systemd does not answer ({error})") from None
    return done.returncode, (done.stdout + done.stderr).strip()


def unit(kind):
    return os.path.join(os.path.expanduser(UNITS), UNIT + kind)


def units(folder):
    command = os.path.join(folder, "bin", COMMAND)
    for sign, safe in (("\\", "\\\\"), ('"', '\\"'), ("%", "%%"), ("$", "$$")):
        command = command.replace(sign, safe)
    return {
        # Also after each login, to go on with a download that was interrupted. Then it looks for new versions only if a week is over.
        ".timer": f"{MARK}[Unit]\nDescription={NAME} looks for new versions of your models\n\n"
                  "[Timer]\nOnCalendar=weekly\nPersistent=true\nRandomizedDelaySec=1h\nOnStartupSec=10min\n\n[Install]\nWantedBy=timers.target\n",
        ".service": f"{MARK}[Unit]\nDescription={NAME} looks for new versions of your models\n\n"
                    f"[Service]\nType=exec\nExecStart=\"{command}\" models check\nNice=19\nIOSchedulingClass=idle\n"
                    f"SuccessExitStatus={AGAIN}\nRestartForceExitStatus={AGAIN}\nRestartSec=30min\n",
    }


def is_on(folder):
    """Whether the timer is set up, and for this installation."""
    try:
        with open(unit(".service"), encoding="utf-8") as file:
            return file.read() == units(folder)[".service"]
    except OSError:
        return False


def turn_on(folder):
    os.makedirs(os.path.expanduser(UNITS), exist_ok=True)
    for kind, text in units(folder).items():
        with open(unit(kind), "w", encoding="utf-8") as file:
            file.write(text)
    for step in (["daemon-reload"], ["enable", "--now", f"{UNIT}.timer"]):
        status, said = systemctl(*step)
        if status:
            turn_off(folder)
            raise Problem(said.splitlines()[0] if said else f"systemctl {step[0]} failed")


def turn_off(folder):
    """Returns whether it was on."""
    if not is_on(folder):
        return False
    with contextlib.suppress(Problem):
        systemctl("disable", "--now", f"{UNIT}.timer")
        systemctl("stop", f"{UNIT}.service")
    for kind in units(folder):
        remove(unit(kind))
    with contextlib.suppress(Problem):
        systemctl("daemon-reload")
    return True


def forget():
    """At uninstall. Returns files of unfinished updates, which stay."""
    if not os.path.isdir(place("")):
        return []
    with remembered() as state:
        left = [file[0] + ending for entry in state["updates"].values() for file in entry["files"] for ending in (NEW, OLD) if os.path.exists(file[0] + ending)]
    for name in ("updates.json", "updates.lock", "download.lock"):
        remove(place(name))
    with contextlib.suppress(OSError):
        os.rmdir(place(""))
    return left


def health(folder):
    """For `doctor`. Problem if something is wrong."""
    waits = {"download": "is not downloaded completely yet", "ready": "is downloaded and runs the next time you load it", "swapping": "is put in place the next time you load it",
             "trial": "is in place. The old version is deleted after its first answer", "bad": "did not answer. The old one comes back the next time you load it"}
    with remembered() if os.path.exists(place("updates.json")) else contextlib.nullcontext({"updates": {}}) as state:
        now = [f"{os.path.basename(path)}: the new version {waits[entry['phase']]}" for path, entry in state["updates"].items()]
        checked = state.get("checked")
    if not is_on(folder):
        return "\n".join([f"off. To look for new versions once a week: {COMMAND} updates on", *now])
    if systemctl("is-active", f"{UNIT}.timer")[1] != "active":
        raise Problem(f"the timer does not run. To repair it: {COMMAND} updates on")
    result = systemctl("show", "--property=Result", "--value", f"{UNIT}.service")[1]
    if result not in ("", "success"):
        raise Problem(f"the last look for new versions failed ({result}). The reason: journalctl --user -u {UNIT}")
    return "\n".join(["on, " + (f"last looked on {time.strftime('%Y-%m-%d', time.localtime(checked))}" if checked else "not looked yet"), *now])
