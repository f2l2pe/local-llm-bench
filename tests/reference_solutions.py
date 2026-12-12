"""Reference solutions used only to validate that each task's hidden tests are satisfiable."""

REFS: dict[str, str] = {}

REFS["ttl_cache"] = '''
import time
from collections import OrderedDict

class TTLCache:
    def __init__(self, capacity, ttl, clock=time.monotonic):
        if capacity <= 0:
            raise ValueError("capacity")
        self.capacity, self.ttl, self.clock = capacity, ttl, clock
        self._d = OrderedDict()

    def _purge(self):
        now = self.clock()
        for k in [k for k, (_, e) in self._d.items() if now >= e]:
            del self._d[k]

    def put(self, key, value, ttl=None):
        self._purge()
        t = self.ttl if ttl is None else ttl
        if key in self._d:
            del self._d[key]
        elif len(self._d) >= self.capacity:
            self._d.popitem(last=False)
        self._d[key] = (value, self.clock() + t)

    def get(self, key, default=None):
        self._purge()
        if key not in self._d:
            return default
        self._d.move_to_end(key)
        return self._d[key][0]

    def peek(self, key, default=None):
        self._purge()
        return self._d[key][0] if key in self._d else default

    def delete(self, key):
        self._purge()
        return self._d.pop(key, None) is not None

    def __len__(self):
        self._purge()
        return len(self._d)

    def keys(self):
        self._purge()
        return list(self._d)
'''

REFS["expr_eval"] = '''
import re
_TOK = re.compile(r"\\s*(?:(\\d+\\.?\\d*|\\.\\d+)|(\\*\\*|[-+*/()]))")

def _tokenize(s):
    out, i = [], 0
    s = s.rstrip()
    while i < len(s):
        m = _TOK.match(s, i)
        if not m:
            raise ValueError("bad char")
        if m.group(1) is not None:
            t = m.group(1)
            out.append(("n", float(t) if "." in t else int(t)))
        else:
            out.append(("o", m.group(2)))
        i = m.end()
    return out

def evaluate(expr):
    toks = _tokenize(expr)
    pos = 0
    def peek():
        return toks[pos] if pos < len(toks) else (None, None)
    def eat():
        nonlocal pos
        t = toks[pos]; pos += 1; return t
    def e():
        v = t()
        while peek() in (("o", "+"), ("o", "-")):
            op = eat()[1]; r = t()
            v = v + r if op == "+" else v - r
        return v
    def t():
        v = u()
        while peek() in (("o", "*"), ("o", "/")):
            op = eat()[1]; r = u()
            v = v * r if op == "*" else v / r
        return v
    def u():
        if peek() in (("o", "+"), ("o", "-")):
            op = eat()[1]; v = u()
            return v if op == "+" else -v
        return p()
    def p():
        b = a()
        if peek() == ("o", "**"):
            eat(); return b ** u()
        return b
    def a():
        nonlocal pos
        k, v = peek()
        if k == "n":
            eat(); return v
        if (k, v) == ("o", "("):
            eat(); r = e()
            if peek() != ("o", ")"):
                raise ValueError("paren")
            eat(); return r
        raise ValueError("unexpected")
    r = e()
    if pos != len(toks):
        raise ValueError("trailing")
    return r
'''

REFS["toposort"] = '''
import heapq

class CycleError(ValueError):
    pass

def _prep(graph):
    deps = {}
    for n, ds in graph.items():
        deps.setdefault(n, set()).update(ds)
        for d in ds:
            deps.setdefault(d, set())
    return deps

def toposort(graph):
    deps = _prep(graph)
    rev = {n: [] for n in deps}
    indeg = {n: len(ds) for n, ds in deps.items()}
    for n, ds in deps.items():
        for d in ds:
            rev[d].append(n)
    h = [n for n, k in indeg.items() if k == 0]
    heapq.heapify(h)
    out = []
    while h:
        n = heapq.heappop(h)
        out.append(n)
        for m in rev[n]:
            indeg[m] -= 1
            if indeg[m] == 0:
                heapq.heappush(h, m)
    if len(out) != len(deps):
        raise CycleError("cycle")
    return out

def levels(graph):
    deps = _prep(graph)
    order = toposort(graph)
    lvl = {}
    for n in order:
        lvl[n] = 1 + max((lvl[d] for d in deps[n]), default=-1)
    res = []
    for n in order:
        while len(res) <= lvl[n]:
            res.append([])
        res[lvl[n]].append(n)
    return [sorted(x) for x in res]
'''

REFS["intervalmap"] = '''
import bisect


class IntervalMap:
    def __init__(self):
        self._starts = []
        self._ends = []
        self._vals = []

    def _coalesce(self):
        starts, ends, vals = [], [], []
        for s, e, v in zip(self._starts, self._ends, self._vals):
            if starts and ends[-1] == s and vals[-1] == v:
                ends[-1] = e
            else:
                starts.append(s)
                ends.append(e)
                vals.append(v)
        self._starts, self._ends, self._vals = starts, ends, vals

    def _replace(self, start, end, new_piece):
        i = bisect.bisect_right(self._ends, start)
        j = bisect.bisect_left(self._starts, end)
        pieces = []
        if i < j and self._starts[i] < start:
            pieces.append((self._starts[i], start, self._vals[i]))
        if new_piece is not None:
            pieces.append(new_piece)
        if i < j and self._ends[j - 1] > end:
            pieces.append((end, self._ends[j - 1], self._vals[j - 1]))
        starts = self._starts[:i] + [p[0] for p in pieces] + self._starts[j:]
        ends = self._ends[:i] + [p[1] for p in pieces] + self._ends[j:]
        vals = self._vals[:i] + [p[2] for p in pieces] + self._vals[j:]
        self._starts, self._ends, self._vals = starts, ends, vals
        self._coalesce()

    def set(self, start, end, value):
        if start >= end:
            return
        self._replace(start, end, (start, end, value))

    def delete(self, start, end):
        if start >= end:
            return
        self._replace(start, end, None)

    def get(self, point, default=None):
        i = bisect.bisect_right(self._starts, point) - 1
        if i >= 0 and point < self._ends[i]:
            return self._vals[i]
        return default

    def items(self):
        return list(zip(self._starts, self._ends, self._vals))
'''

REFS["limiter_bugfix"] = '''
class SlidingWindowLimiter:
    def __init__(self, limit, window):
        self.limit = limit
        self.window = window
        self._events = {}

    def _prune(self, key, now):
        ev = self._events.get(key)
        if ev is None:
            return []
        while ev and now - ev[0] >= self.window:
            ev.pop(0)
        return ev

    def allow(self, key, now):
        ev = self._events.setdefault(key, [])
        self._prune(key, now)
        if len(ev) >= self.limit:
            return False
        ev.append(now)
        return True

    def remaining(self, key, now):
        return self.limit - len(self._prune(key, now))

    def retry_after(self, key, now):
        ev = self._prune(key, now)
        if len(ev) < self.limit:
            return 0
        return max(0, ev[0] + self.window - now)

    def reset(self, key=None):
        if key is None:
            self._events.clear()
        else:
            self._events.pop(key, None)
'''

REFS["table_spec"] = '''
def format_table(headers, rows):
    n = len(headers)
    for r in rows:
        if len(r) != n:
            raise ValueError("row length")
    def fmt(x):
        if x is None:
            return "-"
        if isinstance(x, float):
            return f"{x:.2f}"
        return str(x)
    cells = [[fmt(c) for c in r] for r in rows]
    numeric = []
    for j in range(n):
        col = [r[j] for r in rows if r[j] is not None]
        numeric.append(bool(col) and all(isinstance(c, (int, float)) and not isinstance(c, bool) for c in col))
    widths = [max([len(headers[j])] + [len(c[j]) for c in cells]) for j in range(n)]
    def line(vals):
        parts = []
        for j, v in enumerate(vals):
            parts.append(" " + (v.rjust(widths[j]) if numeric[j] else v.ljust(widths[j])) + " ")
        return "|" + "|".join(parts) + "|"
    border = "+" + "+".join("-" * (w + 2) for w in widths) + "+"
    return "\\n".join([border, line(headers), border] + [line(c) for c in cells] + [border])
'''

REFS["semver"] = '''
import re
_ID = r"(?:0|[1-9][0-9]*)"
_PRE = r"(?:0|[1-9][0-9]*|[0-9]*[A-Za-z-][0-9A-Za-z-]*)"
_RE = re.compile(rf"({_ID})\\.({_ID})\\.({_ID})(?:-({_PRE}(?:\\.{_PRE})*))?(?:\\+([0-9A-Za-z-]+(?:\\.[0-9A-Za-z-]+)*))?")

def _parse(v):
    m = _RE.fullmatch(v) if isinstance(v, str) else None
    if not m:
        raise ValueError(v)
    return (int(m[1]), int(m[2]), int(m[3])), (m[4].split(".") if m[4] else None)

def is_valid(v):
    try:
        _parse(v)
        return True
    except ValueError:
        return False

def _pre_cmp(a, b):
    if a is None and b is None: return 0
    if a is None: return 1
    if b is None: return -1
    for x, y in zip(a, b):
        if x == y: continue
        xn, yn = x.isdigit(), y.isdigit()
        if xn and yn:
            return -1 if int(x) < int(y) else 1
        if xn: return -1
        if yn: return 1
        return -1 if x < y else 1
    return (len(a) > len(b)) - (len(a) < len(b))

def compare_versions(a, b):
    (na, pa), (nb, pb) = _parse(a), _parse(b)
    if na != nb:
        return -1 if na < nb else 1
    return _pre_cmp(pa, pb)

def sort_versions(versions):
    import functools
    for v in versions:
        _parse(v)
    return sorted(versions, key=functools.cmp_to_key(compare_versions))
'''

# buggy retry-queue fix (task 2 reference)
REFS["retryqueue_bugfix"] = '''
import heapq
from dataclasses import dataclass, field

@dataclass
class TaskRecord:
    task_id: str
    payload: dict
    run_at: float
    max_attempts: int
    base_delay: float
    attempts: int = 0
    status: str = "pending"
    tags: list = None


class PriorityRetryQueue:
    def __init__(self):
        self._heap = []
        self._seq = 0
        self._tasks = {}

    def _push(self, rec):
        self._seq += 1
        heapq.heappush(self._heap, (rec.run_at, self._seq, rec.task_id, rec.run_at))

    def enqueue(self, task_id, payload, run_at, max_attempts=3, base_delay=2.0, tags=None):
        if task_id in self._tasks and self._tasks[task_id].status not in ("done", "dead", "cancelled"):
            raise ValueError(task_id)
        rec = TaskRecord(task_id, dict(payload), run_at, max_attempts, base_delay, tags=list(tags or []) + ["queued"])
        self._tasks[task_id] = rec
        self._push(rec)
        return rec

    def reschedule(self, task_id, new_run_at):
        rec = self._tasks[task_id]
        if rec.status != "pending":
            raise RuntimeError("pending only")
        rec.run_at = new_run_at
        self._push(rec)

    def cancel(self, task_id):
        rec = self._tasks.get(task_id)
        if not rec or rec.status != "pending":
            return False
        rec.status = "cancelled"
        return True

    def pop_ready(self, now):
        while self._heap and self._heap[0][0] <= now:
            run_at, _, task_id, stamp = heapq.heappop(self._heap)
            rec = self._tasks.get(task_id)
            if rec and rec.status == "pending" and rec.run_at == stamp and stamp == run_at:
                rec.status = "inflight"
                return rec
        return None

    def ack(self, task_id):
        rec = self._tasks[task_id]
        if rec.status != "inflight":
            raise RuntimeError("not inflight")
        rec.status = "done"

    def fail(self, task_id, now):
        rec = self._tasks[task_id]
        if rec.status != "inflight":
            raise RuntimeError("not inflight")
        rec.attempts += 1
        if rec.attempts >= rec.max_attempts:
            rec.status = "dead"
            return "dead"
        rec.run_at = now + rec.base_delay * (2 ** (rec.attempts - 1))
        rec.status = "pending"
        self._push(rec)
        return "retried"

    def get(self, task_id):
        return self._tasks.get(task_id)
'''
