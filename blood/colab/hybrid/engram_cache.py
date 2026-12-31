"""What engram.py needs to ask a slow disk for less: a pool of readers that knows what is urgent, and a store of n-grams already read
that several processes share and that outlives them.

MEASURED on a Colab G4 runtime (one network disk): 2,350 random 4 KiB reads a second at any depth and without credit for idle time,
1,100 to 1,240 of 8 or 16 KiB, 740 of 64 KiB, and 352 MB/s in a row. So a step waits for its new n-grams (8 rows, 3.4 ms each), and what
runs ahead of it on a guess must stay few at a time: the disk serves them in the order they came.
"""
from __future__ import annotations

import atexit
import ctypes
import mmap
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import threading

import numpy as np

from blood.colab import canary

WAYS, TAG, HEAD = 8, 24, 4096
MAGIC = b"NGRAMS01"
URGENT, SOON, GUESS = 0, 1, 2       # the levels of a reading: this layer, a later one, perhaps never
SPARE = 2 << 30                     # RAM that must stay free when a store is made

SOURCE = r"""
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/resource.h>
#include <time.h>
#include <unistd.h>
#ifdef __linux__
#include <sys/syscall.h>
#endif

/* ---- a pool of readers ---- */
enum { LEVELS = 3, MOST = 512 };
typedef struct req { struct req *next; const int64_t *at; uint8_t *out; int64_t n, size, issued, open, failed; int fd, level; } req;
typedef struct { pthread_mutex_t lock; pthread_cond_t work, done; req *first[LEVELS]; int guesses, depth, stop, made; pthread_t t[MOST]; } pool;

static void unlist(pool *p, req *r) {
    for (req **q = &p->first[r->level]; *q; q = &(*q)->next) if (*q == r) { *q = r->next; return; }
}
static void enlist(pool *p, req *r) {
    req **q = &p->first[r->level];
    while (*q) q = &(*q)->next;
    r->next = 0;
    *q = r;
}
static int64_t get(int fd, uint8_t *out, int64_t size, int64_t at) {
    for (int64_t got = 0; got < size;) {
        ssize_t r = pread(fd, out + got, size - got, at + got);
        if (r < 0 && errno == EINTR) continue;
        if (r <= 0) return r ? errno : -1;
        got += r;
    }
    return 0;
}
static void *serve(void *v) {
    pool *p = v;
#ifdef __linux__
    setpriority(PRIO_PROCESS, syscall(SYS_gettid), 10);     /* of this thread: whoever computes goes first */
#endif
    pthread_mutex_lock(&p->lock);
    for (;;) {
        req *r = 0;
        for (int l = 0; l < LEVELS && !r; l++) if (l < LEVELS - 1 || p->guesses < p->depth) r = p->first[l];
        if (p->stop) break;
        if (!r) { pthread_cond_wait(&p->work, &p->lock); continue; }
        int64_t a = r->issued, few = r->n >= 8*p->made ? 8 : r->n/p->made + 1, b = a + few < r->n ? a + few : r->n, bad = 0;
        int guess = r->level == LEVELS - 1;
        r->issued = b; r->open++; p->guesses += guess;
        if (b == r->n) unlist(p, r);
        pthread_mutex_unlock(&p->lock);
        for (int64_t i = a; i < b && !bad; i++) bad = get(r->fd, r->out + i*r->size, r->size, r->at[i]);
        pthread_mutex_lock(&p->lock);
        p->guesses -= guess;
        if (guess && p->first[LEVELS - 1]) pthread_cond_signal(&p->work);
        if (bad && !r->failed) { r->failed = bad; if (r->issued < r->n) { unlist(p, r); r->issued = r->n; } }
        if (!--r->open && r->issued == r->n) pthread_cond_broadcast(&p->done);
    }
    pthread_mutex_unlock(&p->lock);
    return 0;
}
void *pool_new(int threads, int depth) {
    pool *p = calloc(1, sizeof *p);
    if (!p) return 0;
    pthread_mutex_init(&p->lock, 0); pthread_cond_init(&p->work, 0); pthread_cond_init(&p->done, 0);
    p->depth = depth;
    while (p->made < threads && p->made < MOST && !pthread_create(&p->t[p->made], 0, serve, p)) p->made++;
    if (!p->made) { free(p); return 0; }
    return p;
}
/* Only when nobody waits any more. */
void pool_end(pool *p) {
    pthread_mutex_lock(&p->lock); p->stop = 1; pthread_cond_broadcast(&p->work); pthread_mutex_unlock(&p->lock);
    for (int i = 0; i < p->made; i++) pthread_join(p->t[i], 0);
    free(p);
}
/* n pieces of size bytes at at[], one behind the other into out. Both must live until pool_wait has returned. */
void *pool_read(pool *p, int fd, const int64_t *at, int64_t n, int64_t size, uint8_t *out, int level) {
    req *r = calloc(1, sizeof *r);
    if (!r) return 0;
    r->fd = fd; r->at = at; r->n = n; r->size = size; r->out = out; r->level = level;
    pthread_mutex_lock(&p->lock);
    if (n) enlist(p, r);
    if (n >= p->made) pthread_cond_broadcast(&p->work); else for (int64_t i = 0; i < n; i++) pthread_cond_signal(&p->work);
    pthread_mutex_unlock(&p->lock);
    return r;
}
void pool_raise(pool *p, req *r, int level) {
    pthread_mutex_lock(&p->lock);
    if (level < r->level) {
        if (r->issued < r->n) { unlist(p, r); r->level = level; enlist(p, r); pthread_cond_broadcast(&p->work); }
        else r->level = level;
    }
    pthread_mutex_unlock(&p->lock);
}
/* What has not been asked of the disk is not asked any more. */
void pool_drop(pool *p, req *r) {
    pthread_mutex_lock(&p->lock);
    if (r->issued < r->n) { unlist(p, r); r->issued = r->n; r->failed = ECANCELED; if (!r->open) pthread_cond_broadcast(&p->done); }
    pthread_mutex_unlock(&p->lock);
}
/* 0, an errno, or -1 for the end of the file. */
int64_t pool_wait(pool *p, req *r) {
    pthread_mutex_lock(&p->lock);
    while (r->issued < r->n || r->open) pthread_cond_wait(&p->done, &p->lock);
    pthread_mutex_unlock(&p->lock);
    return r->failed;
}
int pool_done(pool *p, req *r) {
    pthread_mutex_lock(&p->lock);
    int done = r->issued == r->n && !r->open;
    pthread_mutex_unlock(&p->lock);
    return done;
}
void pool_free(req *r) { free(r); }

typedef struct { int fd, direct; const int64_t *at, *to, *span; int64_t spans, size, next, failed; uint8_t *out; const volatile uint8_t *stop; } scan;
static void *sweep(void *p) {
    scan *j = p;
    uint8_t *room = 0;
    int64_t have = 0;
    for (;;) {
        int64_t s = __atomic_fetch_add(&j->next, 1, __ATOMIC_RELAXED);
        if (s >= j->spans || *j->stop || __atomic_load_n(&j->failed, __ATOMIC_RELAXED)) break;
        int64_t a = j->span[s], b = j->span[s + 1], start = j->at[a] & -4096, len = j->at[b - 1] + j->size - start, all = (len + 4095) & -4096, bad = 0;
        if (all > have) {
            free(room);
            room = 0;
            if (posix_memalign((void **)&room, 4096, have = all)) { __atomic_store_n(&j->failed, ENOMEM, __ATOMIC_RELAXED); break; }
        }
        for (int64_t got = 0; got < len && !bad;) {       /* the file may end within the last page */
            ssize_t r = pread(j->fd, room + got, all - got, start + got);
            if (r < 0 && errno == EINTR) continue;
            if (r <= 0) bad = r ? errno : -1; else got += r;
            if (j->direct && got < len && got & 4095) bad = -1;
        }
        if (bad) { __atomic_store_n(&j->failed, bad, __ATOMIC_RELAXED); break; }
        for (int64_t i = a; i < b; i++) memcpy(j->out + j->to[i]*j->size, room + j->at[i] - start, j->size);
#ifdef POSIX_FADV_DONTNEED
        if (!j->direct) posix_fadvise(j->fd, start, all, POSIX_FADV_DONTNEED);      /* 200 GB pass by: they must not push out anything else */
#endif
    }
    free(room);
    return 0;
}
/* Neighbours in one read: at[] ascends, piece i goes to place to[i], span[s]..span[s + 1] are the pieces of a read. Whole pages, so that
   fd may be one of O_DIRECT. */
int64_t read_spans(int fd, int direct, const int64_t *at, const int64_t *to, const int64_t *span, int64_t spans, int64_t size, uint8_t *out, int threads, const uint8_t *stop) {
    scan j = {fd, direct, at, to, span, spans, size, 0, 0, out, stop};
    pthread_t t[MOST];
    int made = 0;
    if (threads > MOST) threads = MOST;
    if (threads > spans) threads = spans;
    while (made < threads - 1 && !pthread_create(&t[made], 0, sweep, &j)) made++;
    sweep(&j);
    for (int i = 0; i < made; i++) pthread_join(t[i], 0);
    return j.failed;
}

/* ---- the store ---- */
/* Sets of 8 places. No lock: a place whose sum does not fit its bytes counts as empty, whoever wrote it or died writing it. */
enum { WAYS = 8 };
typedef struct { uint64_t key, sum; uint32_t kind, used; } tag;      /* kind 0: empty */
static uint64_t mix(uint64_t h) { h ^= h >> 32; h *= 0xd6e8feb86659fd93ull; h ^= h >> 32; h *= 0xd6e8feb86659fd93ull; return h ^ h >> 32; }
static uint64_t sum(uint64_t key, uint32_t kind, const uint8_t *d, int64_t size) {
    uint64_t h[4] = {key, kind, 0x9e3779b97f4a7c15ull, (uint64_t)size}, w[4];
    int64_t i = 0;
    for (; i + 32 <= size; i += 32) {
        memcpy(w, d + i, 32);
        for (int k = 0; k < 4; k++) { h[k] = (h[k] ^ w[k])*0x9fb21c651e98df25ull; h[k] ^= h[k] >> 29; }
    }
    if (i < size) { memset(w, 0, 32); memcpy(w, d + i, size - i); for (int k = 0; k < 4; k++) { h[k] = (h[k] ^ w[k])*0x9fb21c651e98df25ull; h[k] ^= h[k] >> 29; } }
    return mix(mix(mix(mix(h[0]) ^ h[1]) ^ h[2]) ^ h[3]);
}
static tag *set_of(uint8_t *tags, uint64_t sets, uint64_t key, uint32_t kind) { return (tag *)tags + (mix(key + kind*0x9e3779b97f4a7c15ull) % sets)*WAYS; }
static int way_of(const tag *t, uint64_t key, uint32_t kind) {
    for (int w = 0; w < WAYS; w++) if (t[w].key == key && __atomic_load_n(&t[w].kind, __ATOMIC_ACQUIRE) == kind) return w;
    return -1;
}
/* have[i] = 1 and the bytes in out[i], for each n-gram that is there. */
int64_t store_find(uint8_t *tags, uint8_t *data, uint64_t sets, int64_t size, const uint32_t *kind, const uint64_t *key, int64_t n, uint8_t *out, uint8_t *have) {
    uint32_t now = time(0);
    int64_t found = 0;
    for (int64_t i = 0; i < n; i++) {
        tag *t = set_of(tags, sets, key[i], kind[i]);
        int w = way_of(t, key[i], kind[i]);
        have[i] = 0;
        if (w < 0) continue;
        uint64_t s = t[w].sum;
        memcpy(out + i*size, data + ((t - (tag *)tags) + w)*size, size);
        if (s != sum(key[i], kind[i], out + i*size, size)) continue;
        t[w].used = now;
        have[i] = 1; found++;
    }
    return found;
}
/* The one of a set that was used longest ago makes room. */
void store_put(uint8_t *tags, uint8_t *data, uint64_t sets, int64_t size, const uint32_t *kind, const uint64_t *key, int64_t n, const uint8_t *in) {
    uint32_t now = time(0);
    for (int64_t i = 0; i < n; i++) {
        tag *t = set_of(tags, sets, key[i], kind[i]);
        int w = way_of(t, key[i], kind[i]);
        if (w < 0) {
            w = 0;
            for (int k = 0; k < WAYS; k++) {
                if (!t[k].kind) { w = k; break; }
                if (t[k].used < t[w].used) w = k;
            }
        }
        __atomic_store_n(&t[w].kind, 0, __ATOMIC_SEQ_CST);
        memcpy(data + ((t - (tag *)tags) + w)*size, in + i*size, size);
        t[w].key = key[i]; t[w].sum = sum(key[i], kind[i], in + i*size, size); t[w].used = now;
        __atomic_store_n(&t[w].kind, kind[i], __ATOMIC_RELEASE);
    }
}
int64_t store_has(uint8_t *tags, uint64_t sets, const uint32_t *kind, const uint64_t *key, int64_t n, uint8_t *have) {
    int64_t found = 0;
    for (int64_t i = 0; i < n; i++) found += have[i] = way_of(set_of(tags, sets, key[i], kind[i]), key[i], kind[i]) >= 0;
    return found;
}
/* The n-grams of ids[before..n] that the store lacks: out[k] = how many up to token k, each counted once. The hash is that of Hash.grams.
   seen: room for [n - before][slots*(gram - 1)][2]. */
void store_missing(uint8_t *tags, uint64_t sets, const uint64_t *map, int64_t words, int64_t pad, const uint64_t *mult, int slots, int gram,
                   const int64_t *ids, int64_t before, int64_t n, uint64_t *seen, int64_t *out) {
    int64_t all = 0, made = 0, each = slots*(gram - 1);
    for (int64_t p = before; p < n; p++) for (int e = 0; e < slots; e++) {
        uint64_t h = 0;
        int blocked = 0;
        for (int s = 0; s < gram; s++) {
            blocked = blocked || s > p || ids[p - s] < 0 || ids[p - s] >= words;
            h ^= map[blocked ? pad : ids[p - s]]*mult[e*gram + s];
            if (!s) continue;
            seen[2*all] = h; seen[2*all++ + 1] = e*(gram - 1) + s;
            if (sets) for (int c = 0; c < WAYS*(int)sizeof(tag); c += 64) __builtin_prefetch((char *)set_of(tags, sets, h, e*(gram - 1) + s) + c);
        }
    }
    for (int64_t i = 0; i < all; i++) {
        uint64_t h = seen[2*i], kind = seen[2*i + 1];
        int64_t k = i % each;       /* the same kind of the tokens before */
        while (k < i && seen[2*k] != h) k += each;
        if (k >= i && !(sets && way_of(set_of(tags, sets, h, kind), h, kind) >= 0)) made++;
        if (i % each == each - 1) out[i/each] = made;
    }
}
"""

_lib, _lib_lock = None, threading.Lock()


def library():
    """The code above, compiled once a process, or None without a compiler."""
    global _lib
    with _lib_lock:
        cc = shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")
        if _lib is None and cc:
            room = tempfile.mkdtemp(prefix="engram_reader_")        # of this user alone
            atexit.register(shutil.rmtree, room, True)
            source, lib = Path(room)/"reader.c", Path(room)/"reader.so"
            source.write_text(SOURCE)
            done = subprocess.run([cc, "-O3", "-shared", "-fPIC", "-pthread", str(source), "-o", str(lib)], capture_output=True, text=True)
            if done.returncode:
                raise RuntimeError("engram reader: " + done.stderr)
            c, p, i, n = ctypes.CDLL(str(lib)), ctypes.c_void_p, ctypes.c_int, ctypes.c_int64
            for name, back, args in (
                    ("pool_new", p, (i, i)), ("pool_end", None, (p,)), ("pool_read", p, (p, i, p, n, n, p, i)), ("pool_raise", None, (p, p, i)),
                    ("pool_drop", None, (p, p)), ("pool_wait", n, (p, p)), ("pool_done", i, (p, p)), ("pool_free", None, (p,)),
                    ("read_spans", n, (i, i, p, p, p, n, n, p, i, p)), ("store_find", n, (p, p, n, n, p, p, n, p, p)),
                    ("store_put", None, (p, p, n, n, p, p, n, p)), ("store_has", n, (p, n, p, p, n, p)),
                    ("store_missing", None, (p, n, p, n, n, p, i, i, p, n, n, p, p))):
                f = getattr(c, name)
                f.restype, f.argtypes = back, args
            _lib = c
    return _lib


def check(code):
    if code:
        raise OSError(code, os.strerror(code)) if code > 0 else EOFError("the Engram file ends too early")


class Reading:
    """Pieces of a file on their way, of one thread. Whoever has it must end() it, also after drop(): only then may its memory go."""

    def __init__(self, pool, at, size, level):
        self.pool, self.at = pool, np.ascontiguousarray(at, np.int64)
        self.out, self.code, self.dropped = np.empty((len(self.at), size), np.uint8), None, False
        self.req = pool.lib.pool_read(pool.pool, pool.fd, self.at.ctypes.data, len(self.at), size, self.out.ctypes.data, level)
        if not self.req:
            raise MemoryError("a reading of the Engram")

    def hurry(self, level):
        """Now it is wanted. False if it has been dropped."""
        if not self.dropped:
            self.pool.lib.pool_raise(self.pool.pool, self.req, level)
        return not self.dropped

    def drop(self):
        self.dropped = True
        self.pool.lib.pool_drop(self.pool.pool, self.req)

    def done(self):
        return bool(self.pool.lib.pool_done(self.pool.pool, self.req))

    def end(self):
        """Waits. True if all bytes are there."""
        self.code = self.pool.lib.pool_wait(self.pool.pool, self.req)
        self.pool.lib.pool_free(self.req)
        self.req = None
        return self.code == 0


class Pool:
    """depth: guesses at the disk at once, so few that what is wanted for sure waits 4 ms at most behind them on the slowest disk.

    The threads are nice and may run where the thread that makes the pool may: make it before the expert team moves that thread to the CPUs it
    leaves over. On the G4, whole engine, all rows cold, K=1: 43.1 ms with 128 threads made for every read, 41.0 with 4 nice ones on the 2 CPUs
    of the leading thread, 38.4 with 4 nice ones anywhere. At K=4 and 6 the three are within 3 ms: the disk's quota is what a step waits for."""

    def __init__(self, fd, threads, depth=8):
        self.lib, self.fd = library(), fd
        self.pool = self.lib.pool_new(threads, depth)
        if not self.pool:
            raise RuntimeError("no thread for the Engram's reads")

    def read(self, at, size, level=URGENT):
        return Reading(self, at, size, level)

    def close(self):
        if self.pool:
            self.lib.pool_end(self.pool)
            self.pool = None


def free_ram():
    return canary.available_ram()


class Store:
    """n-grams read before: heads rows each, found by kind (layer and order) and hash. In the RAM of this process, or, with a path in
    /dev/shm, in a file that all engines of this table use and that stays when they end; rm frees it. name: 32 bytes that say which table."""

    def __init__(self, room, size, path=None, name=bytes(32)):
        self.lib, self.size = library(), size
        self.sets = max(int(room) - HEAD, 0)//(WAYS*(TAG + size)) if self.lib else 0
        self.map = None
        if not self.sets:
            return
        if path is None:
            self._bind(mmap.mmap(-1, self._bytes()))
            return
        head = MAGIC + name + np.array([self.sets, size], "<u8").tobytes()
        try:
            self._open(path, head)
        except FileNotFoundError:
            self._make(path, head)
            self._open(path, head)

    def _bytes(self):
        return HEAD + self.sets*WAYS*(TAG + self.size)

    def _bind(self, m):
        self.map = m
        base = np.frombuffer(m, np.uint8).ctypes.data
        self.tags, self.data = base + HEAD, base + HEAD + self.sets*WAYS*TAG

    def _open(self, path, head):
        fd = os.open(path, os.O_RDWR | getattr(os, "O_NOFOLLOW", 0))
        try:
            there, got = os.fstat(fd), os.pread(fd, len(head), 0)
            if there.st_uid != os.getuid():
                raise PermissionError(f"{path} belongs to another user")
            if got[:40] != head[:40] or got[48:] != head[48:]:
                raise ValueError(f"{path} is not a store of this Engram table: remove it or name another")
            self.sets = int(np.frombuffer(got, "<u8", 1, 40)[0])        # its size stays that of its maker
            if self.sets < 1 or there.st_size != self._bytes():
                raise ValueError(f"{path} is not whole")
            self._bind(mmap.mmap(fd, self._bytes()))
        finally:
            os.close(fd)

    def _make(self, path, head):
        """Under another name first, and all its memory at once: a full /dev/shm is an error here and not a SIGBUS later."""
        need, free = self._bytes(), free_ram()
        if free is not None and free < need + SPARE:
            raise MemoryError(f"{need/1e9:.1f} GB for {path}, but only {free/1e9:.1f} GB of RAM are free")
        fd, mine = tempfile.mkstemp(prefix=Path(path).name + ".", dir=Path(path).parent)
        try:
            if hasattr(os, "posix_fallocate"):
                os.posix_fallocate(fd, 0, need)
            else:
                os.ftruncate(fd, need)
            os.pwrite(fd, head, 0)
            try:
                os.link(mine, path)
            except FileExistsError:
                pass            # another process was faster: its store is as good
        finally:
            os.close(fd)
            os.unlink(mine)

    def find(self, kinds, keys, out):
        """uint8 [n, size] out gets those that are there. Returns which."""
        have = np.zeros(len(keys), np.uint8)
        if self.map is not None and len(keys):
            k, g = self._names(kinds, keys)
            self.lib.store_find(self.tags, self.data, self.sets, self.size, k.ctypes.data, g.ctypes.data, len(g), out.ctypes.data, have.ctypes.data)
        return have.astype(bool)

    def has(self, kinds, keys):
        have = np.zeros(len(keys), np.uint8)
        if self.map is not None and len(keys):
            k, g = self._names(kinds, keys)
            self.lib.store_has(self.tags, self.sets, k.ctypes.data, g.ctypes.data, len(g), have.ctypes.data)
        return have.astype(bool)

    def put(self, kinds, keys, rows):
        if self.map is not None and len(keys):
            (k, g), rows = self._names(kinds, keys), np.ascontiguousarray(rows)
            self.lib.store_put(self.tags, self.data, self.sets, self.size, k.ctypes.data, g.ctypes.data, len(g), rows.ctypes.data)

    @staticmethod
    def _names(kinds, keys):
        return np.ascontiguousarray(np.asarray(kinds) + 1, np.uint32), np.ascontiguousarray(keys, np.uint64)


def popular(hash, tokens, most):
    """The n-grams that a text has most often, at most `most` in each layer: (kinds, keys), those seen once left out."""
    kinds, keys, orders = [], [], hash.orders
    for slot in range(len(hash.layers)):
        found = [np.unique(g, return_counts=True) for g in hash.grams(slot, tokens)]
        counts = np.concatenate([n for _, n in found])
        least = 2
        if (counts >= 2).sum() > most:          # all of a count or none: the layers then have the same n-grams
            least = int(np.partition(counts, len(counts) - most - 1)[len(counts) - most - 1]) + 1
        for o in range(orders):
            key = found[o][0][found[o][1] >= max(least, 2)]
            keys.append(key)
            kinds.append(np.full(len(key), slot*orders + o))
    return np.concatenate(kinds), np.concatenate(keys)
