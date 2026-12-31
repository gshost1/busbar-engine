"""Which places of a prompt the engine's prefix store is to keep, and how to have a text read ahead of time.

With `layer relay --serve 1 --store DIR` (blood/engine/layer/store.blood) the engine keeps what it has worked out for a
text on disk and never reads that text again: not in the next turn, in another chat, after a restart, or on another
machine that got the directory. It keeps the ends of prompts by itself. It can only go on from places it kept, so the
server names those that other chats will share, in the `save=` of a run:

* the end of the system prompt and tools. In the pinned DeepSeek template that is the first <｜User｜>, itself included:
  the effort, the system text and the tools come before it. Every new chat of the same agent begins there;
* where a prompt leaves an earlier one of another chat, for system prompts that end in something new each time, such as
  the date, or chats that begin with the same document. The first of them has no copy there yet; from the third on it pays.

To have a long text read ahead of time, send the chat as it will be asked, up to the end of the text, with
`"max_tokens": 1` to /v1/chat/completions, and throw the answer away:

    {"messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": LONG_TEXT}], "max_tokens": 1}

The answer comes when the text is read. Any later chat with the same system prompt, tools and reasoning effort whose
first user message begins with LONG_TEXT then goes on from its end. The template puts two tokens behind the text, well
within the 64 tokens the engine can step back from a place it kept. usage.prompt_tokens_details.cached_tokens of the later
answer says how much was not read again: it is `reused=` of the engine's `start` line, from whichever source.
"""

from __future__ import annotations

from array import array
from collections import OrderedDict, deque
import hashlib
import threading
from typing import Deque, Iterable, List, Sequence, Tuple

USER_ID = 128803  # <｜User｜>
LEAST = 512  # shorter prefixes are read as fast as they are loaded
BACK = 64  # so far the engine goes back from a place it kept: MAX_T + --back
RECENT = 8
MAX_PLACES = 3  # bound named saves, leaving room for the engine's final save
MAX_ANSWERS = 4096  # one agent chat can hold hundreds, and needs all of its own
MAX_ANSWER_BYTES = 64 << 20
ANSWER_OVERHEAD = 256  # keys and bookkeeping of one answer, about


def packed(tokens: Sequence[int]) -> array:
    """The same tokens side by side, which compare over ten times faster than a list of objects."""
    return tokens if isinstance(tokens, array) else array("I", tokens)


def shared(a: Sequence[int], b: Sequence[int]) -> int:
    """How many tokens two texts have in common. Both must be lists, or both packed."""
    low, limit, step = 0, min(len(a), len(b)), 64
    # In growing pieces, as slices compare much faster than single tokens and most texts part early.
    while low < limit:
        high = min(low + step, limit)
        if a[low:high] != b[low:high]:
            # The first difference is in low..high: halve that.
            while high - low > 1:
                mid = (low + high) // 2
                if a[low:mid] == b[low:mid]:
                    low = mid
                else:
                    high = mid
            return low
        low = high
        step = min(step * 2, 1 << 16)
    return low


def system_end(tokens: Sequence[int]) -> int:
    """One past the first <｜User｜>; 0: there is none."""
    try:
        return tokens.index(USER_ID) + 1
    except ValueError:
        return 0


def _select(sys_end: int, candidates: Iterable[int], limit: int) -> List[int]:
    """Pick up to MAX_PLACES sorted boundaries spaced by at least LEAST, preferring sys_end."""
    chosen: List[int] = []
    if LEAST <= sys_end < limit:
        chosen.append(sys_end)
    for place in sorted(candidates, reverse=True):
        if len(chosen) >= MAX_PLACES:
            break
        if not (LEAST <= place < limit):
            continue
        if all(abs(place - kept) >= LEAST for kept in chosen):
            chosen.append(place)
    chosen.sort()
    return chosen


class Boundaries:
    """Names the places of each prompt that are worth keeping."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._seq = 0
        self._recent: Deque[Tuple[int, array]] = deque(maxlen=RECENT)

    def of(self, tokens: List[int]) -> List[int]:
        sys_end = system_end(tokens)
        this = packed(tokens)
        with self._lock:
            earlier = list(self._recent)

        candidates: set[int] = set()
        superseded: List[int] = []
        for seq, text in earlier:
            same = shared(text, this)
            # The next turn of a chat leaves the old prompt at its end, which the engine keeps anyway.
            if same < len(text) - BACK:
                candidates.add(same)
            else:
                superseded.append(seq)

        with self._lock:
            if superseded:
                drop = set(superseded)
                self._recent = deque(
                    (entry for entry in self._recent if entry[0] not in drop),
                    maxlen=RECENT,
                )
            self._seq += 1
            self._recent.append((self._seq, this))

        return _select(sys_end, candidates, len(tokens))


class AnswerMemory:
    """The ids the engine generated, for answers that the template would write with other ids.

    A model may split a text into other tokens than the tokenizer does, write JSON with other spaces, or be cut off.
    The next turn then parts from what the engine holds in the middle of the last answer. An answer is found again only
    by all the ids of the prompt it was generated from and by the ids the template gives for the message. So the message
    says what the client was sent, or it is not replaced; and one chat never gets anything from another one.
    """

    def __init__(self, max_answers: int = MAX_ANSWERS, max_bytes: int = MAX_ANSWER_BYTES) -> None:
        self.max_answers = max_answers
        self.max_bytes = max_bytes
        self.bytes = 0
        self._lock = threading.Lock()
        self._answers: "OrderedDict[bytes, array]" = OrderedDict()  # the longest unused first

    def __len__(self) -> int:
        return len(self._answers)

    @staticmethod
    def _key(before, plain: Sequence[int]) -> bytes:
        return before.digest() + hashlib.sha256(packed(plain)).digest()

    @staticmethod
    def _cost(ids: array) -> int:
        return len(ids) * ids.itemsize + ANSWER_OVERHEAD

    def remember(self, prompt: Sequence[int], plain: Sequence[int], generated: Sequence[int]) -> None:
        """After `prompt` the engine holds `generated`, for which the template writes `plain`."""
        key = self._key(hashlib.sha256(packed(prompt)), plain)
        ids = array("I", generated)
        with self._lock:
            old = self._answers.pop(key, None)
            if old is not None:
                self.bytes -= self._cost(old)
            if ids == packed(plain) or self._cost(ids) > self.max_bytes:
                return
            self._answers[key] = ids
            self.bytes += self._cost(ids)
            while len(self._answers) > self.max_answers or self.bytes > self.max_bytes:
                _, dropped = self._answers.popitem(last=False)
                self.bytes -= self._cost(dropped)

    def restore(self, tokens: List[int], assistant_id: int, end_id: int) -> List[int]:
        """`tokens` with the generated ids in the place of every answer that is remembered.

        Only the template writes control ids, never the text of a message. So an answer is what stands between
        <｜Assistant｜> with its <think> or </think> and the next end of sentence.
        """
        if not self._answers:
            return tokens
        out: List[int] = []
        before = hashlib.sha256()
        done = 0
        try:
            while True:
                start = tokens.index(assistant_id, done) + 2
                end = tokens.index(end_id, start) + 1
                part = tokens[done:start]
                out += part
                before.update(packed(part))
                answer = tokens[start:end]
                key = self._key(before, answer)
                with self._lock:
                    generated = self._answers.get(key)
                    if generated is not None:
                        self._answers.move_to_end(key)
                if generated is not None:
                    answer = generated.tolist()
                out += answer
                before.update(packed(answer))
                done = end
        except ValueError:  # no further answer
            return out + tokens[done:]
