"""How many of a drafter's guesses a pass should check. No torch: the host's side only.

times = Times({K: ms})                      of the calibration; .step(K) is what a step of K tokens takes now, .learn(K, ms) what one took
stop = Stop()
n = stop.length(room)                       how many to ask the drafter for
n = stop.cut(drafter.confidence, cost, disk) how many of them to check; cost(k): ms of a step that checks k, without the disk;
                                            disk[k]: ms that the Engram rows of guess k take, if it is known
stop.learn(kept, ms)                        tokens the pass gave, and all of its time, with the draft and the host's

They only choose what a pass checks. The answer is the model's own whatever they say."""

SHORT, LONG = 5, 8      # guesses of a draft. Two lengths, as each has a recorded graph of its own


class Times:
    """What a step of K tokens takes: the calibration's times, moved by a level and a slope that the answer's own steps teach.

    An average for each K is not enough: one more token costs 2 ms and a step may be 50 ms late, so after a single late one its K
    is never tried again, and the differences between the averages are chance. Here every step teaches all K, and a late one counts
    only as far as OFF. In a run at 210,000 tokens averages took 5 of 8 guesses away from the second step on.

    The rest of a K, beside that line, is an average of its own with FEW steps that showed none. On Colab 6 tokens take 47 ms and 5
    take 26, where the calibration says 23 and 22, and no line has such an edge."""
    OFF, KEEP, MIDDLE, FEW = 0.4, 0.98, 4, 2.0
    FIRM = 40               # what the calibration's slope is worth, in squared tokens: steps differ by 5 ms, its slope is right to 0.8

    def __init__(self, calibrated):
        out, least = {}, float("inf")
        for k in sorted(calibrated, reverse=True):      # steps are late and never early: a larger K that was faster is right
            out[k] = least = min(least, calibrated[k])
        self.shape, self.n, self.x, self.xx, self.r, self.xr = out, 2.0, 0.0, 0.0, 0.0, 0.0
        self.rest = {k: (0.0, 0.0) for k in out}        # {K: (steps, sum of what they took beside the line)}

    def line(self, k):
        x, xx = k - self.MIDDLE, self.xx + self.FIRM
        det = self.n*xx - self.x*self.x
        return self.shape[k] + ((self.r*xx - self.x*self.xr) + x*(self.n*self.xr - self.x*self.r))/det

    def step(self, k):
        count, rest = self.rest[k]
        return self.line(k) + rest/(count + self.FEW)

    def learn(self, k, ms):
        said, x, keep = self.step(k), k - self.MIDDLE, self.KEEP
        if said > 0:
            ms = min(max(ms, (1 - self.OFF)*said), (1 + self.OFF)*said)
        r = ms - self.shape[k]
        self.n, self.x, self.xx = keep*self.n + 1, keep*self.x + x, keep*self.xx + x*x
        self.r, self.xr = keep*self.r + r, keep*self.xr + x*r
        count, rest = self.rest[k]
        self.rest[k] = keep*count + 1, keep*rest + ms - self.line(k)


class Stop:
    """Checks a guess if the tokens it is expected to give are worth more than the time it takes, at the rate of the passes so far.

    The drafter's confidence in a guess is its chance if all before it are right. Measured over 6 answers it is right as often
    as it says, within some hundredths, so it is taken as it is."""

    def __init__(self, share=0.05):
        self.share, self.tokens, self.ms, self.long = share, 0.0, 0.0, False

    def length(self, room=LONG):
        """LONG while drafts are kept to their end."""
        return max(0, min(LONG if self.long else SHORT, room))

    def cut(self, sure, cost, disk=(), more=0.0):
        """The first of the best: so many of the guesses to check. The rows of a right guess have to be read in any case, now or
        in the next pass, so only those of a wrong one are a loss. more: ms of a pass beside its step, for the draft and the host."""
        chance, lost, tokens, all_ = 1.0, 0.0, [1.0], [cost(0)]
        for k, p in enumerate(sure):
            chance *= min(max(p, 0.0), 1.0)
            tokens.append(tokens[-1] + chance)
            lost += (1 - chance)*disk[k] if k < len(disk) else 0.0
            all_.append(cost(k + 1) + lost)
        if not self.ms > 0:     # no pass yet: the best this one can do, and not what the first one happens to give
            self.tokens, self.ms = max(((t, ms + more) for t, ms in zip(tokens, all_)), key=lambda x: x[0]/max(x[1], 1e-9))
        rate = self.tokens/max(self.ms, 1e-9)
        best = max(range(len(tokens)), key=lambda k: tokens[k] - rate*all_[k])
        if len(sure) >= SHORT:
            self.long = best == len(sure) or best >= SHORT
        return best

    def learn(self, kept, ms):
        self.tokens += self.share*(kept - self.tokens) if self.ms else kept
        self.ms += self.share*(ms - self.ms) if self.ms else ms
