import random

from blood.colab.hybrid.propose import LONG, SHORT, Stop, Times


def test_a_draft_stops_where_a_guess_is_not_worth_its_time():
    s = Stop()
    s.learn(3, 60)          # 0.05 tokens a ms: a guess of 5 ms has to give 0.25
    cost = lambda k: 25 + 5*k
    assert s.cut([0.9]*8, cost) == 8                            # 0.43 at the last one
    assert s.cut([0.9, 0.2, 1.0, 1.0], cost) == 1 + 0           # 0.18 each, never enough
    assert s.cut([0.9, 0.24, 1.0, 1.0, 1.0, 1.0], cost) == 1
    assert s.cut([0.9, 0.3, 1.0], cost) == 3                    # 0.27
    assert s.cut([0.2]*5, cost) == 0 and s.cut([], cost) == 0
    # A dear guess is taken for the sure ones behind it, and not without them.
    dear = lambda k: 25 + 5*k + (12 if k >= 1 else 0)
    assert s.cut([0.8], dear) == 0 and s.cut([0.8, 1.0, 1.0], dear) == 3


def test_only_the_rows_of_wrong_guesses_are_lost():
    s = Stop()
    s.learn(3, 60)
    cost = lambda k: 25 + 5*k
    assert s.cut([1.0, 1.0], cost, [100, 100]) == 2             # needed in the next pass if not in this one
    assert s.cut([0.6], cost) == 1 and s.cut([0.6], cost, [16]) == 1 and s.cut([0.6], cost, [18]) == 0     # 0.6 = 0.05*(5 + 0.4*17.5)
    assert s.cut([0.99, 0.99], cost, [0]) == 2


def test_the_first_pass_has_no_rate_to_go_by():
    s, cost = Stop(), lambda k: 25 + 5*k
    n, sure = s.cut([0.9, 0.5, 0.1], cost), [1, 1.9, 2.35, 2.395]
    assert n == max(range(4), key=lambda k: sure[k]/cost(k))


def test_drafts_are_long_while_they_are_kept():
    s = Stop()
    s.learn(3, 60)
    cost = lambda k: 25 + 4*k
    assert s.length() == SHORT and s.length(2) == 2 and s.length(-1) == 0
    s.cut([0.99]*SHORT, cost)
    assert s.length() == LONG
    s.cut([0.99]*LONG, cost)
    assert s.length() == LONG
    s.cut([0.99]*2 + [0.01]*6, cost)
    assert s.length() == SHORT
    s.cut([0.99]*2, cost)               # cut by the room and not by its chances: says nothing
    assert s.length() == SHORT


def test_the_rate_follows_the_passes():
    s = Stop(share=0.5)
    s.learn(2, 40)
    s.learn(4, 40)
    assert (s.tokens, s.ms) == (3, 40)


STEPS = {1: 12.8, 2: 15.8, 3: 17.8, 4: 19.7, 5: 21.2, 6: 22.8, 7: 27.4, 8: 31.2, 9: 32.1}


def test_a_late_step_does_not_take_its_length_away():
    """The second step of a run at 210,000 tokens took 71 ms, and five guesses were never checked again."""
    times, sure = Times(STEPS), [0.9]*SHORT
    times.learn(5, 21.2)
    times.learn(6, 71.3)
    for k in range(1, 9):
        assert 0 <= times.step(k + 1) - times.step(k) < 7
    assert Stop().cut(sure, lambda k: times.step(k + 1), more=6.0) == SHORT


def test_the_times_follow_the_steps():
    r, times = random.Random(3), Times(STEPS)
    real = lambda k: STEPS[k] + 4 + 1.5*(k - 1)
    for _ in range(400):
        k = r.choice([1, 2, 3, 4, 5, 6])
        times.learn(k, real(k)*r.uniform(0.9, 1.1))
    assert all(abs(times.step(k) - real(k)) < 0.1*real(k) for k in STEPS)


def test_a_length_that_was_calibrated_late_is_no_slower_than_a_longer_one():
    times = Times({1: 13.0, 2: 40.0, 3: 18.0})
    assert [times.step(k) for k in (1, 2, 3)] == [13.0, 18.0, 18.0]


def test_times_without_a_calibration():
    times = Times({k: 0.0 for k in STEPS})
    for _ in range(50):
        times.learn(3, 20.0)
    assert 15 < times.step(3) < 22


def test_an_unlucky_first_pass_does_not_set_the_rate():
    stop, cost = Stop(), lambda k: STEPS[k + 1]
    unsure = [0.6, 0.6, 0.6, 0.6, 0.6]
    n = stop.cut(unsure, cost, more=6.0)
    stop.learn(1, 26.0)
    assert n >= 2 and abs(stop.cut(unsure, cost, more=6.0) - n) <= 1


def test_an_edge_between_two_lengths():
    """Measured on Colab: from 6 tokens on a step takes twice as long as the calibration says. Known after a few, and one late step is no edge."""
    said, live = {k: 12.0 + 2*k for k in range(1, 10)}, lambda k: 14.0 + 2*k if k < 6 else 47.0
    times = Times(said)
    for k in [3, 6, 4, 6, 5, 6, 3, 6, 4, 6]*2:
        times.learn(k, live(k))
    assert times.step(6) > 40 and times.step(6) - times.step(5) > 12 and all(abs(times.step(k) - live(k)) < 0.35*live(k) for k in (3, 4, 5))
    late = Times(said)
    for k in (4, 5, 4, 5, 4):
        late.learn(k, said[k])
    late.learn(6, 80.0)
    assert late.step(6) < said[6] + 6
