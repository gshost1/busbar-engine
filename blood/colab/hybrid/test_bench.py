import json
from types import SimpleNamespace

import pytest
import torch

from blood.colab.hybrid import bench, drafter, generate as gen
from blood.colab.hybrid.test_generate import PROMPT, drafters, greedy
from blood.colab.hybrid.test_drafter import Stand, checkpoint, weights


@pytest.mark.parametrize("kind,passes", [("right", 5), ("wrong", 19)])
def test_forced_acceptance(kind, passes):
    model = Stand(checkpoint()[1])
    state = model.state()
    forced = [(t+1) % 128 for t in greedy(model, PROMPT, 20)]
    logits, view = model.prefill(state, PROMPT)
    d = drafters(forced, len(PROMPT))[kind]
    d.observe(view, len(PROMPT))
    original = gen.checked
    row, out = bench.measure(model, state, d, "3", gen.best(logits)[0][0], len(forced), forced)
    assert gen.checked is original and out == forced
    assert row["passes"] == passes and row["tokens_a_pass"] == 19/passes
    assert state.length == d.length == len(PROMPT)+19
    assert row["decoded"] == 19
    assert row["tok_s"] == 19/row["seconds"]


def test_real_drafter_one_load_and_reset(tmp_path, monkeypatch):
    model = Stand(checkpoint()[1])
    expected = greedy(model, PROMPT, 18)
    d = drafter.Drafter(weights("r3"), model, "cpu")
    calls = []

    def load(opts, report, stack, room):
        calls.append((opts.holder, opts.drafter_holder, opts.hot_set))
        return model, SimpleNamespace(rank=[[0, 1]], meta={"H": 1}), d, lambda: None, model.state

    def restore(kept, state):
        assert d.length >= 0 and state.length == 0
        state.far = 0
        return model.prefill(state, PROMPT)

    monkeypatch.setattr(gen, "load", load)
    monkeypatch.setattr(gen, "restore", restore)
    monkeypatch.setenv("HFJOB_HOLDER", "main")
    monkeypatch.setenv("HFJOB_DRAFTER", "draft")
    monkeypatch.setenv("HFJOB_REPORT", str(tmp_path/"report.json"))
    monkeypatch.setenv("HFJOB_STATE", str(tmp_path/"state.pt"))
    torch.save(dict(format=gen.STATE, ids=torch.tensor(PROMPT), digest=gen.digest(PROMPT),
                    logits=torch.zeros(128), made={}), tmp_path/"state.pt")
    forced = [7]*18
    (tmp_path/"answer.json").write_text(json.dumps(dict(token_ids=forced)))
    bench.main(["--hot-set", "fixed", "--force", str(tmp_path/"answer.json"), "--rules", "2", "auto:3",
                "--free", "2", "--max-tokens", "18", "--record"])
    report = json.loads((tmp_path/"report.json").read_text())
    assert calls == [("main", "draft", "fixed")]
    assert report["token_ids"] == expected
    assert [r["rule"] for r in report["results"]] == ["2", "auto:3", "auto:3", "2"]*3
    for row in report["results"]:
        assert report["answers"][row["token_ids_sha256"]] == (forced if row["case"] == "forced_1" else expected)
    assert report["total"]["decoded"] == 17*12
    assert report["by_mode"]["free"]["2"]["cases"] == 2


def test_weighted_rate():
    assert bench.totals([dict(decoded=9, seconds=1, tok_s=9), dict(decoded=6, seconds=2, tok_s=3)]) == dict(
        cases=2, decoded=15, seconds=3, tok_s=5, min_tok_s=3, max_tok_s=9)


def test_long_state_does_not_use_needle(tmp_path, monkeypatch):
    monkeypatch.setenv("HFJOB_ROOT", str(tmp_path))
    state = tmp_path/"long.pt"
    state.touch()
    monkeypatch.setenv("HFJOB_STATE", str(state))
    with pytest.raises(ValueError, match="long_210000"):
        bench.long_state()
    (tmp_path/"032.json").write_text(json.dumps(dict(arguments=dict(proof="long_210000"),
                                                  state_saved=str(state), prompt_ids_sha256="digest")))
    assert bench.long_state() == (str(state), "digest")


def test_follow_resets_with_tied_prior():
    import numpy as np
    from blood.colab.hybrid import hotset as hs, test_hotset as t
    cold = t.mb.Cold(2)
    try:
        layout = t.full(cold)
        prior = np.full((t.LAYERS, t.E), 0.25)
        f = hs.Follower(layout, spares=t.SPARES, prior=prior, **t.STEP)
        with t.Moe(layout, cold, follow=f, overflow=4, copy_ns=0, trace=True) as moe:
            starts, outputs = [], []
            for _ in range(2):
                starts.append(bench.membership(f))
                assert (f.state.rate == prior).all()
                assert (f.state.vram[:, :t.H] >= 0).all()
                outputs.append(t.bits(t.step(moe, 80+i) for i in range(15)))
                f._idle()
                assert (f.state.vram[:, :t.H] < 0).any()
            assert starts[0] == starts[1]
            assert torch.equal(*outputs)
        t.whole(layout, cold)
    finally:
        cold.release()


@pytest.mark.parametrize("moving", [True, False])
def test_same_start_and_decoded_tokens(moving):
    from blood.colab.hybrid import hotset as hs, test_hotset as t
    cold = t.mb.Cold(2)
    try:
        layout = t.full(cold)
        follow = hs.Follower(layout, spares=t.SPARES, **t.STEP) if moving else None
        with t.Moe(layout, cold, follow=follow, overflow=4, copy_ns=0, trace=True) as moe:
            expected = bench.membership(follow) if moving else None
            model = Stand(checkpoint()[1])
            model.moe = moe
            original = model.step

            def routed(state, ids):
                t.step(moe, state.length, len(ids))
                return original(state, ids)

            model.step = routed
            answers = []
            for _ in range(2):
                state = model.state()
                logits, _ = model.prefill(state, PROMPT)
                row, out = bench.measure(model, state, None, "0", gen.best(logits)[0][0], 13, expected_hot=expected)
                answers.append(out)
                assert row["hot_sha256"] == expected
                assert row["gpu_waits_for_cpu_ms"] == 0
                assert row["hot_set_counts"]["uses"] == 12 * t.LAYERS * 6
                assert row["hot_set_counts"]["hot_uses"] > 0
            assert answers[0] == answers[1]
    finally:
        cold.release()
