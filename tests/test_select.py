import numpy as np

from anchor import select, traces


def trace(answers, ts=None, gold="5", conf=0.9, natural=None, truncated=False, pid="p", hes=None):
    ts = ts or [100 * (i + 1) for i in range(len(answers))]
    probes = [{"t": t, "ans": a, "logp": float(np.log(conf if not isinstance(conf, list) else conf[i])),
               "n_hes": (hes[i] if hes else i)} for i, (t, a) in enumerate(zip(ts, answers))]
    return {"id": pid, "dataset": "toy", "level": 5, "sample": 0, "gold": gold,
            "natural_answer": natural, "truncated": truncated, "probes": probes}


def build(*rs):
    return traces.build([("toy", r) for r in rs])


def test_switches_ignore_empty_probes():
    ts = build(trace(["1", None, "1", "2", "2", "1"]))
    assert select.switches(ts)[0] == 2


def test_vote_count_beats_final_when_model_wanders_away():
    ts = build(trace(["5", "5", "5", "7"]))
    assert not select.correct(ts, select.final(ts))[0]
    assert select.correct(ts, select.vote_count(ts))[0]


def test_vote_time_weights_by_tokens_held():
    # "5" held for 100 tokens, "7" for 900 tokens -> time vote picks 7 although 5 is more frequent
    ts = build(trace(["5", "5", "5", "7"], ts=[30, 60, 100, 1000]))
    assert not select.correct(ts, select.vote_time(ts))[0]
    assert select.correct(ts, select.vote_count(ts))[0]


def test_ties_break_toward_latest_class():
    ts = build(trace(["7", "5"]))
    assert select.vote_count(ts)[0] == 1


def test_vote_conf_uses_probe_probability():
    ts = build(trace(["5", "7", "7"], conf=[0.99, 0.2, 0.2]))
    assert select.correct(ts, select.vote_conf(ts))[0]


def test_longest_run_in_tokens():
    ts = build(trace(["5", "5", "7", "5"], ts=[100, 600, 700, 800]))
    assert select.correct(ts, select.longest_run(ts))[0]  # 5 held 0..600


def test_gated_only_switches_on_churny_traces():
    a = trace(["5", "5", "7"], pid="a")              # 1 switch
    b = trace(["5", "5", "5", "8", "9", "8", "9"], pid="b")  # 4 switches
    ts = build(a, b)
    sw = select.switches(ts)
    g = select.gated(ts, select.final(ts), select.vote_count(ts), sw, c=3)
    ok = select.correct(ts, g)
    assert not ok[0] and ok[1]


def test_hesitation_rate():
    ts = build(trace(["5", "5"], ts=[500, 1000], hes=[3, 10]))
    assert select.hesitation_rate(ts)[0] == 10.0


def test_monitor_switches_match_offline():
    from anchor.monitor import TrajectoryMonitor
    answers = ["1", None, "1", "2", "2", "1"]
    mon = TrajectoryMonitor()
    for i, a in enumerate(answers):
        mon.update(a, 128 * (i + 1))
    assert mon.switches == select.switches(build(trace(answers)))[0] == 2
    assert mon.final_answer == "1" and mon.distinct_answers == 2 and mon.length == 768
    assert mon.risk(length_threshold=500) and not mon.risk(length_threshold=10_000, switch_threshold=3)
