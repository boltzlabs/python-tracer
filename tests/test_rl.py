"""boltztracer.rl: rollouts as traces, in the rl.* conventions."""

import json

import boltztracer as bt
from boltztracer import rl
from boltztracer.otel import from_otlp, to_otlp


def test_sandbox_stamps_every_span_inside_it(out):
    t = out()
    with bt.trace(task="grpo"):
        with rl.sandbox("rp-1", 2):
            with bt.llm(model="m", input=[{"role": "user", "content": "hi"}]) as s:
                s.set(output="hello")
        with bt.step("outside"):
            pass
    inside, outside = t.one("chat m"), t.one("outside")
    assert inside["meta"]["rl.pool.id"] == "rp-1" and inside["meta"]["rl.env.index"] == 2
    assert "rl.pool.id" not in (outside.get("meta") or {})
    assert rl.attributes() == {}


def test_rollout_traces_an_episode(out):
    t = out()
    with rl.rollout("rp-1", 0, episode=3, task={"question": "2+2"}) as ro:
        with ro.step({"answer": 4}) as st:
            with bt.llm(model="m", input=[{"role": "user", "content": "2+2?"}]) as call:
                call.set(output={"content": '{"answer": 4}', "reasoning": "two and two"})
            st.result({"answered": 4}, 1.0, terminated=True, info={"kind": "answer"})
    root = t.one("rollout 3 · sandbox 0")
    step = t.one("step 1")
    call = t.one("chat m")
    assert root["kind"] == "rollout" and root["parent_id"] is None
    assert root["meta"]["rl.episode.return"] == 1.0 and root["meta"]["rl.episode.length"] == 1
    assert root["meta"]["rl.terminated"] is True and root["meta"]["rl.truncated"] is False
    assert root["input"] == {"question": "2+2"} and root["trace"]["attempt"] == 3
    assert step["kind"] == "step" and step["parent_id"] == root["span_id"]
    assert step["meta"]["rl.reward"] == 1.0 and step["meta"]["rl.return"] == 1.0 and step["meta"]["rl.step"] == 1
    assert step["output"]["terminated"] is True and step["input"] == {"answer": 4}
    assert call["parent_id"] == step["span_id"]
    assert call["meta"]["rl.pool.id"] == "rp-1" and call["meta"]["rl.env.index"] == 0 and call["meta"]["rl.episode"] == 3


def test_an_unfinished_rollout_is_truncated(out):
    t = out()
    with rl.rollout("rp-1", 1) as ro:
        with ro.step("left") as st:
            st.result("wall", -0.1)
    root = t.one("rollout 1 · sandbox 1")
    assert root["meta"]["rl.truncated"] is True and root["meta"]["rl.terminated"] is False
    assert root["meta"]["rl.truncation.reason"] == "ended" and root["meta"]["rl.episode.return"] == -0.1


def test_otlp_uses_the_convention_names_and_round_trips(out):
    t = out()
    with rl.rollout("rp-9", 4) as ro:
        with ro.step({"tool": "python", "code": "print(1)"}) as st:
            with bt.llm(model="m", input=[{"role": "user", "content": "go"}]) as call:
                call.set(output={"content": "ok", "tool_calls": [{"id": "c1", "type": "function",
                                                                  "function": {"name": "run", "arguments": '{"code": "print(1)"}'}}]})
            st.result("1", 0.5, terminated=True)
    payload = to_otlp(t.ended())
    spans = payload["resourceSpans"][0]["scopeSpans"][0]["spans"]
    attrs = {s["name"]: {a["key"]: a["value"] for a in s["attributes"]} for s in spans}
    llm = attrs["chat m"]
    assert llm["rl.pool.id"] == {"stringValue": "rp-9"} and llm["rl.env.index"] == {"intValue": "4"}
    assert not any(k.startswith("boltz.meta.rl.") for k in llm)
    msgs_in = json.loads(llm["gen_ai.input.messages"]["stringValue"])
    msgs_out = json.loads(llm["gen_ai.output.messages"]["stringValue"])
    assert msgs_in == [{"role": "user", "parts": [{"type": "text", "content": "go"}]}]
    assert [p["type"] for p in msgs_out[0]["parts"]] == ["text", "tool_call"]
    assert msgs_out[0]["parts"][1]["arguments"] == {"code": "print(1)"}
    assert attrs["step 1"]["rl.reward"] == {"doubleValue": 0.5}
    back = from_otlp(payload)
    (records,) = back.values()
    step = next(r for r in records if r["name"] == "step 1")
    assert step["meta"]["rl.reward"] == 0.5 and step["meta"]["rl.pool.id"] == "rp-9"


def test_span_processor_stamps_opentelemetry_spans():
    class FakeSpan:
        def __init__(self):
            self.attributes = {}

        def set_attribute(self, k, v):
            self.attributes[k] = v

    proc = rl.SpanProcessor()
    outside = FakeSpan()
    proc.on_start(outside)
    with rl.sandbox("rp-2", 5):
        inside = FakeSpan()
        proc.on_start(inside, parent_context=None)
    assert outside.attributes == {}
    assert inside.attributes == {"rl.pool.id": "rp-2", "rl.env.index": 5}
    assert proc.force_flush() is True
