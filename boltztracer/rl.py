"""boltztracer.rl — reinforcement-learning rollouts as traces.

OpenTelemetry's GenAI conventions name a model call; nothing names an RL
rollout. These are the names used here, alongside the GenAI ones:

    rl.pool.id              the pool the sandbox belongs to
    rl.env.index            the sandbox (environment) in the pool, from 0
    rl.episode              the sandbox's episode, from 1
    rl.step                 the step in the episode, from 1
    rl.reward               what the step earned
    rl.return               the return so far
    rl.terminated           the environment ended the episode (Gymnasium)
    rl.truncated            something else cut it short
    rl.truncation.reason    why: reset, timeout, pool ended, max steps …
    rl.episode.return       the episode's return       (on the rollout span)
    rl.episode.length       its number of steps        (on the rollout span)

A rollout is a trace: its root span has kind ``rollout``, each step is a child
span of kind ``step``, and the model calls made while a step is open nest
under that step.

Tag the work you do for a sandbox, and every span inside says which one it
was — boltztracer's own, or the official OpenTelemetry SDK's through
:class:`SpanProcessor`::

    from boltztracer import rl

    with rl.sandbox(pool.pool_id, i):
        reply = client.chat.completions.create(...)   # carries rl.pool.id, rl.env.index

BoltzLabs Desktop receives these at http://127.0.0.1:7788/v1/traces (with its
local token in X-Boltz-Token) and puts each model call on the sandbox's next
step. To trace a whole rollout yourself, outside the app::

    with rl.rollout(pool="rp-1", env=i, episode=1, task=obs) as ro:
        with ro.step(action) as st:
            obs, reward, done, info = ...
            st.result(obs, reward, terminated=done, info=info)
"""

import contextlib

from . import _core

__all__ = ["sandbox", "rollout", "Rollout", "Step", "SpanProcessor", "attributes"]


def attributes():
    """The rl.* attributes of the sandbox tagged around this point, or ``{}``."""
    return dict(_core._attrs.get() or {})


@contextlib.contextmanager
def sandbox(pool, env, **extra):
    """Everything traced inside names this sandbox: ``rl.pool.id`` and
    ``rl.env.index`` (and any ``extra`` rl.* attributes) on every span."""
    stamped = {**attributes(), "rl.pool.id": str(pool), "rl.env.index": int(env)}
    for k, v in extra.items():
        stamped[k if k.startswith("rl.") else "rl." + k] = v
    token = _core._attrs.set(stamped)
    try:
        yield stamped
    finally:
        _core._attrs.reset(token)


try:  # the SDK's own base class when it is installed, so new hooks are inherited
    from opentelemetry.sdk.trace import SpanProcessor as _Base
except Exception:  # boltztracer itself depends on nothing
    _Base = object


class SpanProcessor(_Base):
    """Stamps the tagged sandbox onto spans of the official OpenTelemetry SDK.

        provider.add_span_processor(rl.SpanProcessor())

    Put it before the exporting processor. With the SDK installed it is one of
    the SDK's own span processors; without it, importing this costs nothing.
    """

    def on_start(self, span, parent_context=None):
        for k, v in attributes().items():
            span.set_attribute(k, v)

    def _on_ending(self, span):
        pass

    def on_end(self, span):
        pass

    def shutdown(self):
        pass

    def force_flush(self, timeout_millis=30000):
        return True


class Step:
    """One step of a rollout. Model calls made while it is open nest under it."""

    def __init__(self, rollout, t, action):
        self._rollout = rollout
        self.t = t
        self._span = _core.step(f"step {t}", kind="step", input=action, **{"rl.step": t})
        self._ctx = None

    def result(self, observation=None, reward=0.0, terminated=False, truncated=False, info=None, reason=None):
        """What came back: the observation, the reward and how the step ended."""
        reward = float(reward)
        ro = self._rollout
        ro.ret += reward
        ro.length = self.t
        out = {"observation": observation, "reward": reward, "terminated": bool(terminated), "truncated": bool(truncated)}
        if info is not None:
            out["info"] = info
        meta = {"rl.reward": reward, "rl.return": ro.ret, "rl.terminated": bool(terminated), "rl.truncated": bool(truncated)}
        if reason:
            meta["rl.truncation.reason"] = reason
        self._span.set(output=out, **meta)
        if terminated or truncated:
            ro.end(terminated=terminated, truncated=truncated, reason=reason)
        return self

    def __enter__(self):
        self._ctx = self._span.__enter__()
        return self

    def __exit__(self, *exc):
        return self._span.__exit__(*exc)


class Rollout:
    """One episode of one sandbox, as a trace."""

    def __init__(self, pool, env, episode, task=None, name=None):
        self.pool, self.env, self.episode = str(pool), int(env), int(episode)
        self.ret, self.length = 0.0, 0
        self.outcome = None
        self._t = 0
        self._sandbox = sandbox(pool, env, **{"rl.episode": self.episode})
        self._sandbox.__enter__()
        cfg = _core._config()
        labels = _core._labels(
            project=cfg.project, name=name or f"rollout {episode} · sandbox {env}",
            task=cfg.labels.get("task"), model=cfg.labels.get("model"), attempt=self.episode, tags=["rl"],
        )
        self._span = _core._root(cfg, labels["name"], labels, task, kind="rollout") if cfg.enabled else _core._NOOP
        self._ctx = None

    def step(self, action=None):
        """Open the next step, with the action sent."""
        self._t += 1
        return Step(self, self._t, action)

    def end(self, terminated=False, truncated=False, reason=None):
        """End the episode; a step that terminates or truncates calls this."""
        if self.outcome is not None:
            return
        self.outcome = "terminated" if terminated else "truncated"
        meta = {"rl.episode.return": self.ret, "rl.episode.length": self.length,
                "rl.terminated": bool(terminated), "rl.truncated": not terminated}
        if not terminated:
            meta["rl.truncation.reason"] = reason or ("reset" if not truncated else "truncated")
        self._span.set(output={"return": self.ret, "length": self.length, **{k[3:]: v for k, v in meta.items()}}, **meta)

    def __enter__(self):
        self._ctx = self._span.__enter__()
        return self

    def __exit__(self, exc_type, exc, tb):
        if self.outcome is None:
            self.end(truncated=True, reason="ended" if exc_type is None else "error")
        try:
            return self._span.__exit__(exc_type, exc, tb)
        finally:
            self._sandbox.__exit__(exc_type, exc, tb)


def rollout(pool, env, episode=1, task=None, name=None):
    """Trace one episode of one sandbox: ``with rl.rollout(...) as ro:``."""
    return Rollout(pool, env, episode, task=task, name=name)
