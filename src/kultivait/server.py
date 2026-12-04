"""OpenAI-compatible proxy: weigh locally, route deliberately, tally everything."""

import hashlib
import itertools
import json
import logging
import os
import time
import uuid
from typing import Any, Callable

import httpx
import numpy as np
from dotenv import load_dotenv
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse

load_dotenv()
logger = logging.getLogger(__name__)

from kultivait.backends import Backend, Completion, anthropic_messages_to_openai
from kultivait.effort import resolve_effort
from kultivait.escalations import EscalationStore
from kultivait.gates import Gate
from kultivait.ledger import Ledger
from kultivait.preprocessor import (
    MARK_FAIL,
    MARK_OK,
    MARK_SKIPPED,
    MARK_TIMEOUT,
    run as run_preprocessor,
)
from kultivait.credentials import probe_candidate_targets
from kultivait import egress
from kultivait.distill.shadow import DistillSeat, shadow_after_response
from kultivait.router import Decision, Router
from kultivait.tollbooth import (
    RouteOption,
    TollTicket,
    TollboothQueue,
    build_route_menu,
    resolve_auto_policy,
)


def _text_of(content) -> str:
    """Message content may be a string or a list of content blocks/parts."""
    if isinstance(content, str):
        return content
    return " ".join(
        block.get("text", "") for block in content if isinstance(block, dict)
    )


def _estimate_payload_tokens(messages: list[dict], tools: "list[dict] | None") -> int:
    """Length-rule estimate (ADR 0024): chars//4 over the FULL payload —
    tools + system + messages. Tool schemas count; the prefill physics
    prefills them too."""
    n = sum(len(json.dumps(m)) for m in messages)
    n += sum(len(json.dumps(t)) for t in tools or [])
    return n // 4


def _client_max_tokens(value) -> "int | None":
    """A token limit a backend can act on. Both endpoints take one — the
    Claude-style endpoint requires it — and only a positive integer is one."""
    return value if isinstance(value, int) and not isinstance(value, bool) and value > 0 else None


class RequestRefused(Exception):
    """A request the current setup cannot serve as it stands. The message
    says why, and the way forward."""


def _why_no_frontier(withheld_from: "tuple[str, str] | None", repo_hash: str) -> str:
    """The sentence of a refusal that says why the cloud was not an option."""
    if withheld_from is None:
        return "No frontier tier is configured to take it: shorten the request, or give the local model a larger window (num_ctx)."
    frontier, decision = withheld_from
    if decision == "ask_local":
        return f"Sending it to {frontier} needs your approval first: run 'kultivait egress allow --answer', then retry."
    if decision == "blocked_policy":
        return (f"Cloud egress is blocked for this repository, so {frontier} is out of reach: "
                f"'kultivait egress allow --repo {repo_hash}' lifts that.")
    return (f"It carries what looks like a secret, so {frontier} is out of reach: "
            "remove the secret, or shorten the request.")


def _normalize(messages: list[dict]) -> list[dict]:
    """Flatten content blocks/parts to plain strings: backends (ollama, CLIs)
    understand neither Anthropic blocks nor OpenAI content parts.
    Tool plumbing (assistant tool_calls, tool results) is preserved, in
    either dialect: Claude-style tool_use and tool_result blocks become the
    same tool_calls and tool rows the chat-completions endpoint passes
    through, so a model sees what its tools returned."""
    out = []
    for m in anthropic_messages_to_openai(messages):
        norm = {"role": m.get("role", "user"), "content": _text_of(m.get("content") or "")}
        if m.get("tool_calls"):
            norm["tool_calls"] = m["tool_calls"]
        if m.get("tool_call_id"):
            norm["tool_call_id"] = m["tool_call_id"]
        out.append(norm)
    return out


def _conversation_fingerprint(messages: list[dict]) -> str:
    """Hash of system prompt + first user message to group requests in a conversation."""
    system_text = ""
    first_user_text = ""
    for m in messages:
        role = m.get("role")
        if role == "system" and not system_text:
            system_text = _text_of(m.get("content", ""))
        elif role == "user" and not first_user_text:
            first_user_text = _text_of(m.get("content", ""))
    raw = f"{system_text}\n---\n{first_user_text}".encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:16]


def _apply_rewrite(messages: list[dict], rewrite: str) -> list[dict]:
    """Replace the last user message content with the rewritten prompt."""
    last_user_idx = None
    for i, m in enumerate(messages):
        if m.get("role") == "user":
            last_user_idx = i
    out = []
    for i, m in enumerate(messages):
        if i == last_user_idx:
            out.append({**m, "content": rewrite})
        else:
            out.append(dict(m))
    return out


def _default_preprocess_generate_for(
    chat_base_url: str = "http://localhost:11434",
    model: str | None = None,
    num_ctx: int = 32768,
    timeout_s: float = 600.0,
):
    import re

    def generate(target_model: str, prompt: str) -> tuple[str, float]:
        actual_model = target_model or model or "qwen3.5:4b"
        # G2 (#96): the train/serve framing fix — serving frames requests in
        # the TRAINED chat shape (system contract + user query), matching the
        # distillation corpus pairs byte-for-byte. Gen-1's single-blob framing
        # produced 0% parse through serving; this is the fix at the serve end.
        from kultivait.preprocessor import PREPROCESSOR_PROMPT
        messages = [
            {"role": "system", "content": PREPROCESSOR_PROMPT},
            {"role": "user", "content": prompt},
        ]
        t0 = time.monotonic()
        payload = {
            "model": actual_model,
            "messages": messages,
            "stream": False,
            "options": {"num_ctx": num_ctx, "temperature": 0.2, "num_predict": 1000},  # G3: 700 truncated contract JSON
        }
        if actual_model.startswith("qwen3"):
            payload["think"] = False
        # the call gives up on its own at the deadline: run_preprocessor has
        # stopped waiting by then, and a worker left blocked would outlive
        # the request by the rest of a ten-minute timeout
        r = httpx.post(f"{chat_base_url}/api/chat", json=payload,
                       timeout=httpx.Timeout(timeout_s, connect=5.0))
        r.raise_for_status()
        text = r.json()["message"]["content"]
        clean_text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
        clean_text = re.sub(r"<\|.*?\|>", "", clean_text).strip()  # G3: strip leaked special tokens (<|im_end|> etc.)
        return clean_text, time.monotonic() - t0

    return generate


def create_app_factory() -> FastAPI:
    """What `kultivait dashboard` starts when nothing is serving: the same
    app `kultivait serve` builds, from the same config."""
    from kultivait.cli import build_serve_app

    return build_serve_app()[0]


def create_app(
    router: Router,
    embed: Callable[[str], np.ndarray],
    backends: dict[str, Backend],
    ledger: Ledger,
    gate: Gate,
    escalations: EscalationStore,
    preprocess_generate: Callable[[str, str], Any] | None = None,
    preprocess_timeout_s: float = 15.0,
    effort_overrides: dict | None = None,
    tollbooth: TollboothQueue | None = None,
    toll_timeout_s: float = 60.0,
    toll_enabled: bool = True,
    distill_seat: "DistillSeat | None" = None,
    length_rule_max_tokens: int = 8192,
) -> FastAPI:
    if preprocess_generate is None:
        preprocess_generate = _default_preprocess_generate_for(timeout_s=preprocess_timeout_s)
    if distill_seat is None:
        distill_seat = DistillSeat("qwen3.5:4b", "", "off")

    if tollbooth is None:
        tollbooth = TollboothQueue(
            default_timeout_s=toll_timeout_s,
            enabled=toll_enabled,
            escalations=escalations,
            ledger=ledger,
        )

    app = FastAPI(title="kultivait")

    # ADR 0025 route-outcome substrate: the per-install salt and the salted
    # repo hash for this serve's working tree, resolved once at boot —
    # raw paths never reach the ledger or any export
    from kultivait import privacy as _privacy
    from kultivait.cli import CONFIG_PATH as _CONFIG_PATH

    _install_salt = _privacy.ensure_install_salt(_CONFIG_PATH)
    _repo_hash = _privacy.repo_hash_for(os.getcwd(), _install_salt)

    def _record(
        tier: str, completion: Completion, first_token_ms: "int | None" = None, **decision_meta
    ) -> None:
        backend = backends.get(tier)
        cache_price_in = float(getattr(backend, "price_in", 0.0) or 0.0)
        # Metered cash: API backend reports real metered spend; CLI/local is 0.0
        # Notional value: value at target's own pricing
        is_api = bool(backend and not backend.local and getattr(backend, "supports_tools", False))
        if is_api:
            metered_cash = completion.cost_usd
            notional = completion.cost_usd
        elif completion.local:
            metered_cash = 0.0
            notional = 0.0
        else:  # CLI backend
            metered_cash = 0.0
            notional = completion.cost_usd

        # ADR 0020: local-compute energy estimate + table tag on every dispatch
        from kultivait import energy as _energy
        from kultivait.cli import CONFIG_PATH as _CONFIG_PATH

        est_wh, energy_model = _energy.dispatch_estimate(
            is_local=completion.local,
            model=tier,
            tokens_in=completion.tokens_in,
            tokens_out=completion.tokens_out,
            overrides=_energy._load_overrides(_CONFIG_PATH),
        )

        _row_index = ledger.record(
            tier=tier,
            local=completion.local,
            tokens_in=completion.tokens_in,
            tokens_out=completion.tokens_out,
            cost_usd=metered_cash,
            notional_usd=notional,
            truncated=completion.truncated,
            first_token_ms=first_token_ms,
            cache_read_tokens=getattr(completion, "cache_read_tokens", 0),
            cache_write_tokens=getattr(completion, "cache_write_tokens", 0),
            cache_ttl=getattr(completion, "cache_ttl", ""),
            cache_price_in=cache_price_in,
            est_wh=est_wh,
            energy_model=energy_model,
            # ADR 0025 route-outcome record: consented metadata only —
            # policy version, salted repo identity, egress + override facts
            policy_version=_privacy.POLICY_VERSION,
            repo_hash=_repo_hash,
            cloud_egress=not completion.local,
            override=str(decision_meta.get("route_choice") or "").startswith("human:"),
            candidate_tiers=list(getattr(router, "capability_order", [])),
            **decision_meta,
        )
        # V1 (#106): broadcast the dispatch to the dashboard — row_index keys
        # the one-key outcome labeling (ADR 0025)
        _sse_broadcast("dispatch", {
            "row_index": _row_index,
            "tier": tier, "local": completion.local,
            "cost_usd": metered_cash, "notional_usd": notional,
            "tokens_in": completion.tokens_in, "tokens_out": completion.tokens_out,
            "cache_read_tokens": getattr(completion, "cache_read_tokens", 0),
            "cache_write_tokens": getattr(completion, "cache_write_tokens", 0),
            "preprocess_model": decision_meta.get("preprocess_model"),
            "est_wh": est_wh, "energy_model": energy_model,
            "latency_s": decision_meta.get("latency_s"),
        })

    def _decision_meta(
        decision: Decision, fallback_reason: "str | None", messages: list[dict]
    ) -> dict:
        user_text = next(
            (m["content"] for m in reversed(messages) if m.get("role") == "user"), ""
        )
        return {
            "requested_tier": decision.tier,
            "margin": round(decision.margin, 4),
            "escalated": decision.escalated,
            "fallback_reason": fallback_reason,
            "snippet": user_text[:512],  # ADR 0021: 512-char substrate for learned centroids
        }

    def _classify(messages: list[dict]) -> "Decision":
        user_text = next(
            (_text_of(m["content"]) for m in reversed(messages) if m.get("role") == "user"),
            "",
        )
        vec = embed(user_text)
        decision = router.classify(vec)
        # ADR 0021: log-only dual classification against a candidate table.
        from kultivait import centroids as _centroids

        _centroids.maybe_shadow_classify(vec, decision)
        return decision

    def _classify_or_degrade(messages: list[dict]) -> "Decision":
        try:
            return _classify(messages)
        except Exception:
            # an embedder that can't take the prompt (e.g. one message over
            # its context) is a routing hiccup, not a dead proxy — degrade
            # to the local floor with a fat margin and let dispatch do its job
            return Decision(
                tier=router.capability_order[0], margin=1.0, escalated=False
            )

    def _resolve_tier(tier: str, tools: "list | None") -> "tuple[str, str | None]":
        """Returns (served_tier, fallback_reason). Falls back when the
        classified tier has no backend (virtual frontier tiers in local-only
        setups) or can't do client-side tool calls (cloud CLIs run their own
        agent loops). Fallback picks the most capable serving-capable tier."""
        def serves(name: str) -> bool:
            backend = backends.get(name)
            return backend is not None and (not tools or backend.supports_tools)

        if serves(tier):
            return tier, None
        reason = "no_backend" if tier not in backends else "tools_unsupported"
        for name in reversed(router.capability_order):
            if serves(name):
                return name, reason
        raise RuntimeError("no serving-capable backend configured")

    def _resolve_route(
        messages: list[dict],
        tools: list[dict] | None,
        decision: Decision,
        fingerprint: str,
    ) -> dict:
        has_tools = bool(tools)
        payload_tokens = _estimate_payload_tokens(messages, tools)
        over_cap = payload_tokens > length_rule_max_tokens
        is_contested = decision.escalated or decision.margin < router._margin
        target_fits_dict = None
        route_choice = None
        toll_mark = "skipped"
        escalation_id = None
        preprocess_model_used = None

        if not is_contested:
            preprocess_mark = MARK_SKIPPED
            target_tier = decision.tier
            tier, fallback_reason = _resolve_tier(target_tier, tools)
            verdict = "frontier" if (backends.get(tier) and not backends[tier].local) else "local"
            max_fit = 0.0
            subtask_candidates_count = 0
            canonical_effort = "balanced"
            cli_effort_flags = []
            effort_flags = None
            model_override = None
            dispatch_messages = messages
        else:
            prep_result = run_preprocessor(
                messages,
                generate=preprocess_generate,
                model=distill_seat.model,
                timeout_s=preprocess_timeout_s,
            )
            preprocess_mark = prep_result.mark
            preprocess_model_used = distill_seat.model
            max_fit = prep_result.max_fit
            # Suppress subtask_candidates on tool-bearing requests per ADR 0007
            subtask_candidates_count = 0 if has_tools else len(prep_result.analysis.subtask_candidates)
            target_fits_dict = {tf.target: tf.fit for tf in prep_result.target_fits}

            if prep_result.mark == MARK_OK and prep_result.derived_verdict is not None:
                derived_verdict = prep_result.derived_verdict
                if derived_verdict == "local":
                    verdict = "local"
                    target_tier = router.capability_order[0]
                    tier, fallback_reason = _resolve_tier(target_tier, tools)
                    dispatch_messages = messages
                    effort_plan = resolve_effort(
                        complexity=prep_result.analysis.complexity,
                        task_type=prep_result.analysis.task_type,
                        target_cli=tier,
                        overrides=effort_overrides,
                    )
                    canonical_effort = effort_plan.canonical
                    cli_effort_flags = effort_plan.cli_flags
                    effort_flags = None
                    model_override = None
                elif derived_verdict == "frontier":
                    verdict = "frontier"
                    target_tier = router.capability_order[-1]
                    tier, fallback_reason = _resolve_tier(target_tier, tools)
                    backend = backends.get(tier)
                    if backend and not backend.local:
                        dispatch_messages = _apply_rewrite(messages, prep_result.rewrite)
                    else:
                        dispatch_messages = messages
                    effort_plan = resolve_effort(
                        complexity=prep_result.analysis.complexity,
                        task_type=prep_result.analysis.task_type,
                        target_cli=tier,
                        overrides=effort_overrides,
                    )
                    canonical_effort = effort_plan.canonical
                    cli_effort_flags = effort_plan.cli_flags
                    effort_flags = effort_plan.cli_flags
                    model_override = effort_plan.model_override
                else:  # contested
                    user_text = next(
                        (_text_of(m["content"]) for m in reversed(messages) if m.get("role") == "user"),
                        "",
                    )
                    local_tier = router.capability_order[0]
                    local_backend = backends.get(local_tier)
                    local_serving_capable = bool(
                        local_backend
                        and (not tools or local_backend.supports_tools)
                        and not over_cap
                    )
                    candidate_targets = [name for name, b in backends.items() if not b.local]
                    target_kinds = {
                        name: ("api" if getattr(b, "supports_tools", False) and not b.local else "cli")
                        for name, b in backends.items()
                    }
                    probed_status = probe_candidate_targets(candidate_targets, target_kinds)

                    options = build_route_menu(
                        target_fits=prep_result.target_fits,
                        candidate_targets=candidate_targets,
                        analysis=prep_result.analysis,
                        rewrite=prep_result.rewrite,
                        original_prompt=user_text,
                        local_tier_name=local_tier,
                        pricing=None,
                        effort_overrides=effort_overrides,
                        target_kinds=target_kinds,
                        has_tools=has_tools,
                        local_available=not over_cap,
                        probed_status=probed_status,
                    )

                    frontier_opts = [o for o in options if o.target != "local"]
                    # If request has tools and no capable frontier target remains, no toll fires
                    if has_tools and not frontier_opts:
                        route_choice = "auto:local"
                        toll_mark = "skipped"
                        effort_override = None
                    elif over_cap:
                        # ADR 0024 length rule: deterministic, no toll dialog —
                        # frontier when one serves, else local-only degrade
                        if frontier_opts:
                            route_choice = resolve_auto_policy(options, local_serving_capable=False)
                        else:
                            route_choice = "auto:local"
                        toll_mark = "skipped"
                        effort_override = None
                    else:
                        default_auto = resolve_auto_policy(options, local_serving_capable=local_serving_capable)
                        ticket = TollTicket(
                            ticket_id=f"toll-{uuid.uuid4().hex[:8]}",
                            fingerprint=fingerprint,
                            created_at=time.time(),
                            timeout_s=tollbooth.default_timeout_s,
                            options=options,
                            default_auto_choice=default_auto,
                            original_prompt=user_text,
                            task_type=prep_result.analysis.task_type,
                            complexity=prep_result.analysis.complexity,
                        )
                        route_choice, toll_mark, effort_override = tollbooth.hold_ticket(ticket)

                    if "local" in route_choice:
                        verdict = "local"
                        target_tier = local_tier
                        tier, fallback_reason = _resolve_tier(target_tier, tools)
                        dispatch_messages = messages
                        canonical_effort = "balanced"
                        cli_effort_flags = []
                        effort_flags = None
                        model_override = None
                        if route_choice.startswith("human:local") and not over_cap:
                            escalation_id = escalations.save(messages, requested_tier="local")
                    else:
                        target_cli = route_choice.split(":")[-1]
                        target_tier = target_cli
                        tier, fallback_reason = _resolve_tier(target_tier, tools)
                        verdict = "frontier"
                        backend = backends.get(tier)
                        if backend and not backend.local:
                            dispatch_messages = _apply_rewrite(messages, prep_result.rewrite)
                        else:
                            dispatch_messages = messages

                        if effort_override:
                            eff_overrides = {**(effort_overrides or {}), target_cli: effort_override}
                            effort_plan = resolve_effort(
                                complexity=prep_result.analysis.complexity,
                                task_type=prep_result.analysis.task_type,
                                target_cli=tier,
                                overrides=eff_overrides,
                            )
                        else:
                            selected_opt = next((o for o in options if o.target == target_cli), None)
                            if selected_opt:
                                effort_plan = selected_opt.effort
                            else:
                                effort_plan = resolve_effort(
                                    complexity=prep_result.analysis.complexity,
                                    task_type=prep_result.analysis.task_type,
                                    target_cli=tier,
                                    overrides=effort_overrides,
                                )
                        canonical_effort = effort_plan.canonical
                        cli_effort_flags = effort_plan.cli_flags
                        effort_flags = effort_plan.cli_flags
                        model_override = effort_plan.model_override
            else:
                tier, fallback_reason = _resolve_tier(decision.tier, tools)
                verdict = "frontier" if (backends.get(tier) and not backends[tier].local) else "local"
                dispatch_messages = messages
                canonical_effort = "balanced"
                cli_effort_flags = []
                effort_flags = None
                model_override = None

        # ADR 0024 length rule: over-cap prompts never serve local,
        # regardless of verdict or human pick
        if over_cap and backends.get(tier) and backends[tier].local:
            frontier = next(
                (
                    name
                    for name in reversed(router.capability_order)
                    if (b := backends.get(name))
                    and not b.local
                    and (not tools or b.supports_tools)
                ),
                None,
            )
            if frontier:
                tier = frontier
                fallback_reason = "length_rule"
            else:
                fallback_reason = "length_rule_no_frontier"

        # ADR 0025 cloud-egress policy: secrets never egress (before any
        # posture); repo posture (block|ask|allow) gates every prospective
        # frontier dispatch; ask degrades locally and records a pending ask
        cloud_egress_decision = "local_only"
        withheld_from = None  # (frontier, decision) when one was in reach and stayed out
        if backends.get(tier) and not backends[tier].local:
            _scan_text = " ".join(
                _text_of(m.get("content")) for m in messages
            ) + json.dumps(tools or [])
            _served, cloud_egress_decision = egress.enforce_prompt_policy(
                _scan_text, tier,
                capability_order=router.capability_order,
                local_flags={n: bool(getattr(b, "local", False)) for n, b in backends.items()},
                repo_hash=_repo_hash,
            )
            if cloud_egress_decision != "allowed":
                withheld_from = (tier, cloud_egress_decision)
                tier = _served
                fallback_reason = {
                    "blocked_secret": "secret_no_egress",
                    "blocked_policy": "egress_blocked",
                    "ask_local": "egress_ask",
                }[cloud_egress_decision]

        # ADR 0024 lets a prompt serve local when no frontier can take it,
        # and ADR 0025 degrades a withheld one locally — both only while
        # local can hold it. Past its context window ollama clips the prompt,
        # keeping the tail and dropping the system prompt: that request is
        # refused with its reason, not answered without its instructions
        serving = backends.get(tier)
        local_ctx = getattr(serving, "num_ctx", None) if serving and serving.local else None
        if local_ctx and payload_tokens > local_ctx:
            needed = withheld_from[0] if withheld_from else "frontier:any"
            escalation_id = escalations.save(messages, requested_tier=needed)
            raise RequestRefused(
                f"[kultivait] This request is about {payload_tokens} tokens and the local model "
                f"{tier} holds {local_ctx}. Sending it there would clip its beginning — the "
                f"system prompt included — so it was not sent. "
                f"{_why_no_frontier(withheld_from, _repo_hash)} "
                f"The conversation is archived as {escalation_id} — 'kultivait escalations' lists it."
            )

        # length-forced dispatches archive nothing: nothing cloud-worthy was
        # served local — it went frontier (the #215 pin)
        if (
            fallback_reason
            and fallback_reason not in ("length_rule", "length_rule_no_frontier")
            and not escalation_id
        ):
            escalation_id = escalations.save(messages, requested_tier=decision.tier)

        meta = _decision_meta(decision, fallback_reason, messages)
        if preprocess_model_used:
            # ADR 0017: every preprocessed entry tags its model; legacy
            # entries imply the incumbent. Shadow rows never enter the ledger.
            meta["preprocess_model"] = preprocess_model_used
        meta.update(
            {
                "escalation_id": escalation_id,
                "fingerprint": fingerprint,
                "preprocess_mark": preprocess_mark,
                "verdict": verdict,
                "max_fit": max_fit,
                "canonical_effort": canonical_effort,
                "cli_effort_flags": cli_effort_flags,
                "toll": toll_mark,
                "route_choice": route_choice,
                "subtask_candidates": subtask_candidates_count,
                "target_fits": target_fits_dict,
                "cloud_egress_decision": cloud_egress_decision,
            }
        )

        def kultivait_meta(local: bool) -> dict:
            return {
                "tier": tier,
                "margin": decision.margin,
                "escalated": decision.escalated,
                "fallback_reason": fallback_reason,
                "escalation_id": escalation_id,
                "local": local,
                "verdict": verdict,
                "max_fit": max_fit,
                "preprocess_mark": preprocess_mark,
                "subtask_candidates": subtask_candidates_count,
                "canonical_effort": canonical_effort,
                "cli_effort_flags": cli_effort_flags,
                "fingerprint": fingerprint,
                "toll": toll_mark,
                "route_choice": route_choice,
            }

        # ADR 0017 shadow pass: post-response fire-and-forget on contested
        # traffic (where the incumbent preprocessor ran). Zero latency by
        # construction (executor submit, total exception isolation); shadow
        # outcomes go to shadow.jsonl, never the main ledger.
        if is_contested and preprocess_model_used:
            _shadow_prompt = next(
                (_text_of(m.get("content")) for m in reversed(messages)
                 if m.get("role") == "user"),
                "",
            )
            shadow_after_response(
                shadow_mode=distill_seat.shadow_mode,
                shadow_model=distill_seat.shadow_model,
                prompt=_shadow_prompt,
                fingerprint=fingerprint,
                incumbent_model=distill_seat.model,
                incumbent_verdict=verdict,
                incumbent_max_fit=max_fit,
                incumbent_latency_s=getattr(prep_result, "latency_s", 0.0),
                generate=preprocess_generate,
                sample_rate=distill_seat.shadow_sample_rate,
            )

        return {
            "tier": tier,
            "fallback_reason": fallback_reason,
            "verdict": verdict,
            "fingerprint": fingerprint,
            "dispatch_messages": dispatch_messages,
            "effort_flags": effort_flags,
            "model_override": model_override,
            "canonical_effort": canonical_effort,
            "cli_effort_flags": cli_effort_flags,
            "route_choice": route_choice,
            "toll_mark": toll_mark,
            "target_fits_dict": target_fits_dict,
            "max_fit": max_fit,
            "subtask_candidates_count": subtask_candidates_count,
            "escalation_id": escalation_id,
            "meta": meta,
            "kultivait_meta": kultivait_meta,
            "decision": decision,
        }

    def _dispatch_complete(route_info: dict, tools: list[dict] | None) -> tuple[str, Completion]:
        tier = route_info["tier"]
        route_choice = route_info.get("route_choice") or ""
        is_human_pick = route_choice.startswith("human:frontier:")

        if not is_human_pick:
            return tier, backends[tier].complete(
                route_info["dispatch_messages"],
                tools=tools,
                effort_flags=route_info["effort_flags"],
                model_override=route_info["model_override"],
                max_tokens=route_info.get("max_tokens"),
                fingerprint=route_info.get("fingerprint"),
            )

        # Human toll pick: unbounded failover across capable ranking
        ranking = [tier]
        for name in reversed(router.capability_order):
            b = backends.get(name)
            if b and name not in ranking and (not tools or b.supports_tools):
                ranking.append(name)

        last_exc = None
        for candidate in ranking:
            try:
                comp = backends[candidate].complete(
                    route_info["dispatch_messages"],
                    tools=tools,
                    effort_flags=route_info["effort_flags"],
                    model_override=route_info["model_override"],
                    max_tokens=route_info.get("max_tokens"),
                    fingerprint=route_info.get("fingerprint"),
                )
                if candidate != tier:
                    route_info["meta"]["fallback_reason"] = f"provider_error:{tier}"
                return candidate, comp
            except Exception as e:
                last_exc = e
                continue
        raise last_exc

    def _provider_error_text(exc: Exception) -> str:
        detail = ""
        resp = getattr(exc, "response", None)
        if resp is not None:
            try:
                # streaming responses must be read before the context closes;
                # if that window is gone, fall back to the generic text
                body = resp.read()
                err = (json.loads(body) or {}).get("error") or {}
                detail = err.get("message") or body.decode("utf-8", "replace")[:200]
            except Exception:
                detail = ""
        suffix = f" — {detail}" if detail else ""
        return f"[kultivait] dispatch failed on every tier ({exc}{suffix})"

    def _dispatch_stream(route_info: dict, tools: list[dict] | None):
        tier = route_info["tier"]
        route_choice = route_info.get("route_choice") or ""
        is_human_pick = route_choice.startswith("human:frontier:")

        if not is_human_pick:
            # single-tier contract: a provider error surfaces to the client
            # (sse() renders it in-band) rather than silently re-tiering —
            # unbounded failover is a human-pick privilege, kept below
            stream_iter = backends[tier].stream(
                route_info["dispatch_messages"],
                tools=tools,
                effort_flags=route_info["effort_flags"],
                model_override=route_info["model_override"],
                max_tokens=route_info.get("max_tokens"),
            )
            # prime: stream() is a generator, so its connection + status
            # check only execute at the first next()
            first = next(stream_iter)
            return tier, itertools.chain([first], stream_iter)

        ranking = [tier]
        for name in reversed(router.capability_order):
            b = backends.get(name)
            if b and name not in ranking and (not tools or b.supports_tools):
                ranking.append(name)

        last_exc = None
        for candidate in ranking:
            try:
                stream_iter = backends[candidate].stream(
                    route_info["dispatch_messages"],
                    tools=tools,
                    effort_flags=route_info["effort_flags"],
                    model_override=route_info["model_override"],
                    max_tokens=route_info.get("max_tokens"),
                )
                # prime inside the try: stream() is a generator, so its
                # connection + status check — the provider errors fallback
                # exists for — only execute at the first next()
                first = next(stream_iter)
            except Exception as e:
                last_exc = e
                continue
            if candidate != tier:
                route_info["meta"]["fallback_reason"] = f"provider_error:{tier}"
            return candidate, itertools.chain([first], stream_iter)
        raise last_exc

    @app.post("/v1/chat/completions")
    def chat_completions(body: dict, request: Request):
        messages = _normalize(body.get("messages", []))
        tools = body.get("tools")
        decision = _classify_or_degrade(messages)
        fingerprint = _conversation_fingerprint(messages)

        try:
            route = _resolve_route(messages, tools, decision, fingerprint)
        except RequestRefused as refused:
            return JSONResponse(
                status_code=400,
                content={"error": {"message": str(refused), "type": "invalid_request_error",
                                   "code": "context_length_exceeded"}},
            )
        route["max_tokens"] = _client_max_tokens(body.get("max_completion_tokens") or body.get("max_tokens"))
        tier = route["tier"]
        fallback_reason = route["fallback_reason"]
        meta = route["meta"]
        kultivait_meta = route["kultivait_meta"]

        if body.get("stream"):
            chunk_id = f"kult-{uuid.uuid4().hex[:12]}"
            created = int(time.time())

            def chunk(delta: dict, finish: str | None = None) -> str:
                payload = {
                    "id": chunk_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": tier,
                    "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
                }
                return f"data: {json.dumps(payload)}\n\n"

            def sse():
                yield chunk({"role": "assistant"})
                t_dispatch = time.time()
                t_first_delta: "float | None" = None
                try:
                    actual_tier, stream_iter = _dispatch_stream(route, tools)
                    for item in stream_iter:
                        if isinstance(item, Completion):
                            first_ms = int(((t_first_delta or time.time()) - t_dispatch) * 1000)
                            _record(actual_tier, item, first_token_ms=first_ms, latency_s=time.time() - t_dispatch, **meta)
                            if item.tool_calls:
                                yield chunk(
                                    {
                                        "tool_calls": [
                                            {**tc, "index": i}
                                            for i, tc in enumerate(item.tool_calls)
                                        ]
                                    }
                                )
                                yield chunk({}, finish="tool_calls")
                            else:
                                yield chunk({}, finish="stop")
                        else:
                            if t_first_delta is None:
                                t_first_delta = time.time()
                            yield chunk({"content": item})
                    yield "data: [DONE]\n\n"
                except Exception as e:
                    # the response is committed by now — the only clean exit
                    # is an in-band error chunk, never an ASGI traceback that
                    # truncates the client's stream
                    yield chunk({"content": _provider_error_text(e)}, finish="stop")
                    yield "data: [DONE]\n\n"

            return StreamingResponse(sse(), media_type="text/event-stream")

        t_dispatch = time.time()
        try:
            actual_tier, completion = _dispatch_complete(route, tools)
        except Exception as e:
            # provider error pre-response: OpenAI-shaped 502, not a raw 500
            return JSONResponse(
                status_code=502,
                content={"error": {"message": _provider_error_text(e), "type": "provider_error"}},
            )
        total_s = time.time() - t_dispatch
        _record(actual_tier, completion, first_token_ms=int(total_s * 1000), latency_s=total_s, **meta)
        message: dict = {"role": "assistant", "content": completion.text or None}
        if completion.tool_calls:
            message["tool_calls"] = completion.tool_calls
        return {
            "id": f"kult-{uuid.uuid4().hex[:12]}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": actual_tier,
            "choices": [
                {
                    "index": 0,
                    "message": message,
                    "finish_reason": "tool_calls" if completion.tool_calls else "stop",
                }
            ],
            "usage": {
                "prompt_tokens": completion.tokens_in,
                "completion_tokens": completion.tokens_out,
                "total_tokens": completion.tokens_in + completion.tokens_out,
            },
            "kultivait": kultivait_meta(completion.local),
        }

    @app.post("/v1/messages")
    def anthropic_messages(body: dict, request: Request):
        messages = _normalize(body.get("messages", []))
        tools = body.get("tools")
        system = body.get("system")
        if system:
            messages = [{"role": "system", "content": _text_of(system)}, *messages]
        decision = _classify_or_degrade(messages)
        fingerprint = _conversation_fingerprint(messages)

        try:
            route = _resolve_route(messages, tools, decision, fingerprint)
        except RequestRefused as refused:
            return JSONResponse(
                status_code=400,
                content={"type": "error",
                         "error": {"type": "invalid_request_error", "message": str(refused)}},
            )
        route["max_tokens"] = _client_max_tokens(body.get("max_tokens"))
        tier = route["tier"]
        meta = route["meta"]
        msg_id = f"kult-{uuid.uuid4().hex[:12]}"

        if body.get("stream"):

            def event(etype: str, payload: dict) -> str:
                return f"event: {etype}\ndata: {json.dumps({'type': etype, **payload})}\n\n"

            def relay():
                t_dispatch = time.time()
                t_first_delta: "float | None" = None
                actual_tier, stream_iter = _dispatch_stream(route, tools)
                yield event(
                    "message_start",
                    {
                        "message": {
                            "id": msg_id,
                            "type": "message",
                            "role": "assistant",
                            "model": actual_tier,
                            "content": [],
                            "usage": {"input_tokens": 0, "output_tokens": 0},
                        }
                    },
                )
                block_idx = 0
                started_text_block = False
                for item in stream_iter:
                    if isinstance(item, Completion):
                        # ADR 0024: first-token = first streamed delta; a
                        # tool-only reply (no text deltas) measures at the
                        # Completion itself
                        first_ms = int(((t_first_delta or time.time()) - t_dispatch) * 1000)
                        _record(actual_tier, item, first_token_ms=first_ms, latency_s=time.time() - t_dispatch, **meta)
                        if started_text_block:
                            yield event("content_block_stop", {"index": block_idx})
                            block_idx += 1
                        if item.tool_calls:
                            for tc in item.tool_calls:
                                fn = tc.get("function", {})
                                yield event(
                                    "content_block_start",
                                    {
                                        "index": block_idx,
                                        "content_block": {
                                            "type": "tool_use",
                                            "id": tc.get("id", ""),
                                            "name": fn.get("name", ""),
                                            "input": {},
                                        },
                                    },
                                )
                                args_str = fn.get("arguments", "{}")
                                if not isinstance(args_str, str):
                                    args_str = json.dumps(args_str)
                                yield event(
                                    "content_block_delta",
                                    {
                                        "index": block_idx,
                                        "delta": {
                                            "type": "input_json_delta",
                                            "partial_json": args_str,
                                        },
                                    },
                                )
                                yield event("content_block_stop", {"index": block_idx})
                                block_idx += 1

                        yield event(
                            "message_delta",
                            {
                                "delta": {
                                    "stop_reason": "tool_use" if item.tool_calls else "end_turn",
                                    "stop_sequence": None,
                                },
                                "usage": {
                                    "input_tokens": item.tokens_in,
                                    "output_tokens": item.tokens_out,
                                    "total_cost_usd": item.cost_usd,
                                },
                            },
                        )
                    else:
                        if not started_text_block:
                            yield event(
                                "content_block_start",
                                {"index": block_idx, "content_block": {"type": "text", "text": ""}},
                            )
                            started_text_block = True
                        if t_first_delta is None:
                            t_first_delta = time.time()
                        yield event(
                            "content_block_delta",
                            {"index": block_idx, "delta": {"type": "text_delta", "text": item}},
                        )
                yield event("message_stop", {})

            def sse():
                # headers are committed once the generator runs, so a provider
                # error leaves as an Anthropic error event — never an ASGI
                # traceback that truncates the stream — before the first token
                # or after the tenth. Nothing follows that event: the SDKs
                # treat it as the end of a failed stream.
                try:
                    yield from relay()
                except Exception as e:
                    yield event(
                        "error",
                        {"error": {"type": "api_error", "message": _provider_error_text(e)}},
                    )

            return StreamingResponse(sse(), media_type="text/event-stream")

        t_dispatch = time.time()
        try:
            actual_tier, completion = _dispatch_complete(route, tools)
        except Exception as e:
            # provider error pre-response: Anthropic-shaped 502, not a raw 500
            logger.exception(_provider_error_text(e))
            return JSONResponse(
                status_code=502,
                content={
                    "type": "error",
                    "error": {"type": "api_error", "message": "Upstream provider error."},
                },
            )
        total_s = time.time() - t_dispatch
        # non-streaming: no deltas to observe — first_token == total (disclosed)
        _record(actual_tier, completion, first_token_ms=int(total_s * 1000), latency_s=total_s, **meta)
        content_blocks: list[dict] = []
        if completion.text:
            content_blocks.append({"type": "text", "text": completion.text})
        if completion.tool_calls:
            for tc in completion.tool_calls:
                fn = tc.get("function", {})
                args = fn.get("arguments", "{}")
                if isinstance(args, str):
                    try:
                        parsed_args = json.loads(args)
                    except Exception:
                        parsed_args = {}
                else:
                    parsed_args = args
                content_blocks.append({
                    "type": "tool_use",
                    "id": tc.get("id", ""),
                    "name": fn.get("name", ""),
                    "input": parsed_args,
                })
        if not content_blocks:
            content_blocks.append({"type": "text", "text": ""})

        return {
            "id": msg_id,
            "type": "message",
            "role": "assistant",
            "model": actual_tier,
            "content": content_blocks,
            "stop_reason": "tool_use" if completion.tool_calls else "end_turn",
            "stop_sequence": None,
            "usage": {
                "input_tokens": completion.tokens_in,
                "output_tokens": completion.tokens_out,
            },
        }

    @app.post("/gate")
    def gate_handoff(body: dict, request: Request):
        result = gate.distill(
            body["transcript"],
            from_phase=body.get("from_phase", "previous"),
            to_phase=body.get("to_phase", "next"),
        )
        return {
            "brief": result.brief,
            "tokens_before": result.tokens_before,
            "tokens_after": result.tokens_after,
            "compost_id": result.compost_id,
        }

    # ---- Dashboard SSE (Map #105 / V1) ----
    _sse_clients: list = []

    # V1: shadow records broadcast to the dashboard via the listener registry
    from kultivait.distill.shadow import add_shadow_listener
    add_shadow_listener(lambda row: _sse_broadcast("shadow", row))

    def _sse_broadcast(event_type: str, data: dict) -> None:
        """Fire-and-forget fan-out to connected dashboard clients."""
        frame = f"event: {event_type}\ndata: {json.dumps(data)}\n\n"
        dead = []
        for q in _sse_clients:
            try:
                q.put_nowait(frame)
            except Exception:  # noqa: BLE001 - a dead client never kills serving
                dead.append(q)
        for q in dead:
            if q in _sse_clients:
                _sse_clients.remove(q)

    @app.post("/api/label")
    def api_label(body: dict):
        """ADR 0025 outcome label from the dashboard's one-key mode."""
        from kultivait.privacy import OUTCOME_LABELS

        label = str(body.get("label", ""))
        if label not in OUTCOME_LABELS:
            return JSONResponse(
                status_code=400,
                content={"error": f"label must be one of {list(OUTCOME_LABELS)}"},
            )
        try:
            row_index = int(body.get("row_index"))
        except (TypeError, ValueError):
            return JSONResponse(
                status_code=400, content={"error": "row_index must be an integer"}
            )
        try:
            row = ledger.set_outcome_label(row_index, label)
        except IndexError as exc:
            return JSONResponse(status_code=404, content={"error": str(exc)})
        _sse_broadcast(
            "label",
            {"row_index": row_index, "outcome_label": label, "tier": row.get("tier")},
        )
        return {"ok": True, "row_index": row_index, "outcome_label": label}

    @app.get("/api/dashboard/summary")
    def dashboard_summary() -> dict:
        """Initial hydration: the harvest snapshot + the shadow summary."""
        from kultivait.distill.shadow import shadow_summary
        h = ledger.harvest()
        return {**h, "shadow": shadow_summary()}

    @app.get("/api/stream")
    async def sse_stream():
        """SSE endpoint: dispatch/shadow events + periodic harvest snapshots."""
        import asyncio
        from starlette.responses import StreamingResponse

        q: asyncio.Queue = asyncio.Queue(maxsize=64)
        _sse_clients.append(q)

        async def gen():
            try:
                # initial hydration on connect
                h = ledger.harvest()
                yield f"event: harvest\ndata: {json.dumps(h)}\n\n"
                while True:
                    try:
                        frame = await asyncio.wait_for(q.get(), timeout=15.0)
                        yield frame
                    except asyncio.TimeoutError:
                        # periodic snapshot (keeps the connection alive + fresh)
                        h = ledger.harvest()
                        yield f"event: harvest\ndata: {json.dumps(h)}\n\n"
            finally:
                if q in _sse_clients:
                    _sse_clients.remove(q)

        return StreamingResponse(gen(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache",
                                          "X-Accel-Buffering": "no"})

    from pathlib import Path as _P
    from fastapi.staticfiles import StaticFiles as _SM
    _dash_dir = _P(__file__).parent / "dashboard"
    app.mount("/dashboard", _SM(directory=str(_dash_dir), html=True), name="dashboard")

    @app.get("/harvest")
    def harvest():
        return ledger.harvest()

    return app
