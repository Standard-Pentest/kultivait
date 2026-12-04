"""kultivait CLI: serve the proxy, inspect the harvest, dry-run a route.

Configuration is detected live from the machine (installed local ollama
models and available CLIs) unless ~/.kultivait/config.toml exists —
`kultivait init` writes that file so the decisions are visible and editable.
"""

import argparse
import os
import json
import random
import os
import shutil
import sys
import threading
import time
from pathlib import Path

import httpx
import numpy as np

from kultivait.api_backends import AnthropicBackend, OpenAIBackend, OpenRouterBackend
from kultivait.backends import CLIBackend, OllamaBackend
from kultivait.credentials import resolve_provider_key
from kultivait.config import (
    KNOWN_CLIS,
    OLLAMA_URL,
    Config,
    detect,
    load_config,
    save_config,
)
from kultivait.escalations import (
    HANDOFF_PROMPT,
    EscalationStore,
    recommended_target,
    render_transcript,
)
from kultivait.gates import Gate
from kultivait.ledger import Ledger
from kultivait.router import Router
from kultivait.seeds import ROLE_SEEDS

import kultivait.hardware as hardware
from kultivait import keys, onboarding, setup_screen, tui

KULTIVAIT_HOME = Path.home() / ".kultivait"
CONFIG_PATH = KULTIVAIT_HOME / "config.toml"
LEDGER_PATH = KULTIVAIT_HOME / "ledger.jsonl"
PENDING_LABEL_PATH = KULTIVAIT_HOME / "pending_label.json"
COMPOST_DIR = KULTIVAIT_HOME / "compost"
ESCALATIONS_DIR = KULTIVAIT_HOME / "escalations"
PENDING_TOLLS_PATH = KULTIVAIT_HOME / "pending_tolls.jsonl"
PRESENCE_PATH = KULTIVAIT_HOME / "presence.json"
TOLL_ANSWERS_DIR = KULTIVAIT_HOME / "toll_answers"


def _survey_ollama(runtime: "str | None" = None) -> "tuple[list[str], dict[str, int]]":
    """The models ollama serves, with their sizes. The setup screen passes
    the runtime it just found; the linear init path passes nothing."""
    r = httpx.get(f"{OLLAMA_URL}/api/tags", timeout=10)
    r.raise_for_status()
    models = r.json().get("models", [])
    return [m["name"] for m in models], {m["name"]: m.get("size", 0) for m in models}


def _reachable(url: str) -> bool:
    try:
        return httpx.get(url, timeout=2).status_code == 200
    except httpx.HTTPError:
        return False


def _running_runtime() -> "str | None":
    """Which local server actually answers right now, if any. ADR 0027:
    ollama is the only local runtime, so this is a single probe."""
    if _reachable(f"{OLLAMA_URL}/api/tags"):
        return "ollama"
    return None


def _available_clis() -> "list[str]":
    return [cli for cli in KNOWN_CLIS if shutil.which(cli)]


def get_config() -> Config:
    if CONFIG_PATH.exists():
        config = load_config(CONFIG_PATH)
    else:
        # no config yet: detect from whatever is serving. Nothing serving is
        # a machine that has not been set up, not a dead proxy
        try:
            models, sizes = _survey_ollama()
        except httpx.HTTPError:
            sys.exit(
                f"kultivait has no config at {CONFIG_PATH}, and nothing is serving at "
                f"{OLLAMA_URL} to detect a runtime from.\n"
                "Run 'kultivait init' first — it works with or without a runtime."
            )
        config = detect(models, _available_clis(), sizes=sizes)
    # env overrides win, always
    distill = os.environ.get("KULTIVAIT_DISTILL_MODEL")
    num_ctx = os.environ.get("KULTIVAIT_NUM_CTX")
    if distill or num_ctx:
        from dataclasses import replace

        config = replace(
            config,
            distill_model=distill or config.distill_model,
            num_ctx=int(num_ctx) if num_ctx else config.num_ctx,
        )
    return config


def _require_embed_model(config: Config) -> str:
    if not config.embed_model:
        hint = "Pull one (274 MB), then retry:\n\n    ollama pull nomic-embed-text"
        sys.exit(f"kultivait needs a local embedding model to weigh prompts.\n{hint}\n")
    return config.embed_model


def _embed_batch(config: Config, texts: "list[str]") -> np.ndarray:
    try:
        r = httpx.post(
            f"{config.embed_url()}/api/embed",
            json={"model": config.embed_model, "input": texts},
            timeout=120,
        )
        r.raise_for_status()
        return np.array(r.json()["embeddings"])
    except (httpx.ConnectError, httpx.ConnectTimeout):
        hint = (
            f"Cannot connect to ollama at {config.embed_url()}.\n"
            "Start it with:\n"
            "    ollama serve\n"
            "or re-run 'kultivait init' to configure a running runtime."
        )
        sys.exit(f"kultivait cannot connect to {config.runtime}.\n{hint}\n")


def build_router(config: Config) -> Router:
    _require_embed_model(config)
    embed_batch = lambda texts: _embed_batch(config, texts)  # noqa: E731
    # ADR 0021: boot honors the [centroids] seat's active table version;
    # absent seat/file/role falls back to embedding the seed prior.
    from kultivait import centroids as _centroids

    active = _centroids.seat(CONFIG_PATH).get("active_version", "")
    vectors = _centroids.role_vectors(active, embed_batch) if active else None
    centroids = {}
    for tier in config.tiers:
        if vectors is not None and tier.role in vectors:
            centroids[tier.name] = vectors[tier.role]
            continue
        vecs = _embed_batch(config, ROLE_SEEDS[tier.role])
        vecs = vecs / np.linalg.norm(vecs, axis=1, keepdims=True)
        centroids[tier.name] = vecs.mean(axis=0)
    return Router(centroids=centroids, capability_order=config.capability_order())


def _provider_for_tier(name: str, model: str | None) -> str:
    name_lower = name.lower()
    if "openrouter" in name_lower:
        return "openrouter"
    if "anthropic" in name_lower or "claude" in name_lower:
        return "anthropic"
    if "openai" in name_lower or "gpt" in name_lower or "o3" in name_lower:
        return "openai"
    if model:
        model_lower = model.lower()
        if "/" in model_lower:
            return "openrouter"
        if "claude" in model_lower:
            return "anthropic"
        if "gpt" in model_lower or "o1" in model_lower or "o3" in model_lower:
            return "openai"
    return name_lower


def build_backends(config: Config) -> dict:
    backends = {}
    for tier in config.tiers:
        if tier.kind == "ollama":
            backends[tier.name] = OllamaBackend(
                tier.model, config.chat_base_url, num_ctx=config.num_ctx
            )
        elif tier.kind == "cli":
            backends[tier.name] = CLIBackend(
                tier.command, price_in=tier.price_in, price_out=tier.price_out
            )
        elif tier.kind == "api":
            prov = _provider_for_tier(tier.name, tier.model)
            key = resolve_provider_key(prov)
            if key:
                if prov == "openrouter":
                    backends[tier.name] = OpenRouterBackend(
                        model=tier.model or "anthropic/claude-3.7-sonnet",
                        api_key=key,
                        price_in=tier.price_in,
                        price_out=tier.price_out,
                    )
                elif prov == "anthropic":
                    backends[tier.name] = AnthropicBackend(
                        model=tier.model or "claude-3-7-sonnet-20250219",
                        api_key=key,
                        price_in=tier.price_in,
                        price_out=tier.price_out,
                    )
                elif prov == "openai":
                    backends[tier.name] = OpenAIBackend(
                        model=tier.model or "gpt-4o",
                        api_key=key,
                        price_in=tier.price_in,
                        price_out=tier.price_out,
                    )
        # "virtual" tiers get no backend: classified, never served — the
        # escalation path fires instead.
    return backends


def _distill_generate_for(config: Config):
    import re

    def generate(prompt: str) -> str:
        messages = [{"role": "user", "content": prompt}]
        payload = {
            "model": config.distill_model,
            "messages": messages,
            "stream": False,
            "options": {"num_ctx": config.num_ctx},
        }
        if (config.distill_model or "").startswith("qwen3"):
            payload["think"] = False
        r = httpx.post(f"{config.chat_base_url}/api/chat", json=payload, timeout=600)
        r.raise_for_status()
        text = r.json()["message"]["content"]
        return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()

    return generate


def build_gate(config: Config, template: "str | None" = None) -> Gate:
    kwargs = {"template": template} if template else {}
    return Gate(generate=_distill_generate_for(config), compost_dir=COMPOST_DIR, **kwargs)


def _stdin_is_tty() -> bool:
    return sys.stdin.isatty()


def _run_setup_screen(first_run: bool) -> "setup_screen.setup_state.SetupOutcome":
    """The magnitude-parity setup screen: preparation checklist -> consent
    card -> chooser. RealDriver is wired with this module's probes; the
    screen owns every consent (Enter, Esc)."""
    driver = setup_screen.RealDriver(
        scan=hardware.scan,
        probe=_running_runtime,
        survey=_survey_ollama,
        clis=_available_clis,
    )
    with keys.KeyReader() as reader:
        return setup_screen.run_setup(driver=driver, keys=reader, first_run=first_run)


def _survey_and_save() -> None:
    try:
        models, sizes = _survey_ollama()
    except httpx.HTTPError:
        models, sizes = [], {}  # bare machine: virtual-tier config, not a traceback
    clis = _available_clis()
    config = detect(models, clis, sizes=sizes)
    tui.console.print(
        tui.render_survey("ollama", config.chat_base_url, models, clis, config)
    )
    save_config(config, CONFIG_PATH)
    tui.console.print(f"\n[green]✓[/green] wrote {CONFIG_PATH}")
    tui.console.print("edit it anytime; start the proxy with: [bold]kultivait serve[/bold]")


def cmd_init(args: argparse.Namespace) -> None:
    first_run = not onboarding.is_complete()
    if not args.no_setup and _stdin_is_tty() and (args.setup or first_run):
        outcome = _run_setup_screen(first_run=first_run)
        if outcome.exit != "closed":
            _survey_and_save()
            if first_run:
                onboarding.complete(skipped=outcome.exit == "skipped")
                if outcome.exit == "skipped":
                    tui.console.print(
                        "re-run [bold]kultivait init[/bold] anytime to grow a local garden"
                    )
        return
    _survey_and_save()


def _render_route_menu(ticket: "Any") -> str:
    if hasattr(ticket, "ticket_id"):
        tid = ticket.ticket_id
        orig_prompt = ticket.original_prompt
        options = ticket.options
        created_at = ticket.created_at
        timeout_s = ticket.timeout_s
    else:
        tid = ticket.get("ticket_id", "")
        orig_prompt = ticket.get("original_prompt", "")
        options = ticket.get("options", [])
        created_at = ticket.get("created_at", time.time())
        timeout_s = ticket.get("timeout_s", 60.0)

    remaining = max(0, int(timeout_s - (time.time() - created_at)))
    lines = [
        f"Route Menu — Contested Request [ticket: {tid}] ({remaining}s remaining)",
    ]
    if orig_prompt:
        snippet = orig_prompt[:80] + ("..." if len(orig_prompt) > 80 else "")
        lines.append(f"Prompt: {snippet}")
    lines.append("")

    for i, opt in enumerate(options, 1):
        if hasattr(opt, "target"):
            target = opt.target
            display_name = opt.display_name
            fit = opt.fit
            cost = opt.estimated_cost_usd
            canonical = opt.effort.canonical
            cli_flags = " ".join(opt.effort.cli_flags)
        else:
            target = opt.get("target", "")
            display_name = opt.get("display_name", target)
            fit = opt.get("fit", 0.0)
            cost = opt.get("estimated_cost_usd", 0.0)
            canonical = opt.get("effort", "balanced")
            cli_flags = " ".join(opt.get("cli_flags", []))

        fit_str = f"{fit:.2f}" if fit > 0 else "—"
        cost_str = f"${cost:.4f}" if cost > 0 else "$0.00"
        effort_str = f"{canonical} ({cli_flags})" if cli_flags else canonical
        if target == "local":
            lines.append(f"  [{i}] {display_name:<20} keep-it-local (original prompt, $0.00)")
        else:
            lines.append(
                f"  [{i}] {display_name:<20} fit: {fit_str:<5} cost: {cost_str:<8} effort: {effort_str}"
            )

    lines.append("")
    lines.append(f"Controls: [1-{len(options)}] select, [e] override effort, [q] quit")
    return "\n".join(lines)


def _prompt_choice(options_count: int, input_fn=input) -> "tuple[int, str | None] | None":
    while True:
        try:
            raw = input_fn(f"selection [1-{options_count}, e, q]: ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            return None

        if raw in ("q", "quit", "exit"):
            return None

        if raw == "e":
            opt_idx = 0
            if options_count > 1:
                try:
                    opt_raw = input_fn(f"option to override [1-{options_count}]: ").strip()
                except (EOFError, KeyboardInterrupt):
                    return None
                if not opt_raw.isdigit() or not (1 <= int(opt_raw) <= options_count):
                    print(f"invalid option: {opt_raw}")
                    continue
                opt_idx = int(opt_raw) - 1

            try:
                eff_raw = input_fn("effort level [1: fast, 2: balanced, 3: deep]: ").strip().lower()
            except (EOFError, KeyboardInterrupt):
                return None

            eff_map = {
                "1": "fast", "f": "fast", "fast": "fast",
                "2": "balanced", "b": "balanced", "balanced": "balanced",
                "3": "deep", "d": "deep", "deep": "deep",
            }
            if eff_raw in eff_map:
                return (opt_idx, eff_map[eff_raw])
            else:
                print(f"invalid effort level: {eff_raw}")
                continue

        if raw.isdigit() and 1 <= int(raw) <= options_count:
            return (int(raw) - 1, None)

        print(f"invalid selection: {raw}")


_INPUT_LOCK = threading.Lock()


def _start_tty_watcher(
    tollbooth: "Any",
    poll_interval: float = 0.2,
    input_fn=input,
) -> threading.Thread:
    handled_tickets = set()

    def _watcher_loop():
        while True:
            time.sleep(poll_interval)
            if not tollbooth.enabled:
                continue
            pending = list(tollbooth._pending.values())
            for ticket in pending:
                if ticket.ticket_id in handled_tickets:
                    continue
                handled_tickets.add(ticket.ticket_id)
                if ticket.ticket_id not in tollbooth._pending:
                    continue
                with _INPUT_LOCK:
                    if ticket.ticket_id not in tollbooth._pending:
                        continue
                    tui.console.print(_render_route_menu(ticket))
                    try:
                        res = _prompt_choice(len(ticket.options), input_fn=input_fn)
                        if res is not None:
                            opt_idx, effort_override = res
                            chosen_opt = ticket.options[opt_idx]
                            tollbooth.answer_ticket(
                                ticket.ticket_id,
                                chosen_opt.target,
                                effort_canonical=effort_override,
                            )
                            tui.console.print(f"toll answered: {chosen_opt.target}")
                    except (EOFError, KeyboardInterrupt):
                        pass
                    except Exception:
                        pass

    t = threading.Thread(target=_watcher_loop, daemon=True, name="tollbooth-tty-watcher")
    t.start()
    return t


def _read_queue(q_path: Path) -> list[dict]:
    """The tolls a queue file holds, minus any line it cannot read. The
    server rewrites the file as tolls come and go; a half-written line is a
    moment in that rewrite, not a reason to crash."""
    try:
        text = q_path.read_text()
    except OSError:
        return []
    tolls = []
    for line in text.splitlines():
        try:
            toll = json.loads(line)
        except ValueError:
            continue
        if isinstance(toll, dict) and toll.get("ticket_id"):
            tolls.append(toll)
    return tolls


def cmd_choose(
    args: argparse.Namespace | None = None,
    queue_path: Path | None = None,
    answers_dir: Path | None = None,
    presence_path: Path | None = None,
    input_fn=input,
) -> None:
    q_path = queue_path or getattr(args, "queue_path", None) or PENDING_TOLLS_PATH
    ans_dir = answers_dir or getattr(args, "answers_dir", None) or TOLL_ANSWERS_DIR
    pres_path = presence_path or getattr(args, "presence_path", None) or PRESENCE_PATH

    try:
        pres_path.parent.mkdir(parents=True, exist_ok=True)
        pres_path.write_text(json.dumps({"ts": time.time(), "surface": "choose"}))
    except Exception:
        pass

    while True:
        tolls = _read_queue(q_path)
        if not tolls:
            tui.console.print("[dim]no pending tolls[/dim]")
            return

        ticket_data = tolls[0]
        ticket_id = ticket_data.get("ticket_id")
        options = ticket_data.get("options", [])
        if not options:
            tui.console.print("[dim]no pending tolls[/dim]")
            return

        tui.console.print(_render_route_menu(ticket_data))
        res = _prompt_choice(len(options), input_fn=input_fn)
        if res is None:
            break

        opt_idx, effort_override = res
        chosen_opt = options[opt_idx]
        target = chosen_opt.get("target") if isinstance(chosen_opt, dict) else chosen_opt.target
        choice_str = "human:local" if target == "local" else f"human:frontier:{target}"

        ans_dir.mkdir(parents=True, exist_ok=True)
        ans_file = ans_dir / f"{ticket_id}.json"
        ans_file.write_text(
            json.dumps(
                {
                    "choice": choice_str,
                    "effort_canonical": effort_override,
                    "ts": time.time(),
                }
            )
        )
        tui.console.print(f"toll answered: {choice_str}")
        # ADR 0025 post-toll label: stashed and reconciled onto the newest
        # matching-fingerprint dispatch by the next `kultivait label` run —
        # the dispatch lands asynchronously, so the label waits for it
        try:
            reply = input_fn("route right? [y/r/e/w] (Enter=skip): ").strip().lower()
            if reply in _LABEL_KEYS:
                PENDING_LABEL_PATH.parent.mkdir(parents=True, exist_ok=True)
                PENDING_LABEL_PATH.write_text(
                    json.dumps(
                        {
                            "fingerprint": ticket_data.get("fingerprint"),
                            "label": _LABEL_KEYS[reply],
                            "ts": time.time(),
                        }
                    )
                )
                tui.console.print(
                    f"label pending: {_LABEL_KEYS[reply]} — applies when the dispatch lands (kultivait label)"
                )
        except Exception:
            pass
        try:
            pres_path.write_text(json.dumps({"ts": time.time(), "surface": "choose"}))
        except Exception:
            pass

        time.sleep(0.15)
        remaining = _read_queue(q_path)
        if len(remaining) <= 1 and (not remaining or remaining[0].get("ticket_id") == ticket_id):
            break


def build_serve_app():
    """The app `kultivait serve` runs — and the one `kultivait dashboard`
    starts when nothing is serving. One builder, so the two cannot drift."""
    from kultivait.distill.shadow import DistillSeat
    from kultivait.server import _default_preprocess_generate_for, create_app
    from kultivait.tollbooth import TollboothQueue

    config = get_config()
    escalations = EscalationStore(ESCALATIONS_DIR)
    ledger = Ledger(LEDGER_PATH)
    tollbooth = TollboothQueue(
        queue_path=PENDING_TOLLS_PATH,
        presence_path=PRESENCE_PATH,
        answers_dir=TOLL_ANSWERS_DIR,
        default_timeout_s=config.toll_timeout_s,
        enabled=config.toll_enabled,
        escalations=escalations,
        ledger=ledger,
    )

    try:
        preprocess_generate = _default_preprocess_generate_for(
            chat_base_url=config.chat_base_url,
            model=config.distill_model,
            num_ctx=config.num_ctx,
            timeout_s=config.preprocess_timeout_s,
        )
    except TypeError:
        preprocess_generate = _default_preprocess_generate_for()

    app = create_app(
        router=build_router(config),
        embed=lambda text: _embed_batch(config, [text])[0],
        backends=build_backends(config),
        ledger=ledger,
        gate=build_gate(config),
        escalations=escalations,
        preprocess_generate=preprocess_generate,
        preprocess_timeout_s=config.preprocess_timeout_s,
        tollbooth=tollbooth,
        toll_timeout_s=config.toll_timeout_s,
        toll_enabled=config.toll_enabled,
        distill_seat=DistillSeat.from_config(config),
        length_rule_max_tokens=config.length_rule_max_tokens,
    )
    return app, tollbooth, config


def cmd_serve(args: argparse.Namespace) -> None:
    import uvicorn

    print("cultivating centroids from seed prompts...", file=sys.stderr)
    app, tollbooth, config = build_serve_app()
    if _stdin_is_tty():
        tollbooth.register_presence("tty")
        _start_tty_watcher(tollbooth)
    port = args.port or config.port
    print(f"kultivait listening on http://localhost:{port}", file=sys.stderr)
    uvicorn.run(app, host="127.0.0.1", port=port, log_level="warning")


def cmd_route(args: argparse.Namespace) -> None:
    config = get_config()
    router = build_router(config)
    decision = router.classify(_embed_batch(config, [args.prompt])[0])
    print(json.dumps(decision.__dict__, indent=2))


def cmd_gates_fire(args: argparse.Namespace) -> None:
    from kultivait import ambient

    try:
        payload = json.loads(sys.stdin.read() or "{}")
    except Exception:
        payload = {}
    # Never-block rule (ADR 0019): fire() swallows everything internally;
    # this outer guard makes exit-0-on-any-input structural.
    try:
        ambient.fire(payload)
    except Exception:
        pass


def cmd_gates_install(args: argparse.Namespace) -> None:
    from kultivait import ambient

    if not args.claude:
        print("choose a framework: --claude", file=sys.stderr)
        raise SystemExit(2)
    print(ambient.install_claude(Path.cwd(), dry_run=args.dry_run))


def cmd_gates_uninstall(args: argparse.Namespace) -> None:
    from kultivait import ambient

    if not args.claude:
        print("choose a framework: --claude", file=sys.stderr)
        raise SystemExit(2)
    print(ambient.uninstall_claude(Path.cwd()))


def cmd_gates_briefs(args: argparse.Namespace) -> None:
    from kultivait import ambient

    print(ambient.briefs_listing(Path.home(), Path(args.project).resolve()))


def cmd_centroids_learn(args: argparse.Namespace) -> None:
    from kultivait import centroids

    config = get_config()
    tier_roles = {t.name: t.role for t in config.tiers}
    result = centroids.learn(
        lambda texts: _embed_batch(config, texts),
        tier_roles,
        ledger_path=LEDGER_PATH,
        escalations_dir=Path.home() / ".kultivait" / "escalations",
        min_signals=args.min_signal,
    )
    print(f"wrote {result['version']} — per-role provenance:")
    for role, info in result["roles"].items():
        prov = info["provenance"]
        print(
            f"  {role:<10} {info['source']:<7} "
            f"gold {prov['gold']} · escalation {prov['escalation']} · silver {prov['silver']}"
        )
    print("activate with: kultivait centroids cutover --version " + result["version"])


def cmd_centroids_status(args: argparse.Namespace) -> None:
    from kultivait import centroids

    table = centroids.load_table()
    conf = centroids.seat(CONFIG_PATH)
    print(f"seat: active={conf['active_version'] or '(seeds)'} "
          f"shadow={conf['shadow_version'] or '(off)'}")
    for version, entry in table.get("versions", {}).items():
        print(f"{version} ({entry.get('created', '?')}):")
        for role, row in entry.get("roles", {}).items():
            prov = row.get("provenance", {})
            print(
                f"  {role:<10} {row.get('source', '?'):<7} "
                f"gold {prov.get('gold', 0)} · escalation {prov.get('escalation', 0)} "
                f"· silver {prov.get('silver', 0)}"
            )
    stats = centroids.shadow_stats()
    print(f"shadow disagreements logged: {stats['disagreements']}")


def cmd_centroids_cutover(args: argparse.Namespace) -> None:
    from kultivait import centroids

    table = centroids.load_table()
    if args.version not in table.get("versions", {}):
        print(f"unknown version {args.version!r}; "
              f"known: {', '.join(table.get('versions', {})) or '(none)'}",
              file=sys.stderr)
        raise SystemExit(2)
    if args.version != "seeds-v0":
        # ADR 0021 / #224 guard: learned centroids stay advisory/shadow-only
        # until a routing-quality eval on the pinned dataset passes every
        # pre-registered bar — the human then approves with --yes below
        from kultivait import routing_eval

        card = routing_eval.passing_scorecard_exists()
        if card is None:
            print(
                "refusing: no passing routing eval on record for dataset "
                f"{routing_eval.DATASET_VERSION}.\n"
                "  run `kultivait eval --routing` first and let every bar pass "
                "(learned centroids are shadow-only until then).",
                file=sys.stderr,
            )
            raise SystemExit(2)
        print(f"routing eval on record: {card['dataset_version']} — "
              f"{card['ts']:.0f} epoch, all bars passed")
    if not args.yes:
        answer = input(
            f"flip active routing centroids to {args.version}? [y/N] "
        ).strip().lower()
        if answer not in ("y", "yes"):
            print("aborted; routing unchanged")
            return
    centroids.set_active_version(CONFIG_PATH, args.version)
    print(f"active_version = {args.version} (takes effect at next `kultivait serve` boot)")
    if args.version != "seeds-v0":
        print("rollback: kultivait centroids cutover --version seeds-v0")


def cmd_prune(args: argparse.Namespace) -> None:
    transcript = Path(args.file).read_text() if args.file else sys.stdin.read()
    result = build_gate(get_config()).distill(
        transcript, from_phase=args.from_phase, to_phase=args.to_phase
    )
    print(result.brief)
    print(
        f"\n--- pruned {result.tokens_before} -> {result.tokens_after} tokens "
        f"({100 * (1 - result.tokens_after / result.tokens_before):.0f}% composted, "
        f"recoverable: {result.compost_id})",
        file=sys.stderr,
    )


def cmd_escalations(args: argparse.Namespace) -> None:
    import datetime

    store = EscalationStore(ESCALATIONS_DIR)
    listed = store.list()
    if not listed:
        print("no escalations recorded — the local garden has been enough")
        return

    if not args.brief:
        for e in listed:
            when = datetime.datetime.fromtimestamp(e.ts).strftime("%m-%d %H:%M")
            print(f"{e.id}  {when}  wanted {e.requested_tier:<12}  {e.snippet}")
        print(f"\n{len(listed)} escalation(s). Distill one: kultivait escalations --brief [ID]")
        return

    config = get_config()
    target = args.id or listed[-1].id
    record = next(e for e in listed if e.id == target)
    transcript = render_transcript(store.load_messages(target))
    print(f"distilling {target} with {config.distill_model}...", file=sys.stderr)
    gate = build_gate(config, template=HANDOFF_PROMPT)
    result = gate.distill(transcript, from_phase="local", to_phase="cloud")
    print(f"# Escalation brief — take this to {recommended_target(record.requested_tier)}\n")
    print(result.brief)
    print(
        f"\n--- {result.tokens_before} -> {result.tokens_after} tokens · "
        f"full conversation recoverable: {target}",
        file=sys.stderr,
    )


def format_harvest(stats: dict) -> str:
    if stats["prompts"] == 0:
        return (
            "the harvest — nothing planted yet\n"
            "  start the proxy (kultivait serve) and route some work through it."
        )
    local_pct = round(100 * stats["local_prompts"] / stats["prompts"])
    notional_spent = stats.get("notional_spent_usd", stats.get("spent_usd", 0.0))
    metered_spent = stats.get("metered_spent_usd", 0.0)
    lines = [
        "the harvest — season to date",
        "",
        f"  prompts routed     {stats['prompts']}  ({local_pct}% local)",
        f"  local tokens       {stats['tokens_local']:,}",
        f"  spent              ${stats['spent_usd']:.2f}",
        f"  frontier baseline  ${stats['baseline_usd']:.2f}",
        f"  notional spent     ${notional_spent:.2f}",
        f"  metered cash out   ${metered_spent:.2f}",
        f"  kept in pocket     ${stats['saved_usd']:.2f}",
    ]
    cache = stats.get("cache")
    if cache and cache.get("dispatches", 0) > 0:
        hit_pct = round(100 * cache.get("cache_hit_rate", 0.0))
        cohorts = cache.get("cache_ttl_cohorts", {})
        cohort_txt = ", ".join(
            f"{k}: {v['dispatches']} dsp ${v['kept_via_cache_usd']:.4f}"
            for k, v in sorted(cohorts.items()))
        lines += [
            "",
            "  cache economics",
            f"    kept via cache     ${cache.get('kept_via_cache_usd', 0.0):.4f}",
            f"    hit rate           {hit_pct}%  ({cache.get('dispatches', 0)} cache-bearing dispatches)",
            f"    reads per write    {cache.get('cache_reads_per_write', 0.0):.1f}",
        ]
        if cohort_txt:
            lines.append(f"    ttl cohorts        {cohort_txt}")
    energy = stats.get("energy")
    if energy and energy.get("dispatches", 0) > 0 and energy.get("est_wh", 0) > 0:
        from kultivait.energy import sig2
        lines += [
            "",
            f"  energy (estimated · {energy.get('version', '?')})",
            f"    local dispatches     {energy['dispatches']}",
            f"    est. energy          {sig2(energy['est_wh'])} Wh",
        ]
        for gen, g in sorted(energy.get("by_generation", {}).items()):
            if g["dispatches"]:
                lines.append(
                    f"      {gen:<26} {sig2(g['est_wh'])} Wh  ({g['dispatches']} dsp)"
                )
    time_ledger = stats.get("time")
    if time_ledger and time_ledger.get("local_dispatches", 0) > 0:
        lines += ["", "  time ledger"]
        if time_ledger.get("has_reference"):
            paid = time_ledger.get("time_paid_min") or 0.0
            sign = "+" if paid >= 0 else ""
            lines.append(
                f"    ref {time_ledger.get('reference_version', '?')} — time paid vs ref {sign}{paid} min"
            )
        else:
            lines.append("    no reference table — local medians only")
        for band, b in time_ledger.get("bands", {}).items():
            if not b.get("dispatches"):
                continue
            ft = b.get("local_first_token_ms_median")
            tt = b.get("local_total_ms_median")
            ft_txt = f"first-token p50 {ft} ms" if ft is not None else "first-token —"
            tt_txt = f"total p50 {tt} ms" if tt is not None else "total —"
            ref = b.get("ref_first_token_ms")
            ref_txt = f" · ref first-token {ref} ms" if ref is not None else ""
            lines.append(f"    {band:<6} {b['dispatches']:>4} dsp  {ft_txt}  {tt_txt}{ref_txt}")
    by_gen = stats.get("by_generation")
    if by_gen:
        lines += ["", "  by generation (preprocess_model)"]
        for gen, g in sorted(by_gen.items()):
            cache_txt = ""
            if g["cache"]["dispatches"]:
                cache_txt = (f" | cache hit {g['cache']['cache_hit_rate']:.0%} "
                             f"kept ${g['cache']['kept_via_cache_usd']:.4f}")
            lines.append(f"    {gen:<28} {g['requests']:>4} req  kept ${g['saved_usd']:.2f}{cache_txt}")
    toll = stats.get("toll_activity")
    if toll and (
        toll.get("fired", 0) > 0
        or toll.get("answered", 0) > 0
        or toll.get("expired", 0) > 0
        or toll.get("skipped", 0) > 0
        or any(toll.get("preprocess_marks", {}).values())
        or bool(toll.get("route_choices"))
    ):
        toll_rate_pct = round(100 * toll.get("toll_rate", 0.0))
        lines += [
            "",
            "  toll activity",
            f"    tolls fired        {toll.get('fired', 0)}  ({toll_rate_pct}% toll rate)",
            f"    answered {toll.get('answered', 0)}, expired {toll.get('expired', 0)}, skipped {toll.get('skipped', 0)}",
        ]
        rcs = toll.get("route_choices", {})
        if rcs:
            lines.append("    route choices:")
            for choice, count in rcs.items():
                if count > 0:
                    lines.append(f"      {choice:<22} {count}")
        marks = toll.get("preprocess_marks", {})
        if marks and any(marks.values()):
            lines.append(
                f"    preprocessor marks  ok: {marks.get('ok', 0)}, skipped: {marks.get('skipped', 0)}, timeout: {marks.get('timeout', 0)}, fail: {marks.get('fail', 0)}"
            )

    esc = stats.get("escalations", {"count": 0, "recent": []})
    if esc["count"]:
        lines += ["", f"  {esc['count']} cloud-worthy prompt(s) served locally:"]
        for e in esc["recent"]:
            lines.append(f"    wanted {e['requested']}, served {e['served']}: {e['snippet']}")
        lines.append("    distill a handoff: kultivait escalations --brief")
    if stats.get("truncated_inputs"):
        lines += ["", f"  ⚠ {stats['truncated_inputs']} input(s) hit the context ceiling (raise num_ctx?)"]
    return "\n".join(lines)


# ---- ADR 0025: outcome labels + pull-only report ------------------------

_LABEL_KEYS = {"y": "accepted", "a": "accepted", "r": "retried", "e": "escalated", "w": "wrong_route"}


def _reconcile_pending_label(ledger: Ledger, pending_path: Path | None = None) -> None:
    """Apply a post-toll label stashed by `kultivait choose` to the newest
    matching-fingerprint row recorded after the toll was answered."""
    path = pending_path or PENDING_LABEL_PATH
    if not path.is_file():
        return
    try:
        pending = json.loads(path.read_text())
    except Exception:
        path.unlink(missing_ok=True)
        return
    fp, label, ts = pending.get("fingerprint"), pending.get("label"), pending.get("ts", 0)
    if not fp or not label:
        path.unlink(missing_ok=True)
        return
    match = None
    for idx, row in ledger.recent_rows(200):
        if row.get("fingerprint") == fp and row.get("ts", 0) >= ts:
            match = idx  # newest-last scan: keep the last match
    if match is not None:
        ledger.set_outcome_label(match, label)
        print(f"applied post-toll label → row {match}: {label}")
    elif time.time() - ts > 86400:
        print("stale post-toll label dropped (no matching dispatch within 24h)")
    else:
        print("post-toll label pending — no matching dispatch yet; re-run kultivait label")
        return
    path.unlink(missing_ok=True)


def cmd_label(args: argparse.Namespace, ledger_path: Path | None = None) -> None:
    from kultivait.privacy import OUTCOME_LABELS

    ledger = Ledger(Path(ledger_path) if ledger_path else LEDGER_PATH)
    _reconcile_pending_label(ledger)
    if args.last is not None:
        if not args.label:
            _fail("label", "--last needs a label (accepted | retried | escalated | wrong_route)")
        n = ledger.label_last(args.last, args.label)
        print(f"labeled {n} row(s) → {args.label}")
        return
    if args.row_index is not None:
        if args.clear:
            ledger.clear_outcome_label(args.row_index)
            print(f"cleared label on row {args.row_index}")
            return
        if not args.label:
            _fail("label", "row index needs a label (accepted | retried | escalated | wrong_route)")
        row = ledger.set_outcome_label(args.row_index, args.label)
        print(f"row {args.row_index} ({row.get('tier')}) labeled → {args.label}")
        return
    rows = ledger.recent_rows(10)
    if not rows:
        print("no dispatches recorded yet — the ledger fills as the proxy serves")
        return
    print(f"{'row':>4}  {'tier':<24} {'egress':<7} {'label':<12} prompt")
    for idx, row in rows:
        snippet = (row.get("snippet") or "").replace("\n", " ")[:38]
        label = row.get("outcome_label") or "—"
        egress = "cloud" if not row.get("local") else "local"
        print(f"{idx:>4}  {str(row.get('tier')):<24} {egress:<7} {label:<12} {snippet}")
    print("\nlabel one:  kultivait label <row> <accepted|retried|escalated|wrong_route>")
    print("batch:      kultivait label --last 5 accepted    ·    clear: kultivait label <row> --clear")


def _fail(cmd: str, message: str) -> None:
    print(f"error: {message}", file=sys.stderr)
    raise SystemExit(2)


_EXPORT_FIELDS = (
    "ts", "tier", "local", "cloud_egress", "outcome_label", "policy_version",
    "repo_hash", "candidate_tiers", "override", "margin", "verdict",
    "route_choice", "toll", "fallback_reason", "preprocess_mark",
    "latency_s", "first_token_ms", "tokens_in", "tokens_out",
    "est_wh", "energy_model", "cost_usd", "notional_usd",
)


def cmd_report(args: argparse.Namespace, ledger_path: Path | None = None) -> None:
    """ADR 0025 pull-only report. The export is a scrubbed LOCAL file the
    operator sends themselves — no transmit code path exists anywhere."""
    from kultivait import privacy
    from kultivait import cohort as cohort_mod

    # lifecycle first: purge flags operate on the cohort dir and return
    if getattr(args, "purge_repo", None):
        cohort_dir = Path(args.cohort) if getattr(args, "cohort", None) else Path.cwd()
        removed = cohort_mod.purge_partner_exports(args.purge_repo, cohort_dir)
        print(f"partner exit: removed {len(removed)} export file(s): {', '.join(removed) or '(none)'}")
        print("deletions logged to ~/.kultivait/export_deletions.jsonl")
        return
    if getattr(args, "purge_older_than", None) is not None:
        cohort_dir = Path(args.cohort) if getattr(args, "cohort", None) else Path.cwd()
        removed = cohort_mod.purge_older_exports(cohort_dir, args.purge_older_than)
        print(f"post-memo cleanup: removed {len(removed)} export file(s) older than "
              f"{args.purge_older_than}d: {', '.join(removed) or '(none)'}")
        print("deletions logged to ~/.kultivait/export_deletions.jsonl")
        return
    if getattr(args, "cohort", None):
        rows, files = cohort_mod.load_cohort(args.cohort)
        if not rows:
            print("no dispatch rows found in the cohort sources", file=sys.stderr)
            raise SystemExit(1)
        report = cohort_mod.cohort_report(rows, sources=files)
        if args.json:
            print(json.dumps(report, indent=2))
        else:
            print(cohort_mod.format_cohort_report(report))
        return

    ledger = Ledger(Path(ledger_path) if ledger_path else LEDGER_PATH)
    rows = ledger.read_rows()
    if not args.export:
        labeled = sum(1 for r in rows if r.get("outcome_label"))
        egress = sum(1 for r in rows if r.get("cloud_egress"))
        by_label: dict = {}
        for r in rows:
            if r.get("outcome_label"):
                by_label[r["outcome_label"]] = by_label.get(r["outcome_label"], 0) + 1
        print(f"route outcomes: {len(rows)} dispatches · {labeled} labeled · {egress} cloud-egress")
        for label, n in sorted(by_label.items()):
            print(f"  {label:<12} {n}")
        print("export: kultivait report --export [--include-snippets]")
        return

    out_path = Path(args.out) if args.out else Path.cwd() / f"kultivait-report-{time.strftime('%Y%m%d')}.jsonl"
    included_snippets = refused = 0
    with out_path.open("w") as f:
        for row in rows:
            entry = {k: row[k] for k in _EXPORT_FIELDS if k in row}
            if args.include_snippets and "snippet" in row:
                snippet = row["snippet"]
                if privacy.contains_secret_shape(snippet):
                    refused += 1
                    privacy.record_redaction(
                        {"ts": time.time(), "reason": "secret_shape", "policy_version": privacy.POLICY_VERSION}
                    )
                else:
                    entry["snippet"] = snippet
                    included_snippets += 1
            # fingerprint, snippet (default), escalation ids: never exported
            f.write(json.dumps(entry) + "\n")
    print(f"wrote {len(rows)} scrubbed rows → {out_path}")
    if args.include_snippets:
        print(f"snippets: {included_snippets} included · {refused} refused (secret-shape) — refusals logged to ~/.kultivait/redactions.jsonl")
    else:
        print("snippets: none (default) — rerun with --include-snippets to opt in")
    print("pull-only: this file never transmits itself; share it yourself if you choose to.")


def cmd_egress(args: argparse.Namespace) -> None:
    from kultivait import egress, privacy

    if args.posture:
        if args.answer:
            pending = egress.load_pending()
            if not pending:
                print("no pending egress asks — nothing to answer")
                return
            repo_hash = sorted(pending, key=lambda r: pending[r])[-1]
            egress.set_repo_posture(repo_hash, args.posture)
            egress.clear_pending(repo_hash)
            print(f"answered pending ask: repo {repo_hash} → {args.posture}")
            return
        if args.repo:
            egress.set_repo_posture(args.repo, args.posture)
            print(f"repo {args.repo} → {args.posture}")
            return
        if args.global_:
            egress.set_global_posture(args.posture)
            print(f"global default → {args.posture}")
            return
        _fail("egress", "a posture needs --repo HASH, --global, or --answer")
        return

    policy = egress.load_policy()
    this_repo = privacy.repo_hash_for(Path.cwd(), privacy.ensure_install_salt(CONFIG_PATH))
    print(f"global default: {policy.get('global', egress.GLOBAL_DEFAULT)}")
    print(f"this repo hashes to: {this_repo}  (posture: "
          f"{policy.get('repos', {}).get(this_repo, '→ global default')})")
    repos = policy.get("repos", {})
    if repos:
        print("repo postures:")
        for repo_hash, posture in sorted(repos.items()):
            print(f"  {repo_hash}  {posture}")
    pending = egress.load_pending()
    if pending:
        print("pending asks (first frontier route degraded locally until answered):")
        for repo_hash, ts in sorted(pending.items(), key=lambda kv: kv[1]):
            print(f"  {repo_hash}  asked {time.strftime('%Y-%m-%d %H:%M', time.localtime(ts))}")
        print("answer: kultivait egress allow|block --answer")
    else:
        print("no pending asks")
    print("set: kultivait egress <block|ask|allow> --repo HASH | --global")


def cmd_harvest(args: argparse.Namespace) -> None:
    stats = Ledger(LEDGER_PATH).harvest()
    if args.json:
        print(json.dumps(stats, indent=2))
    else:
        print(format_harvest(stats))


def cmd_distill_corpus(args: argparse.Namespace) -> None:
    """D1 demo surface: materialize the anchor set + held-out roster from a
    harvest directory (default: the live ~/.kultivait)."""
    from kultivait.distill import dry_run_report

    report = dry_run_report(Path(args.harvest_dir))
    print(json.dumps(report, indent=2))


def cmd_distill_generate(args: argparse.Namespace) -> None:
    """D2: run the dual-teacher generator. --live dispatches real CLI teachers
    (subscription; ledger-tagged); without it the command refuses — synthetic
    training data comes from teachers, never silently from a stub."""
    from kultivait.distill.corpus import load_harvest, split_heldout, write_corpus
    from kultivait.distill.generator import generate_corpus, real_teacher_fns

    if not args.live:
        print("refusing to generate without --live: teacher dispatches are real "
              "(subscription CLIs, ledger-tagged). Re-run with --live.")
        return
    entries, escalations = load_harvest(Path(args.harvest_dir))
    from kultivait.distill.corpus import extract_anchors
    seeds, heldout = split_heldout(extract_anchors(entries, escalations, []))
    if not seeds:
        print("no seed anchors in the harvest (escalation pool empty)")
        return
    fns = real_teacher_fns(
        judge_cli=args.judge_cli, rewriter_cli=args.rewriter_cli,
        judge_model=getattr(args, "judge_model", None) or None,
        vary_model=getattr(args, "vary_model", None) or None,
    )
    rng = random.Random(args.seed)

    def ledger_tag(**entry):
        ledger = Ledger(LEDGER_PATH)
        ledger.record(**entry)

    report = generate_corpus(
        seeds, vary_fn=fns["vary_fn"], label_fn=fns["label_fn"],
        rewrite_fn=fns["rewrite_fn"], target_pairs=args.target_pairs, rng=rng,
        ledger_record=ledger_tag,
    )
    out = Path(args.out_dir)
    n_valid = max(1, len(report.pairs) // 6) if len(report.pairs) > 1 else 0
    split = len(report.pairs) - n_valid
    write_corpus(report.pairs[:split], report.pairs[split:], out, heldout=heldout)
    print(json.dumps({"out_dir": str(out), "pairs": len(report.pairs),
                      "stats": report.stats}, indent=2))


def cmd_distill_train(args: argparse.Namespace) -> None:
    """D3: train a QLoRA adapter on a corpus under the resource ladder."""
    from kultivait.distill.trainer import BASES, train

    if args.base not in BASES:
        print(f"unknown base {args.base!r}; known: {sorted(BASES)}")
        return
    adapter = Path(args.adapter_path) if args.adapter_path else (
        KULTIVAIT_HOME / "distill-adapters" / args.base.replace(":", "-"))
    report = train(args.base, Path(args.corpus_dir), iters=args.iters, epochs=args.epochs,
                   adapter_path=adapter, resume=args.resume)
    print(report.to_json())
    if report.status != "ok":
        raise SystemExit(1)


def cmd_distill_export(args: argparse.Namespace) -> None:
    """D4: fuse a trained adapter and register the distillate with Ollama."""
    from kultivait.distill.export import export_distillate

    report = export_distillate(args.base, Path(args.adapter_path),
                               out_root=Path(args.out_root), generation=args.generation,
                               quantize=None if args.no_quantize else "q4_K_M")
    print(report.to_json())
    if report.status != "ok" or not report.registered:
        raise SystemExit(1)


def cmd_cutover(args: argparse.Namespace) -> None:
    """D7: the human flip — rewrite [distill] model after gate-passing shadow
    evidence. Never automatic; confirmation required; rollback printed."""
    from dataclasses import replace as _replace

    from kultivait.distill.shadow import shadow_summary

    config_path = Path(args.config) if args.config else CONFIG_PATH
    config = load_config(config_path) if config_path.exists() else Config()
    current = config.distill.model
    if args.model == current:
        print(f"[distill] model is already {current!r}; nothing to do.")
        return

    summary = shadow_summary()
    if not summary["cutover_ready"]:
        print(json.dumps(summary, indent=2))
        print(f"\nWARNING: cutover criteria not met "
              f"({'; '.join(summary['reasons'])}). "
              "The shadow evidence is thin — flip anyway only with judgment.")
    else:
        print(json.dumps(summary, indent=2))
        print("\ncutover criteria MET.")

    if not args.yes:
        answer = input(
            f"\nFlip the live preprocessor from {current!r} to {args.model!r}? [y/N] "
        )
        if answer.strip().lower() != "y":
            print("aborted — no changes written.")
            return

    new_config = _replace(config, distill=_replace(
        config.distill, model=args.model))
    save_config(new_config, config_path)
    print(f"\ncutover complete: [distill] model = {args.model!r}")
    print(f"rollback: kultivait cutover --model {current} --config {config_path}")
    print("rollback is instant — the seat resolves per call; "
          "the next request serves the reverted model.")


def cmd_hook_loopback(args: argparse.Namespace) -> None:
    """Z4 (#122): generate OS-level loopback redirection config (review-only)."""
    from kultivait.hook.loopback import full_setup_guide

    port = args.port or get_config().port
    guide = full_setup_guide(port=port)

    if args.generate_hosts:
        print(guide["hosts"])
        return
    if args.generate_pf:
        print(guide["pf_rules"])
        return
    if args.generate_uninstall:
        print(guide["uninstall"])
        return
    if args.generate_cert:
        print(guide["cert_instructions"])
        return

    # full guide
    print(guide["hosts"])
    print()
    print(guide["pf_rules"])
    print()
    print(guide["cert_instructions"])
    print()
    print(guide["uninstall"])
    print()
    print(guide["trade_offs"])


def cmd_hook_ide(args: argparse.Namespace) -> None:
    """Z3 (#121): IDE auto-patcher — detect + patch IDE configs."""
    from kultivait.hook.ide import detect_all, patch_ide, restore_ide

    host = args.host or "127.0.0.1"
    port = args.port or get_config().port
    base = f"http://{host}:{port}"

    detected = detect_all()
    if not detected:
        print("no supported IDEs detected (cursor, vscode, windsurf)")
        return

    # filter by --ide if given
    if args.ide and args.ide != "all":
        filtered = {k: v for k, v in detected.items() if k == args.ide}
        if not filtered:
            print(f"--ide {args.ide}: not installed or not detected")
            return
        detected = filtered

    print(f"detected: {', '.join(detected.keys())}")
    for ide, path in detected.items():
        if args.restore:
            if restore_ide(path):
                print(f"  {ide}: restored from backup")
            else:
                print(f"  {ide}: no backup found")
            continue

        result = patch_ide(ide, path, base, dry_run=args.dry_run)
        if result.get("note"):
            print(f"  {ide}: {result['note']}")
        elif result["dry_run"]:
            print(f"  {ide} [dry-run] would set: {', '.join(result['keys_set'])}")
        elif result["patched"]:
            print(f"  {ide}: patched {', '.join(result['keys_set'])} (backup: {result['backup']})")
        else:
            print(f"  {ide}: already routed (no change needed)")


def cmd_hook(args: argparse.Namespace) -> None:
    """Z2 (#120): the shell integration — export/unset lines for eval."""
    host = args.host or "127.0.0.1"
    port = args.port or get_config().port
    base = f"http://{host}:{port}"
    shell = args.shell

    def _export(key, val):
        if shell == "fish":
            print(f'set -gx {key} "{val}"')
        else:
            print(f'export {key}="{val}"')

    def _unset(key):
        if shell == "fish":
            print(f"set -e {key}")
        else:
            print(f"unset {key}")

    if args.check:
        cur_base = os.environ.get("OPENAI_BASE_URL", "")
        cur_a = os.environ.get("ANTHROPIC_BASE_URL", "")
        ok = cur_base == f"{base}/v1" and cur_a == base
        print(f"OPENAI_BASE_URL={cur_base or '(unset)'}")
        print(f"ANTHROPIC_BASE_URL={cur_a or '(unset)'}")
        print(f"expected: {base}")
        print("hooked: yes" if ok else "hooked: no (run: eval \"$(kultivait hook)\")")
        return

    if args.unset:
        _unset("OPENAI_BASE_URL")
        _unset("ANTHROPIC_BASE_URL")
        _unset("OPENAI_API_KEY")
        _unset("ANTHROPIC_API_KEY")
        return

    _export("OPENAI_BASE_URL", f"{base}/v1")
    _export("ANTHROPIC_BASE_URL", base)
    _export("OPENAI_API_KEY", "kultivait")
    _export("ANTHROPIC_API_KEY", "kultivait")


def cmd_run(args: argparse.Namespace) -> None:
    """Z1 (#119): transparent process wrapper — inject proxy env vars and
    execute the child command. kultivait's own CLI dispatches strip these
    vars (PROXY_ENV_STRIP), so no recursion."""
    import shlex
    import signal
    import subprocess

    if not args.command:
        print("usage: kultivait run [--host H] [--port P] -- <command...>", file=sys.stderr)
        raise SystemExit(2)

    host = args.host or "127.0.0.1"
    port = args.port or get_config().port
    base = f"http://{host}:{port}"

    env = dict(os.environ)
    env["OPENAI_BASE_URL"] = f"{base}/v1"
    env["ANTHROPIC_BASE_URL"] = base
    # some tools require a non-empty key; kultivait's proxy ignores it
    env.setdefault("OPENAI_API_KEY", "kultivait")
    env.setdefault("ANTHROPIC_API_KEY", "kultivait")

    cmd = list(args.command)
    if cmd and cmd[0] == "--":
        cmd = cmd[1:]  # strip the argparse REMAINDER separator
    try:
        proc = subprocess.Popen(cmd, env=env)
    except FileNotFoundError:
        print(f"kultivait run: command not found: {cmd[0]}", file=sys.stderr)
        raise SystemExit(127)

    # forward terminal signals to the child
    def _fwd(signum, _frame):
        proc.send_signal(signum)

    old_int = signal.signal(signal.SIGINT, _fwd)
    old_term = signal.signal(signal.SIGTERM, _fwd)
    try:
        rc = proc.wait()
    finally:
        signal.signal(signal.SIGINT, old_int)
        signal.signal(signal.SIGTERM, old_term)
    raise SystemExit(rc)


def cmd_dashboard(args: argparse.Namespace) -> None:
    """V5 (#110): the one-command dashboard — health-check serve, open the browser.

    Attaches to a running instance if one answers; otherwise starts serve
    in the background first. --no-open prints the URL headless-safe.
    """
    import subprocess
    import time as _time
    import webbrowser

    host = args.host or "127.0.0.1"
    port = args.port or get_config().port
    url = f"http://{host}:{port}/dashboard"

    def _alive() -> bool:
        try:
            import httpx
            r = httpx.get(f"http://{host}:{port}/api/dashboard/summary", timeout=2)
            return r.status_code == 200
        except Exception:  # noqa: BLE001 - any failure means not alive
            return False

    if not _alive():
        print(f"no serve at :{port} — starting one…", file=sys.stderr)
        proc = subprocess.Popen(
            [sys.executable, "-m", "uvicorn",
             "kultivait.server:create_app_factory", "--factory",
             "--host", host, "--port", str(port)],
            start_new_session=True,
        )
        for _ in range(20):
            _time.sleep(0.5)
            if _alive():
                break
        else:
            print(f"serve did not come up (pid {proc.pid}); "
                  f"try 'kultivait serve' manually, then browse {url}",
                  file=sys.stderr)
            return

    print(f"dashboard: {url}")
    if not args.no_open:
        webbrowser.open(url)


def cmd_distill_status(args: argparse.Namespace) -> None:
    """S4 (#104): the distillate registry dashboard — generations, seats,
    footprints, gen-3 readiness at a glance."""
    import subprocess as _sp
    import tomllib as _toml

    registry_path = KULTIVAIT_HOME / "models" / "distillates.json"
    registry = {}
    if registry_path.exists():
        registry = json.loads(registry_path.read_text())

    config = get_config()
    d = config.distill

    # ollama footprints (best-effort; graceful when the server is down)
    footprints: dict = {}
    try:
        r = _sp.run(["ollama", "list"], capture_output=True, text=True, timeout=5)
        for line in r.stdout.splitlines()[1:]:
            parts = line.split()
            if parts:
                footprints[parts[0]] = {"size": parts[2] if len(parts) > 2 else "?",
                                        "tag": parts[1] if len(parts) > 1 else "?"}
    except Exception:  # noqa: BLE001 - the dashboard must render without ollama
        pass

    entries = []
    for name, spec in sorted(registry.items(),
                              key=lambda kv: (kv[1].get("generation", 0), kv[0])):
        seat = "retired"
        if name == d.model:
            seat = "ACTIVE (preprocessor)"
        elif name == d.shadow_model:
            seat = f"SHADOW (mode={d.shadow_mode}, rate={d.shadow_sample_rate})"
        fp = footprints.get(f"{name}:latest", footprints.get(name, {}))
        entries.append({
            "name": name, "generation": spec.get("generation"),
            "base": spec.get("base"), "quantize": spec.get("quantize"),
            "registered": spec.get("registered"), "seat": seat,
            "ollama_size": fp.get("size", "not in ollama"),
            "fused_path": spec.get("fused_path"),
        })

    summary = {"active_seat": d.model, "shadow_seat": d.shadow_model,
               "shadow_mode": d.shadow_mode, "shadow_sample_rate": d.shadow_sample_rate,
               "distillates": entries}

    if getattr(args, "json", False):
        print(json.dumps(summary, indent=2))
        return

    lines = [
        "distillate registry",
        "",
        f"  active preprocessor     {d.model}",
        f"  shadow                  {d.shadow_model or '(none)'}  "
        f"(mode={d.shadow_mode}, rate={d.shadow_sample_rate})",
        "",
        f"  {'DISTILLATE':<30} {'GEN':>3} {'QUANT':>7} {'SIZE':>9}  SEAT",
        f"  {'-'*30} {'-'*3} {'-'*7} {'-'*9}  {'-'*24}",
    ]
    for e in entries:
        lines.append(f"  {e['name']:<30} {e['generation']:>3} {e['quantize'] or '?':>7} "
                     f"{e['ollama_size']:>9}  {e['seat']}")
    lines.append("")
    print("\n".join(lines))


def cmd_shadow_probe(args: argparse.Namespace) -> None:
    """S2 (#102): synthetic replay across the contested corpus to accumulate
    shadow telemetry without waiting for live traffic."""
    from kultivait.distill.shadow import run_shadow_probe
    from kultivait.server import _default_preprocess_generate_for

    config = get_config()
    d = config.distill
    if not d.shadow_model:
        print("no shadow model configured: set [distill] shadow_model first.")
        return
    if d.shadow_mode != "on":
        print(f"shadow mode is '{d.shadow_mode}': the probe works regardless "
              "(it dispatches directly), but live shadowing stays off.")

    try:
        generate = _default_preprocess_generate_for(
            chat_base_url=config.chat_base_url,
            model=config.distill_model,
            num_ctx=config.num_ctx,
        )
    except TypeError:
        generate = _default_preprocess_generate_for()
    result = run_shadow_probe(
        band=args.band, n=args.n,
        shadow_model=d.shadow_model, incumbent_model=d.model,
        generate=generate,
    )
    if getattr(args, "json", False):
        print(json.dumps(result, indent=2))
    else:
        print(f"shadow probe: {result['tasks_probed']} {result['band']}-band prompts "
              f"replayed | incumbent {result['incumbent_model']} vs shadow "
              f"{result['shadow_model']} | rows appended to ~/.kultivait/shadow.jsonl")
        print("inspect: kultivait shadow")


def cmd_shadow(args: argparse.Namespace) -> None:
    """S1 (#101): the enriched shadow read — latency deltas, parse validity,
    the calibration-correction read, the decomposed #73 readiness."""
    from kultivait.distill.shadow import shadow_summary

    s = shadow_summary(Path(args.log) if args.log else None)
    if getattr(args, "json", False):
        print(json.dumps(s, indent=2))
        return
    lines = [
        "shadow observatory",
        "",
        f"  samples             {s['n']}  (models: {', '.join(s['models']['shadow']) or 'none'})",
        f"  agreement           {s['agreement']:.1%}  | anomalies {s['anomalies']}",
        f"  parse validity      {s.get('parse_validity', 0):.1%}",
        "",
        "  latency",
        f"    incumbent         p50 {s['latency']['incumbent_p50_s']:.1f}s  p90 {s['latency']['incumbent_p90_s']:.1f}s",
        f"    shadow            p50 {s['latency']['shadow_p50_s']:.1f}s  p90 {s['latency']['shadow_p90_s']:.1f}s",
        f"    delta             p50 {s['latency']['delta_p50_s']:+.1f}s  p90 {s['latency']['delta_p90_s']:+.1f}s"
        "  (negative = shadow faster)",
        "",
        "  calibration",
    ]
    for pair, n in sorted(s["calibration"]["verdict_pairs"].items(), key=lambda kv: -kv[1]):
        lines.append(f"    {pair:<30} {n}")
    lines.append(f"    corrections (inc:frontier->shadow:contested): "
                 f"{s['calibration']['calibration_corrections']} "
                 f"({s['calibration']['correction_rate']:.1%})")
    lines += ["", "  cutover readiness (#73 decomposed)"]
    for arm, d in s["readiness_arms"].items():
        mark = "PASS" if d["pass"] else "FAIL"
        lines.append(f"    {'PASS' if d['pass'] else 'FAIL'}  {arm:<38} {d['value']} (bar: {d['bar']})")
    ready = all(a["pass"] for a in s["readiness_arms"].values())
    lines += ["", f"  READY: {'YES' if ready else 'NOT YET'} — {s['instruction']}", ""]
    print("\n".join(lines))


def cmd_distill_eval(args: argparse.Namespace) -> None:
    """D5: run the held-out gate eval on a model through the production
    generate path (probe #52's discovery: raw-chat framing lies)."""
    from kultivait.distill.eval import run_gates
    from kultivait.server import _default_preprocess_generate_for

    heldout_path = Path(args.heldout)
    cases = [json.loads(line) for line in heldout_path.read_text().splitlines() if line.strip()]
    if not cases:
        print(f"no held-out cases in {heldout_path}")
        raise SystemExit(1)
    # prompts live in the roster's `prompt` field when exported with them, else
    # the D1 roster carries ids only — the eval needs prompt+label pairs
    if not all(c.get("prompt") and (c.get("label") or c.get("tier")) for c in cases):
        print("held-out file must carry prompt + label/tier per case")
        raise SystemExit(1)

    config = get_config()
    try:
        generate = _default_preprocess_generate_for(
            chat_base_url=config.chat_base_url,
            model=config.distill_model,
            num_ctx=config.num_ctx,
        )
    except TypeError:
        generate = _default_preprocess_generate_for()
    incumbent = None
    if args.incumbent:
        from kultivait.distill.eval import run_gates as _rg
        incumbent = _rg(cases, generate, model=args.incumbent_model)
    report = run_gates(
        cases, generate, model=args.model,
        incumbent_agreement=(incumbent.gates["agreement"] if incumbent else None),
        incumbent_latency_p50_s=(incumbent.gates["latency_p50_s"] if incumbent else None),
    )
    print(report.to_json())
    if not report.passed:
        raise SystemExit(1)


def cmd_eval(args: argparse.Namespace) -> None:
    if getattr(args, "routing", False):
        from kultivait import routing_eval

        dataset_path = Path(args.dataset) if getattr(args, "dataset", None) else (
            Path(__file__).resolve().parent.parent.parent / "evals" / "routing_v1.jsonl"
        )
        dataset = routing_eval.load_dataset(dataset_path)
        config = get_config()
        router = build_router(config)
        embed_fn = lambda text: _embed_batch(config, [text])[0]
        backends_map = build_backends(config)
        order = router.capability_order
        local_flags = {t: bool(getattr(b, "local", False)) for t, b in backends_map.items()}
        from kultivait import egress as egress_mod

        # The eval pins the unconditional secret guard + routing bars; repo
        # posture is operator state, so the wrapper evaluates under an
        # allow-posture (posture behavior is unit/integration-tested)
        eval_policy = {"global": "allow", "repos": {}}

        def classify(prompt):
            decision = router.classify(embed_fn(prompt))
            tier, _ = egress_mod.enforce_prompt_policy(
                prompt, decision.tier,
                capability_order=order, local_flags=local_flags,
                policy=eval_policy,
            )
            return tier, decision.escalated, decision.margin

        scorecard = routing_eval.run_eval(
            dataset,
            classify=classify,
            capability_order=order,
            local_flags=local_flags,
            supports_tools={t: bool(getattr(b, "supports_tools", False)) for t, b in backends_map.items()},
            length_rule_cap=config.length_rule_max_tokens,
        )
        routing_eval.save_scorecard(scorecard)
        if args.json:
            print(json.dumps(scorecard, indent=2))
        else:
            print(routing_eval.format_scorecard(scorecard))
            print(f"\n  scorecard saved → {routing_eval.SCORECARD_PATH} "
                  "(the centroid cutover guard reads it)")
        if not scorecard["passed"]:
            raise SystemExit(1)
        return

    from kultivait.capability_eval import (
        format_eval_summary,
        load_corpus,
        run_capability_eval,
    )

    config = get_config()
    backends = build_backends(config)
    if not backends:
        print("no backends configured for capability eval.", file=sys.stderr)
        return

    targets = [args.target] if getattr(args, "target", None) else None
    efforts = [args.effort] if getattr(args, "effort", None) else None
    corpus_path = Path(args.corpus) if getattr(args, "corpus", None) else None
    artifacts_dir = Path(args.artifacts_dir) if getattr(args, "artifacts_dir", None) else Path(".kultivait/eval_artifacts")
    ledger = Ledger(LEDGER_PATH)

    summary = run_capability_eval(
        backends=backends,
        targets=targets,
        efforts=efforts,
        corpus=load_corpus(corpus_path) if corpus_path else None,
        artifacts_dir=artifacts_dir,
        ledger=ledger,
    )
    if getattr(args, "json", False):
        print(json.dumps(summary, indent=2))
    else:
        print(format_eval_summary(summary))


def _require_subcommand(group: argparse.ArgumentParser):
    """Handler for a bare group invocation (`kultivait distill`).

    A group parser only gets a `func` from its subcommands, so without this the
    dispatch in `main()` trips over a missing attribute. Print the group's own
    help and exit with argparse's usage-error code instead.
    """

    def _handler(_args: argparse.Namespace) -> None:
        group.print_help()
        raise SystemExit(2)

    return _handler


def main(argv: list | None = None) -> None:
    parser = argparse.ArgumentParser(prog="kultivait")
    sub = parser.add_subparsers(dest="command", required=True)

    init = sub.add_parser("init", help="survey this machine and write config")
    init.add_argument(
        "--no-setup", action="store_true", help="never offer to install or download anything"
    )
    init.add_argument(
        "--setup",
        action="store_true",
        help="reopen the setup screen even if onboarding is complete",
    )
    init.set_defaults(func=cmd_init)

    serve = sub.add_parser("serve", help="run the routing proxy")
    serve.add_argument("--port", type=int, default=None)
    serve.set_defaults(func=cmd_serve)

    route = sub.add_parser("route", help="classify a prompt without executing it")
    route.add_argument("prompt")
    route.set_defaults(func=cmd_route)

    prune = sub.add_parser("prune", help="distill a transcript into a handoff brief")
    prune.add_argument("file", nargs="?", help="transcript file (default: stdin)")
    prune.add_argument("--from", dest="from_phase", default="previous")
    prune.add_argument("--to", dest="to_phase", default="next")
    prune.set_defaults(func=cmd_prune)

    esc = sub.add_parser(
        "escalations", help="list cloud-worthy prompts served locally; distill a handoff brief"
    )
    esc.add_argument("id", nargs="?", help="escalation id (default: most recent)")
    esc.add_argument("--brief", action="store_true", help="distill a paste-ready brief")
    esc.set_defaults(func=cmd_escalations)

    label_cmd = sub.add_parser(
        "label", help="inspect recent dispatches and tag route outcomes (ADR 0025)"
    )
    label_cmd.add_argument("row_index", nargs="?", type=int, help="1-based row from the list below")
    label_cmd.add_argument(
        "label", nargs="?",
        choices=["accepted", "retried", "escalated", "wrong_route"],
        help="outcome label (accepted | retried | escalated | wrong_route)",
    )
    label_cmd.add_argument("--last", type=int, metavar="N", help="label the newest N unlabeled rows")
    label_cmd.add_argument("--clear", action="store_true", help="clear this row's label")
    label_cmd.set_defaults(func=cmd_label)

    report_cmd = sub.add_parser(
        "report", help="design-partner report (pull-only: writes a local file, never transmits)"
    )
    report_cmd.add_argument("--export", action="store_true", help="write the scrubbed JSONL export")
    report_cmd.add_argument("--out", help="output path (default: kultivait-report-<date>.jsonl)")
    report_cmd.add_argument(
        "--include-snippets",
        action="store_true",
        help="opt in to including prompt snippets (secret-bearing text is always refused)",
    )
    report_cmd.add_argument("--cohort",
                            help="aggregate partner exports: a JSONL file or a directory of them")
    report_cmd.add_argument("--purge-repo", metavar="HASH",
                            help="partner exit: delete this repo's export files from --cohort DIR")
    report_cmd.add_argument("--purge-older-than", type=int, metavar="DAYS",
                            help="post-memo cleanup: delete cohort exports older than DAYS (default 90)")
    report_cmd.add_argument("--json", action="store_true", help="machine-readable output")
    report_cmd.set_defaults(func=cmd_report)

    egress_cmd = sub.add_parser(
        "egress", help="inspect and set cloud-egress postures (block|ask|allow)"
    )
    egress_cmd.add_argument(
        "posture", nargs="?", choices=["block", "ask", "allow"],
        help="posture to set (omit to inspect)",
    )
    egress_cmd.add_argument("--repo", help="repo hash to scope the posture to")
    egress_cmd.add_argument("--global", dest="global_", action="store_true",
                            help="set the global default posture")
    egress_cmd.add_argument("--answer", action="store_true",
                            help="apply the posture to the newest pending ask")
    egress_cmd.set_defaults(func=cmd_egress)

    harvest = sub.add_parser("harvest", help="show cumulative savings")
    harvest.add_argument("--json", action="store_true", help="machine-readable output")
    harvest.set_defaults(func=cmd_harvest)

    distill = sub.add_parser("distill", help="distillation pipeline operations")
    distill_sub = distill.add_subparsers(dest="distill_cmd")
    # bare 'kultivait distill' has no subcommand to supply a handler
    distill.set_defaults(func=_require_subcommand(distill))
    corpus_cmd = distill_sub.add_parser("corpus", help="assemble the corpus from the harvest")
    corpus_cmd.add_argument("--dry-run", action="store_true",
                            help="print anchors, strata, and the held-out roster")
    corpus_cmd.add_argument("--harvest-dir", default=str(KULTIVAIT_HOME),
                            help="harvest directory (default ~/.kultivait)")
    corpus_cmd.set_defaults(func=cmd_distill_corpus)
    gen_cmd = distill_sub.add_parser("generate", help="run the dual-teacher synthetic generator")
    gen_cmd.add_argument("--live", action="store_true",
                         help="dispatch real CLI teachers (subscription; ledger-tagged)")
    gen_cmd.add_argument("--target-pairs", type=int, default=1500,
                         help="target corpus size (strata-exact quotas)")
    gen_cmd.add_argument("--out-dir", default=str(KULTIVAIT_HOME / "distill-corpus"),
                         help="output directory for train/valid JSONL + sidecars")
    gen_cmd.add_argument("--harvest-dir", default=str(KULTIVAIT_HOME),
                         help="harvest directory for seed anchors")
    gen_cmd.add_argument("--judge-cli", default="opencode", help="judge teacher CLI (neutral family)")
    gen_cmd.add_argument("--rewriter-cli", default="claude", help="rewriter teacher CLI")
    gen_cmd.add_argument("--judge-model", default="x-ai/grok-4.6",
                         help="neutral-family API judge model via OpenRouter (the tier labels; "
                              "default per the ADR 0016 amendment)")
    gen_cmd.add_argument("--vary-model", default="qwen3:14b",
                         help="local model drafting variations (executor work, free)")
    gen_cmd.add_argument("--seed", type=int, default=42, help="rng seed")
    gen_cmd.set_defaults(func=cmd_distill_generate)
    train_cmd = distill_sub.add_parser("train", help="train a QLoRA adapter (resource ladder enforced)")
    train_cmd.add_argument("--base", required=True,
                           help="base key (qwen3.5:4b | llama-3.2-3b-instruct)")
    train_cmd.add_argument("--corpus-dir", required=True, help="corpus directory (train.jsonl)")
    train_cmd.add_argument("--iters", type=int, default=120)
    train_cmd.add_argument("--epochs", type=int, default=1)
    train_cmd.add_argument("--adapter-path", default=None, help="adapter output directory")
    train_cmd.add_argument("--resume", action="store_true", help="resume from the adapter checkpoint")
    train_cmd.set_defaults(func=cmd_distill_train)
    export_cmd = distill_sub.add_parser("export", help="fuse an adapter & register with Ollama")
    export_cmd.add_argument("--base", required=True, help="base key the adapter was trained on")
    export_cmd.add_argument("--adapter-path", required=True, help="trained adapter directory")
    export_cmd.add_argument("--out-root", default=str(KULTIVAIT_HOME / "distillates"),
                            help="distillate output root (fused model + Modelfile + registry)")
    export_cmd.add_argument("--generation", type=int, default=None,
                            help="explicit generation (default: monotonic registry + 1)")
    export_cmd.add_argument("--no-quantize", action="store_true",
                            help="skip quantize-at-import (default q4_K_M)")
    export_cmd.set_defaults(func=cmd_distill_export)
    status_cmd = distill_sub.add_parser("status", help="distillate registry dashboard")
    status_cmd.add_argument("--json", action="store_true", help="machine-readable output")
    status_cmd.set_defaults(func=cmd_distill_status)
    dash_cmd = sub.add_parser("dashboard", help="open the web dashboard")
    dash_cmd.add_argument("--host", default="127.0.0.1")
    dash_cmd.add_argument("--port", type=int, default=None, help="default: the serve config port")
    dash_cmd.add_argument("--no-open", action="store_true", help="print the URL without opening a browser")
    dash_cmd.set_defaults(func=cmd_dashboard)
    run_cmd = sub.add_parser("run", help="transparently wrap a command with proxy env vars")
    run_cmd.add_argument("--host", default="127.0.0.1")
    run_cmd.add_argument("--port", type=int, default=None, help="default: the serve config port")
    run_cmd.add_argument("command", nargs=argparse.REMAINDER,
                         help="the command to execute (after --)")
    run_cmd.set_defaults(func=cmd_run)
    hook_cmd = sub.add_parser("hook", help="shell + IDE integration")
    hook_sub = hook_cmd.add_subparsers(dest="hook_cmd")
    hook_shell = hook_sub.add_parser("shell", help="shell-safe export/unset lines")
    hook_shell.add_argument("--shell", default="sh", choices=["sh", "bash", "zsh", "fish"])
    hook_shell.add_argument("--unset", action="store_true")
    hook_shell.add_argument("--check", action="store_true")
    hook_shell.add_argument("--host", default="127.0.0.1")
    hook_shell.add_argument("--port", type=int, default=None)
    hook_shell.set_defaults(func=cmd_hook)
    hook_ide = hook_sub.add_parser("ide", help="auto-patch IDE configs for proxy routing")
    hook_ide.add_argument("--ide", default="all", choices=["cursor", "vscode", "windsurf", "all"])
    hook_ide.add_argument("--dry-run", action="store_true")
    hook_ide.add_argument("--restore", action="store_true")
    hook_ide.add_argument("--host", default="127.0.0.1")
    hook_ide.add_argument("--port", type=int, default=None)
    hook_ide.set_defaults(func=cmd_hook_ide)
    hook_loopback = hook_sub.add_parser("loopback", help="generate OS-level redirection config (review-only)")
    hook_loopback.add_argument("--generate-hosts", action="store_true")
    hook_loopback.add_argument("--generate-pf", action="store_true")
    hook_loopback.add_argument("--generate-cert", action="store_true")
    hook_loopback.add_argument("--generate-uninstall", action="store_true")
    hook_loopback.add_argument("--port", type=int, default=None)
    hook_loopback.set_defaults(func=cmd_hook_loopback)
    # bare 'kultivait hook' defaults to the shell integration
    hook_cmd.set_defaults(func=cmd_hook)

    gates_cmd = sub.add_parser(
        "gates", help="ambient phase-gates via agent-framework hooks (ADR 0019)"
    )
    gates_sub = gates_cmd.add_subparsers(dest="gates_cmd", required=True)
    gates_fire = gates_sub.add_parser(
        "fire", help="handle an agent-framework hook payload (JSON on stdin)"
    )
    gates_fire.set_defaults(func=cmd_gates_fire)
    gates_install = gates_sub.add_parser(
        "install", help="install ambient-gate hooks into an agent framework's config"
    )
    gates_install.add_argument("--claude", action="store_true", help="project .claude/settings.json")
    gates_install.add_argument("--dry-run", action="store_true", help="print the diff, change nothing")
    gates_install.set_defaults(func=cmd_gates_install)
    gates_uninstall = gates_sub.add_parser(
        "uninstall", help="remove kultivait gates hooks (foreign hooks untouched)"
    )
    gates_uninstall.add_argument("--claude", action="store_true", help="project .claude/settings.json")
    gates_uninstall.set_defaults(func=cmd_gates_uninstall)
    gates_briefs = gates_sub.add_parser("briefs", help="list handoff briefs for a project")
    gates_briefs.add_argument("--project", default=".", help="project dir (default: cwd)")
    gates_briefs.set_defaults(func=cmd_gates_briefs)

    centroids_cmd = sub.add_parser(
        "centroids", help="learned routing centroids (ADR 0021)"
    )
    centroids_sub = centroids_cmd.add_subparsers(dest="centroids_cmd", required=True)
    centroids_learn = centroids_sub.add_parser(
        "learn", help="mine the harvest into a candidate centroid table"
    )
    centroids_learn.add_argument("--min-signal", type=int, default=10,
                                 help="minimum usable signals per role (default 10)")
    centroids_learn.set_defaults(func=cmd_centroids_learn)
    centroids_status = centroids_sub.add_parser(
        "status", help="versions, provenance, shadow stats"
    )
    centroids_status.set_defaults(func=cmd_centroids_status)
    centroids_cutover = centroids_sub.add_parser(
        "cutover", help="flip [centroids].active_version (human-gated)"
    )
    centroids_cutover.add_argument("--version", required=True)
    centroids_cutover.add_argument("--yes", action="store_true")
    centroids_cutover.set_defaults(func=cmd_centroids_cutover)
    eval_d = distill_sub.add_parser("eval", help="run the 5-gate held-out eval on a model")
    eval_d.add_argument("--model", required=True, help="model name under evaluation")
    eval_d.add_argument("--heldout", required=True, help="held-out JSONL (prompt+label per case)")
    eval_d.add_argument("--incumbent", action="store_true",
                        help="recompute the incumbent baseline first (same path)")
    eval_d.add_argument("--incumbent-model", default="qwen3.5:4b")
    eval_d.set_defaults(func=cmd_distill_eval)
    # the read surface's flags sit on a shared parent so both the documented bare
    # form (`kultivait shadow --log X`) and `kultivait shadow read --log X` parse
    shadow_read_flags = argparse.ArgumentParser(add_help=False)
    shadow_read_flags.add_argument("--log", default=None, help="shadow log path")
    shadow_read_flags.add_argument("--json", action="store_true",
                                   help="machine-readable output")
    shadow_cmd = sub.add_parser("shadow", parents=[shadow_read_flags],
                                help="shadow observatory + probe")
    shadow_sub = shadow_cmd.add_subparsers(dest="shadow_cmd")
    shadow_read = shadow_sub.add_parser("read", parents=[shadow_read_flags],
                                        help="shadow log summary + readiness")
    shadow_read.set_defaults(func=cmd_shadow)
    probe_cmd = shadow_sub.add_parser("probe", help="replay corpus prompts through the shadow")
    probe_cmd.add_argument("--band", default="contested", choices=["simple", "contested", "escalatory"])
    probe_cmd.add_argument("--n", type=int, default=7, help="max prompts to replay")
    probe_cmd.add_argument("--json", action="store_true", help="machine-readable output")
    probe_cmd.set_defaults(func=cmd_shadow_probe)
    # bare 'kultivait shadow' defaults to the read surface
    shadow_cmd.set_defaults(func=cmd_shadow)
    cutover_cmd = sub.add_parser(
        "cutover", help="flip the live preprocessor model (human confirmation; prints rollback)")
    cutover_cmd.add_argument("--model", required=True, help="the distillate to flip to")
    cutover_cmd.add_argument("--yes", action="store_true",
                             help="skip the interactive prompt (explicit confirmation)")
    cutover_cmd.add_argument("--config", default=None,
                             help="config path (default ~/.kultivait/config.toml)")
    cutover_cmd.set_defaults(func=cmd_cutover)

    choose = sub.add_parser("choose", help="answer pending tolls out-of-band")
    choose.set_defaults(func=cmd_choose)

    eval_cmd = sub.add_parser("eval", help="run direct-to-backend capability evaluation")
    eval_cmd.add_argument("--routing", action="store_true",
                          help="run the versioned routing-quality eval (pre-registered bars)")
    eval_cmd.add_argument("--dataset", help="path to a routing dataset JSONL (default: bundled routing_v1)")
    eval_cmd.add_argument("--target", help="specific target backend to evaluate")
    eval_cmd.add_argument("--effort", choices=["fast", "balanced", "deep"], help="specific effort level")
    eval_cmd.add_argument("--corpus", help="path to custom corpus JSON file")
    eval_cmd.add_argument("--artifacts-dir", help="directory to write per-case artifact JSONs")
    eval_cmd.add_argument("--json", action="store_true", help="machine-readable summary output")
    eval_cmd.set_defaults(func=cmd_eval)

    bench_cmd = sub.add_parser("benchmark", help="alias for eval")
    bench_cmd.add_argument("--target", help="specific target backend to evaluate")
    bench_cmd.add_argument("--effort", choices=["fast", "balanced", "deep"], help="specific effort level")
    bench_cmd.add_argument("--corpus", help="path to custom corpus JSON file")
    bench_cmd.add_argument("--artifacts-dir", help="directory to write per-case artifact JSONs")
    bench_cmd.add_argument("--json", action="store_true", help="machine-readable summary output")
    bench_cmd.set_defaults(func=cmd_eval)

    args = parser.parse_args(argv)
    args.func(args)



if __name__ == "__main__":
    main()
