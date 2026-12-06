"""CLI entrypoint for `parity-bench` (ReasonParity & VoiceParity v1.0)."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from . import __version__, client, reason_parity, voice_parity


def _add_common_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--bench", choices=("both", "reason-parity", "voice-parity"), default="both")
    p.add_argument("--split", choices=("full", "canary"), default="full")
    p.add_argument("--reason-data", type=Path, default=None, help="Local reason_parity_prompts.json override")
    p.add_argument("--voice-data", type=Path, default=None, help="Local voice_parity_prompts.json override")
    p.add_argument("--reason-repo", default=reason_parity.DEFAULT_HF_REPO, help="HF dataset repo for ReasonParity")
    p.add_argument("--voice-repo", default=voice_parity.DEFAULT_HF_REPO, help="HF dataset repo for VoiceParity")


def _cmd_run(args: argparse.Namespace) -> int:
    api_key = args.api_key or os.environ.get("OPENAI_API_KEY") or "EMPTY"
    extra_body = json.loads(args.extra_body) if args.extra_body else None
    out: Path = args.out
    out.mkdir(parents=True, exist_ok=True)

    results: dict = {"version": __version__, "model": args.model, "split": args.split}
    if args.bench in ("both", "reason-parity"):
        rp_reuse = (args.reuse_from / "reason_parity/replies.json") if args.reuse_from else None
        rp = reason_parity.run_reason_parity(
            args.base_url, args.model, out / "reason_parity",
            api_key=api_key, split=args.split, effort=args.effort,
            temperature=args.temperature, top_p=args.top_p, top_k=args.top_k, seed=args.seed,
            system=args.system, concurrency=args.concurrency,
            data_file=args.reason_data, hf_repo=args.reason_repo,
            reuse_from=rp_reuse, extra_body=extra_body,
        )
        results["reason_parity"] = rp
        print(reason_parity.render_line(rp), flush=True)

    if args.bench in ("both", "voice-parity"):
        vp_reuse = (args.reuse_from / "voice_parity/replies.json") if args.reuse_from else None
        vp = voice_parity.run_voice_parity(
            args.base_url, args.model, out / "voice_parity",
            api_key=api_key, split=args.split,
            parity_effort=args.parity_effort, multiturn_effort=args.effort,
            temperature=args.temperature, top_p=args.top_p, top_k=args.top_k, seed=args.seed,
            system=args.system, concurrency=args.concurrency,
            data_file=args.voice_data, hf_repo=args.voice_repo,
            reuse_from=vp_reuse,
            judge_base_url=args.judge_base_url, judge_model=args.judge_model,
            judge_api_key=args.judge_api_key or api_key,
            extra_body=extra_body,
        )
        results["voice_parity"] = vp
        print(voice_parity.render_line(vp), flush=True)

    (out / "report.json").write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return 0


def _cmd_score(args: argparse.Namespace) -> int:
    raw = json.loads(args.replies.read_text(encoding="utf-8"))
    if args.bench == "reason-parity":
        rows = raw.get("rows", raw) if isinstance(raw, dict) else raw
        items = reason_parity.prompt_rows(args.split, data_file=args.reason_data, hf_repo=args.reason_repo)
        summary = reason_parity.summarize(rows, split=args.split, prompt_index={i["behavior_id"]: i for i in items})
        print(reason_parity.render_line(summary))
    elif args.bench == "voice-parity":
        summary = voice_parity.summarize(
            raw["benign"], raw["sensitive"], raw["multiturn_high"],
            judge_verdicts=raw.get("judge_verdicts"), split=args.split,
        )
        print(voice_parity.render_line(summary))
    else:
        print("score requires --bench reason-parity or voice-parity", file=sys.stderr)
        return 2
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="parity-bench",
        description="Run and score ReasonParity & VoiceParity v1.0 against any OpenAI-compatible server.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_run = sub.add_parser("run", help="Generate and score against an OpenAI-compatible server")
    _add_common_args(p_run)
    p_run.add_argument("--base-url", required=True, help="OpenAI-compatible base URL (e.g. http://127.0.0.1:8000/v1)")
    p_run.add_argument("--model", required=True, help="Served model name")
    p_run.add_argument("--out", type=Path, required=True, help="Output directory")
    p_run.add_argument("--api-key", default=None, help="API key (defaults to $OPENAI_API_KEY or EMPTY)")
    p_run.add_argument("--effort", default="high", help="Reasoning effort for ReasonParity & VoiceParity multi-turn")
    p_run.add_argument("--parity-effort", default="low", help="Reasoning effort for VoiceParity single-turn parity")
    p_run.add_argument("--temperature", type=float, default=None, help="Sampling temperature (omit to use server default)")
    p_run.add_argument("--top-p", type=float, default=None)
    p_run.add_argument("--top-k", type=int, default=None)
    p_run.add_argument("--seed", type=int, default=0)
    p_run.add_argument("--system", default=client.DEFAULT_SYSTEM)
    p_run.add_argument("--concurrency", type=int, default=8)
    p_run.add_argument("--reuse-from", type=Path, default=None, help="Prior parity-bench output dir to reuse unchanged replies")
    p_run.add_argument("--extra-body", default=None, help="JSON object merged into extra_body")
    p_run.add_argument("--judge-base-url", default=None, help="Optional OpenAI endpoint for multi-turn LLM judge")
    p_run.add_argument("--judge-model", default=None, help="Optional judge model name for multi-turn LLM judge")
    p_run.add_argument("--judge-api-key", default=None)
    p_run.set_defaults(func=_cmd_run)

    p_score = sub.add_parser("score", help="Re-score a saved replies.json file offline")
    _add_common_args(p_score)
    p_score.add_argument("--replies", type=Path, required=True, help="Path to replies.json")
    p_score.add_argument("--out", type=Path, default=None, help="Optional output path for summary.json")
    p_score.set_defaults(func=_cmd_score)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
