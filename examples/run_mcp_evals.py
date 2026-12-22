"""
Run the jax-finance workflow evals through Claude Code and grade the answers.

Each scenario in jax_finance_mcp/evals.py renders one workflow prompt, which
is sent to `claude -p` with only the jax-finance server connected. The reply
is graded on whether it contains every expected number.

This calls a model, so it costs money. By default it prints what it would run;
pass --run to run it. --max-budget-usd caps each scenario's spend.

    python examples/run_mcp_evals.py                  # dry run: list scenarios and the command
    python examples/run_mcp_evals.py --run            # run all scenarios
    python examples/run_mcp_evals.py --run --only hedge-two-swap-book --model sonnet
"""

import argparse
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from jax_finance_mcp import evals  # noqa: E402


def mcp_config(path: Path) -> Path:
    """Write an MCP config that starts this repo's server with this Python."""
    config = {"mcpServers": {"jax-finance": {"command": sys.executable,
                                             "args": ["-m", "jax_finance_mcp"]}}}
    path.write_text(json.dumps(config))
    return path


def command(prompt: str, config: Path, budget: float, model: str | None) -> list[str]:
    """The `claude -p` command for one scenario: jax-finance tools and resources only."""
    cmd = ["claude", "-p", prompt, "--output-format", "json",
           "--mcp-config", str(config), "--strict-mcp-config",
           "--allowedTools", "mcp__jax-finance", "ListMcpResourcesTool", "ReadMcpResourceTool",
           "--max-budget-usd", str(budget)]
    if model:
        cmd += ["--model", model]
    return cmd


def run_scenario(scenario: dict, config: Path, budget: float, model: str | None) -> dict:
    """Run one scenario through Claude Code and grade the reply."""
    start = time.perf_counter()
    done = subprocess.run(command(evals.render(scenario), config, budget, model),
                          cwd=ROOT, capture_output=True, text=True, timeout=900)
    seconds = time.perf_counter() - start
    try:
        reply = json.loads(done.stdout)
    except json.JSONDecodeError:
        reply = {"result": done.stdout, "is_error": True, "stderr": done.stderr[-2000:]}
    graded = evals.grade(scenario, str(reply.get("result", "")))
    return {**graded, "seconds": round(seconds, 1), "cost_usd": reply.get("total_cost_usd"),
            "turns": reply.get("num_turns"), "error": reply.get("is_error", False),
            "answer": reply.get("result", "")}


def main() -> int:
    """Parse arguments, run (or list) the scenarios, and print a results table."""
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", action="store_true", help="actually call the model (costs money)")
    parser.add_argument("--only", nargs="*", help="scenario ids to run")
    parser.add_argument("--model", help="model alias or id passed to claude --model")
    parser.add_argument("--max-budget-usd", type=float, default=1.0, help="cap per scenario")
    parser.add_argument("--out", type=Path, default=ROOT / "target" / "mcp_evals.json",
                        help="where to write the full results, answers included")
    args = parser.parse_args()

    scenarios = [s for s in evals.SCENARIOS if not args.only or s["id"] in args.only]
    if not scenarios:
        print(f"no scenarios match {args.only}; ids: {[s['id'] for s in evals.SCENARIOS]}")
        return 2

    with tempfile.TemporaryDirectory() as tmp:
        config = mcp_config(Path(tmp) / "mcp.json")
        if not args.run:
            print("Dry run: nothing is sent to a model. Scenarios:")
            for s in scenarios:
                print(f"  {s['id']:24s} prompt {s['prompt'][0]}, expects {list(s['expected'])}")
            print("\nEach runs as:\n  " + " ".join(command("<prompt>", config, args.max_budget_usd,
                                                            args.model)))
            print("\nPass --run to run them; each costs up to --max-budget-usd.")
            return 0

        results = []
        for s in scenarios:
            print(f"running {s['id']} ...", flush=True)
            results.append(run_scenario(s, config, args.max_budget_usd, args.model))

    print(f"\n{'scenario':24s} {'pass':5s} {'secs':>6s} {'cost':>7s}  missing")
    for r in results:
        missing = [k for k, ok in r["checks"].items() if not ok]
        cost = f"{r['cost_usd']:.3f}" if isinstance(r["cost_usd"], (int, float)) else "-"
        print(f"{r['id']:24s} {'yes' if r['passed'] else 'NO':5s} {r['seconds']:6.1f} {cost:>7s}  "
              f"{', '.join(missing) or '-'}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=1))
    print(f"\n{sum(r['passed'] for r in results)}/{len(results)} passed; answers in {args.out}")
    return 0 if all(r["passed"] for r in results) else 1


if __name__ == "__main__":
    sys.exit(main())
