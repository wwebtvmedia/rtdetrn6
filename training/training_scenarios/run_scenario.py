#!/usr/bin/env python3
"""
run_scenario.py — CLI Runner for Training Scenarios (Local and Remote).

Usage:
    # 1. Single execution step of the optimal scenario on remote Vast.ai instance:
    python3 training_scenarios/run_scenario.py --remote --once

    # 2. Run continuous background controller daemon (checks every 5 minutes):
    python3 training_scenarios/run_scenario.py --remote --interval 300

    # 3. Check status and generate markdown report without waiting:
    python3 training_scenarios/run_scenario.py --remote --once --scenario closed_loop_optimal
"""

import argparse
import sys
import time
from pathlib import Path

# Add project root to sys.path
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from training_scenarios.scenario_registry import get_scenario, list_scenarios


def main():
    parser = argparse.ArgumentParser(description="Training Scenario Runner & Controller")
    parser.add_argument(
        "--scenario",
        type=str,
        default="triphase_fusion_ratchet",
        choices=["triphase_fusion_ratchet", "closed_loop_optimal", "pure_equilibrium"],
        help="Scenario to run (default: triphase_fusion_ratchet)",
    )
    parser.add_argument("--remote", action="store_true", default=True, help="Execute against remote Vast.ai instance (default: True)")
    parser.add_argument("--local", action="store_true", help="Execute against local environment")
    parser.add_argument("--host", type=str, default="ssh8.vast.ai", help="Remote SSH host")
    parser.add_argument("--port", type=int, default=24850, help="Remote SSH port")
    parser.add_argument("--user", type=str, default="root", help="Remote SSH user")
    parser.add_argument("--interval", type=int, default=0, help="Continuous loop interval in seconds (0 = run once)")
    parser.add_argument("--once", action="store_true", help="Run a single evaluation step and exit")
    parser.add_argument("--list", action="store_true", help="List all available scenarios")

    args = parser.parse_args()

    if args.list:
        print("\n📋 Available Scenarios:")
        for name, desc in list_scenarios().items():
            print(f"  • {name:25s}: {desc}")
        return

    is_remote = not args.local

    scenario = get_scenario(
        args.scenario,
        remote=is_remote,
        host=args.host,
        port=args.port,
        user=args.user,
    )

    print(f"\n🚀 Launching Scenario : [{scenario.name}]")
    print(f"   Target             : {'Remote (' + args.host + ':' + str(args.port) + ')' if is_remote else 'Local'}")
    print(f"   Log File           : {scenario.log_file}")
    print(f"   Report File        : {scenario.report_file}")
    print(f"   Image Sync Dir     : {scenario.image_sync_dir}")
    print("=" * 60)

    if args.interval > 0 and not args.once:
        print(f"🔄 Running in continuous daemon mode (polling every {args.interval} seconds). Press Ctrl+C to stop.\n")
        try:
            while True:
                res = scenario.evaluate_and_step()
                time.sleep(args.interval)
        except KeyboardInterrupt:
            print("\n🛑 Scenario controller stopped by user.")
    else:
        res = scenario.evaluate_and_step()
        print("\n✅ Step Completed:")
        for k, v in res.items():
            if k != "knobs_applied":
                print(f"   • {k:18s}: {v}")
        print(f"\n📄 Full verification report available at: {scenario.report_file}\n")


if __name__ == "__main__":
    main()
