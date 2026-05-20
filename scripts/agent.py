#!/usr/bin/env python3
"""
Project Organization Agent
===========================
Uses the Claude Agent SDK to analyze your signal processing project
and generate actionable suggestions for structure, README, and presentation.

Usage:
    python organize_project.py --path /path/to/your/project

Requirements:
    pip install claude-agent-sdk
    export ANTHROPIC_API_KEY=your_key_here
"""

import argparse
import asyncio
import sys
from pathlib import Path

try:
    from claude_agent_sdk import query, ClaudeAgentOptions, ResultMessage
except ImportError:
    print("Error: claude-agent-sdk not installed.")
    print("Run: pip install claude-agent-sdk")
    sys.exit(1)


SYSTEM_PROMPT = """
You are a senior engineer and researcher helping a student prepare their signal processing
project for academic outreach. The student is a web developer trying to break into
research labs at UC Berkeley, so their GitHub project needs to be impressive to professors.

Your job is to analyze the project and produce a structured report with:

1. PROJECT STRUCTURE ASSESSMENT
   - Current layout and what's good/missing
   - Recommended folder structure (with rationale)

2. CODE QUALITY
   - Are functions documented?
   - Is the code readable to someone unfamiliar with it?
   - Key improvements to make

3. README RECOMMENDATIONS
   - What's missing or weak?
   - Draft an improved README outline tailored for impressing research faculty
   - Include: motivation, methods used, results/visualizations, how to run, future work

4. RESEARCH FRAMING
   - How to position this as more than coursework
   - What "extensions" or experiments would make it look self-driven
   - How to connect it to signal processing research themes (MRI reconstruction, k-space, etc.)

5. QUICK WINS (things they can do in < 1 day)
   - Specific files to rename, add, or restructure
   - One-liner improvements

Be specific and concrete. Reference actual filenames and code when possible.
""".strip()


async def run_agent(project_path: str) -> None:
    path = Path(project_path).resolve()

    if not path.exists():
        print(f"Error: Path '{project_path}' does not exist.")
        sys.exit(1)

    print(f"\n🔍 Analyzing project at: {path}")
    print("=" * 60)

    prompt = f"""
Please analyze the project located at: {path}

Start by exploring the directory structure, then read the key files
(README if it exists, main Python/notebook files, any existing docs).

Then produce your full structured report as described.
""".strip()

    options = ClaudeAgentOptions(
        system_prompt=SYSTEM_PROMPT,
        allowed_tools=["Read", "Glob", "Bash"],  # read-only — safe
        cwd=str(path),
    )

    print("🤖 Agent is analyzing your project...\n")

    full_result = ""
    async for message in query(prompt=prompt, options=options):
        if isinstance(message, ResultMessage):
            full_result = message.result
            break

    if full_result:
        print(full_result)

        # Save report to project directory
        report_path = path / "PROJECT_REVIEW.md"
        report_path.write_text(f"# Project Organization Review\n\n{full_result}\n")
        print(f"\n✅ Report saved to: {report_path}")
    else:
        print("No result returned. Check your ANTHROPIC_API_KEY and try again.")


def main():
    parser = argparse.ArgumentParser(
        description="Analyze and organize your signal processing project for research outreach."
    )
    parser.add_argument(
        "--path",
        type=str,
        default=".",
        help="Path to your project directory (default: current directory)",
    )
    args = parser.parse_args()

    asyncio.run(run_agent(args.path))


if __name__ == "__main__":
    main()