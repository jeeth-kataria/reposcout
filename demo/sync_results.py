"""Copy the benchmark leaderboard into the root README."""

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
START = "<!-- leaderboard:start -->"
END = "<!-- leaderboard:end -->"


def main() -> None:
    readme = ROOT / "README.md"
    leaderboard = (ROOT / "results" / "LEADERBOARD.md").read_text(encoding="utf-8").strip()
    before, start, remainder = readme.read_text(encoding="utf-8").partition(START)
    _, end, after = remainder.partition(END)
    if not start or not end:
        raise ValueError("README is missing its leaderboard markers")
    readme.write_text(f"{before}{start}\n\n{leaderboard}\n\n{end}{after}", encoding="utf-8")


if __name__ == "__main__":
    main()
