"""Compare numerical results and report source archive identity separately."""
import argparse
import difflib
import re
from pathlib import Path


SOURCE = re.compile(r"(Paired inputs verified for \d+ frames\. Source SHA-256: )([0-9a-f]{64})")


def split_source(lines):
    """Normalize only the archive digest; retain every other character."""
    normalized, hashes = [], []
    for line in lines:
        match = SOURCE.fullmatch(line)
        if match:
            hashes.append(match.group(2))
            line = match.group(1) + "<archive digest>"
        normalized.append(line)
    if len(hashes) != 1:
        raise ValueError("Expected exactly one valid source SHA-256 entry.")
    return normalized, hashes[0]


def main():
    """Compare the run transcript with the reference and optionally check the archive digest."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("outputs"))
    parser.add_argument("--strict-source", action="store_true",
                        help="Also require an identical source archive SHA-256.")
    args = parser.parse_args()
    reference = Path(__file__).resolve().parents[1] / "reference" / "recorded_run.txt"
    actual = args.output / "logs" / "run_log.txt"
    for path in (reference, actual):
        if not path.is_file():
            parser.error(f"Missing {path}; check the project or run scripts/run_pipeline.py first.")
    try:
        expected, expected_hash = split_source(reference.read_text(encoding="utf-8").splitlines())
        observed, observed_hash = split_source(actual.read_text(encoding="utf-8").splitlines())
    except ValueError as error:
        print(f"FAIL: {error}")
        return 1
    source_matches = expected_hash == observed_hash
    results_match = expected == observed
    if results_match:
        print("PASS: All recorded results match at the recorded precision.")
    else:
        print("FAIL: Differences from the recorded study output:")
        print("\n".join(difflib.unified_diff(expected, observed, fromfile="reference", tofile="new run", lineterm="")))
    if source_matches:
        print("PASS: Source archive SHA-256 matches.")
    else:
        print(f"{'FAIL' if args.strict_source else 'WARNING'}: Source archive SHA-256 differs.")
        print(f"  Reference: {expected_hash}\n  New run:  {observed_hash}")
        print("  Byte-for-byte source archive identity is not established.")
    return int(not results_match or (args.strict_source and not source_matches))


if __name__ == "__main__":
    raise SystemExit(main())
