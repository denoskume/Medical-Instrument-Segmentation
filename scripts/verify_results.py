"""Check a numerical transcript against the recorded acquisition.

Usage
-----
    python scripts/verify_results.py --strict-source

Inputs
------
Read logs/run_log.txt below --output and reference/recorded_run.txt in the
repository. Add --strict-source to require identical ZIP bytes.

Workflow
--------
Separate the single archive fingerprint from each transcript and compare
every remaining line, including rounding and order. A different ZIP can
contain identical decoded images.

Outputs
-------
Print a line diff on disagreement. Without strict mode a digest mismatch
alone produces a warning.
"""
import argparse
import difflib
import re
from pathlib import Path


SOURCE = re.compile(r"(Paired inputs verified for \d+ frames\. Source SHA-256: )([0-9a-f]{64})")


def split_source(lines):
    """Isolate the archive identity while preserving the numerical transcript.

    Parameters
    ----------
    lines : iterable of str
        Transcript split into lines without newline characters.

    Returns
    -------
    tuple of list and str
        Lines with the digest replaced by a marker and the original SHA-256 digest.

    Raises
    ------
    ValueError
        The transcript contains zero or multiple valid source records.
    """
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
    """Compare the transcript and apply the requested source identity policy.

    Returns
    -------
    int
        Zero when the selected checks pass, one for malformed source records,
        changed results or a strict digest mismatch.
    """
    parser = argparse.ArgumentParser(
        description=__doc__.splitlines()[0] if __doc__ else None,
        epilog="Example: python scripts/verify_results.py --strict-source",
    )
    parser.add_argument("--output", type=Path, default=Path("outputs"), help="Run directory containing logs/run_log.txt.")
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
