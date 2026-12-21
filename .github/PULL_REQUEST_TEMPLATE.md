## Summary

Describe the change or community benchmark submission (e.g., Apple Silicon chip, UMA size, single-node or cluster topology).

## Community Benchmark Checklist (if touching `community_results/submissions/`)

- [ ] Generated via `./crowd_bench.sh` (`./crowd_bench.sh --submit-pr` or `./crowd_bench.sh --quick --submit-pr`)
- [ ] Zero-PII audit passed (`0` occurrences of OS username, hostname, `/Users/...`, LAN/link-local IPs, MAC addresses, or hardware serials)
- [ ] Checked `swapouts_delta` (confirmed `swapouts_delta == 0`, or noted memory pressure if non-zero)
- [ ] Validated locally with `python3 benchmarks/aggregate_community.py --validate-only`

## Notes / Observed Bottlenecks

Optional context (e.g., power adapter wattage, laptop clamshell vs open, Thunderbolt cable count, ambient thermal notes).
