"""Run student code against instructor tests INSIDE A DOCKER SANDBOX.

docker run --rm --network none --memory 256m --cpus 0.5 --pids-limit 64 --read-only, with a hard timeout.
Never exec student code on the host. Returns per-test pass/fail + stderr (truncated).

TODO (Phase 3).
"""
