"""Hard stop for this incremental private repair. No deployment side effects.

The complete independent browser adapter and approved-only release builder are
not available in this batch. Setting a flag in an approvals file cannot bypass
this gate. This is deliberately not an implementation of the final release gate.
"""
import sys

def main():
    print('BLOCKED: the full public browser adapter, real-browser verification, and hash-bound owner-approved release staging are not complete. Do not deploy this private source tree.',file=sys.stderr)
    return 2

if __name__=='__main__': raise SystemExit(main())
