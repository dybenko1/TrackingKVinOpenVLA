# Next experiment recommendation

The strict V2 per-layer budget audit failed on matched RGB and robot-state inputs. KEEP-A1 and KEEP-A3 changed layer row counts because the entropy-adaptive schedule changed with cache contents. The measured outcomes do not isolate persistence ordering at a fixed compute budget. Keep V2 as the parent for subsequent work. A future fixed-budget study would need a frozen matched V2 schedule trace, followed by a new pre-registered run and parity validation before policy evaluation. KEEP-B is not recommended from this result set.
