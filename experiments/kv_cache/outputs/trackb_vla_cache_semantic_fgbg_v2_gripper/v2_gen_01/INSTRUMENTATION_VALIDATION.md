# Instrumentation validation

The live campaign completed all 600 episodes. Pre-run validation is recorded in `IMPLEMENTATION_VALIDATION.json`; live two-decision parity evidence is in the preflight outputs for each suite. Passive MEM-02 references are limited to the sampled observations recorded under each V2 episode. No generation settings or policy weights were changed for reference calls.

The analysis verifies schemas and feature-distance parity against saved records. Direct K/V comparisons are limited to sampled matched Fresh references, not all 600 episodes. Any absent score-margin or per-token generation-logit metric is explicitly marked unavailable.
