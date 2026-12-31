# Historical text K/V reuse review

The previous text-recycling work was inspected before integration. Its evidence is not sufficient to treat the reported five-decision interval as established for the current V2 architecture.

- The old `DuringPrefillLanguageReuse` / overwrite path computed full K/V and then overwrote cached values. It did not omit K/V projection work.
- Stage 2A's `DuringPrefillLanguageKProjectionSkip` omitted selected K rows, but the inspected implementation did not omit V projection rows.
- No complete, traceable episode-level artifact establishing the historical interval-five result was found in the reviewed local outputs. The interval-five claim is therefore a design hypothesis, not a reproduced finding.
- The historical text range was expressed relative to the multimodal prompt (`visual_count + 1` through prefill end), and generated action decoding was separate. The new runner independently checks the actual loaded Prismatic boundary layout and preserves the same suffix as text.

The present experiment is the first validation of actual paired K and V projection-row omission under V2 E3-Gripper. Historical reports will not be used as current treatment outcomes.
