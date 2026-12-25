# DSHC Research
## Corrective Integration Amendment

Status: Technically validated; scientific approval pending.

### FB01: Statistical missing-value contract

Undefined action scores and observed losses are
permitted for ineligible requirements.

Eligible requirements must have finite scores and
losses within the interval [0, 1].

Coverage uses the complete evaluation population
as its denominator.

Infeasible coverage produces undefined risk rather
than an artificial zero-risk result.

Paired component bootstrap inference preserves these
rules during resampling.

### FB02: Fine-action eligibility

The FINE action requires at least one predicted child.

Additional nonredundant parent predictions are allowed.

Parent-only predictions are available through the
PARENT action.

A requirement without an eligible automated action
must be deferred.

### Version control

The original evaluation modules remain unchanged.

The corrected statistical and selective modules use
the v2 suffix and supersede the affected interfaces
for subsequent experiments.

The original snapshot and its recorded checksums
remain valid historical evidence.

### Remaining blockers

FB03: Binary annotation polarity.

FB04: Annotation-version suitability.

FB05: Final scientific protocol approval.

Dataset freeze and model training remain unauthorized.
