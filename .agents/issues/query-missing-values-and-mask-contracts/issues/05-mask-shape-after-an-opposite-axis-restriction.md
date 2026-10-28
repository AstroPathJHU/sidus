# Should the mask form return the engine table's shape after an opposite-axis restriction?

Type: grilling
Status: open
Blocked by: None

## Question

When a plan's filter carries a conjunct on the opposite axis, the engine restricts the
relation along that axis first and runs the rest of the plan on the restricted relation.
A flat mask along the query axis keeps its length, so the base contract, positional
along the join axis, holds. A spanning mask or a `varm`-wide mask comes back in the
restricted relation's shape: three variables become one, and a caller applying the mask
to the engine's own matrix gets a shape error rather than a wrong answer.

Should the mask form return a mask in the engine table's shape, `False` in the entries
the restriction removed, or is the restricted shape the contract, documented on the mask
form? The data form already returns the restricted matrix, which is the documented
behaviour for a var conjunct on an obs plan.
