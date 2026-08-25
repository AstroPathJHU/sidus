# Datashader alpha unit semantics

Type: grilling
Status: open

## Question

`DatashaderStyle` converts fractional alpha to datashader's 0–255 scale by **type**
(`_shapes_styles.py`, alpha conversion near line 652): a `float` is scaled, an `int`
passes through raw. So `alpha=1.0` → 255 (opaque) but `alpha=1` → 1 (≈0.4% opaque).
Confirm live and decide the intended contract at the source: value-based (treat any
0–1 value as a fraction), or document ints as raw 0–255. Superfluous if integer alphas
are considered out-of-contract.

## Comments
