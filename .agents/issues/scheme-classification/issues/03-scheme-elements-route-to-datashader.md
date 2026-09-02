# 03: Scheme'd elements route to datashader

**What to build:** A scheme'd element stops silently disabling the datashader backend.
Backend auto-selection considers only the geometry count, so an element above the
datashader threshold routes to datashader whether or not a scheme is set — which is
safe now that ticket `01` classifies upstream of backend dispatch and hands every
backend an ordinary categorical column. Classification therefore becomes usable at the
scale the data actually has, instead of falling back to the one path that cannot carry
it. An explicitly requested `backend="geopandas"` or `backend="datashader"` is honoured
for a scheme'd element exactly as for any other.

**Blocked by:** `01`. Removing the gate before classification moves upstream would
route a stringified column into datashader.

**Skills:** None

**Status:** ready-for-agent

- [ ] A scheme'd shapes element above the datashader threshold resolves the datashader
      renderer and the discrete datashader style — pinned at the shapes factory's
      renderer-resolution seam, beside that suite's existing backend-threshold pin.
- [ ] A scheme'd element below the threshold still resolves the geopandas path.
- [ ] An explicit backend is honoured for a scheme'd element in both directions.
- [ ] Backend auto-selection no longer references `scheme` anywhere.
- [ ] The routing matrix lives only at that seam; no routing pins are added to the
      plot-level or style suites.
- [ ] Targeted pytest and ruff pass warnings-clean.
