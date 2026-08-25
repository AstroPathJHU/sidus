# `scheme` and discrete-column coupling

Type: grilling
Status: open

## Question

`AnnotatedRendererFactory._is_discrete` (`_shapes_render.py:303-313`) treats any
`scheme` in `style.kwargs` as discrete, so a numeric column with `scheme="quantiles"`
is routed through `_column_to_category` and stringified before geopandas sees it — and
`mapclassify`, which geopandas needs for `scheme`, is not a dependency. Decide the
intended `scheme` contract at the source: pass numeric data + `scheme` through to
geopandas (letting it raise about `mapclassify`, consistent with the
no-entry-validation decision), drop `scheme` support, or keep the current coupling as
intended behaviour.

## Comments
