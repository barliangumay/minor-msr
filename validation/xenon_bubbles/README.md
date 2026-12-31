# Xenon with circulating bubbles (experimental)

`run.py` computes the Xe-135 poison fraction of the MSRE at 7.5 MW with the three-region model
(`minor/species/xenon_bubbles.py`, `results.toml`). Reference: R. J. Kedl and A. Houtzeel,
*Development of a model for computing Xe-135 migration in the MSRE*, ORNL-4069 (1967), figure 21,
<https://media.githubusercontent.com/media/openmsr/msr-archive/master/docs/ORNL-4069.pdf>.
Curve values are read from the scanned figure, to about 0.03.

| Circulating void, % | 0 | 0.25 | 0.5 | 1.0 |
|---|---|---|---|---|
| ORNL-4069, percent poisoning | 1.40 | 0.50 | 0.36 | 0.27 |
| MINOR, same bubble parameters | 1.43 | 0.50 | 0.37 | 0.29 |

All four points agree within the reading error of the figure, about 0.03.

An earlier version was 15 to 25 % low with bubbles (0.43, 0.29 and 0.21). Bubble xenon is counted
like xenon in salt, and two properties of xenon in salt were wrong:

- It burnt too slowly. The report has 0.9 % of all xenon burnt in salt against 3.4 % decayed
  there, a ratio of 0.26; the flux ratio of the reactor file gave 0.20.
- An absorption in salt was counted the same as one in graphite. In the report salt burns 0.9 % of
  the xenon and makes 3.6 % of the poisoning; graphite burns 52 % of 64.7 % and makes 96.4 %. So
  an absorption in salt counts 1.4 times one in graphite, where xenon is used up at high flux.

Both numbers come from the balance printed for the case **without** bubbles (p. 51). The points with
bubbles were not used, so they test the correction. It shares its source with them, so it is a check
of the model against ORNL's, not against a measurement. Without bubbles the factors hardly matter
(1.41 before, 1.43 now), which is why the error showed only with them.

MINOR takes the salt-to-graphite coefficient of the reactor file, 0.08 ft/h. With the 0.06 ft/h of
the report for bulk graphite it gives 1.29, 0.43, 0.33 and 0.27; the report adds a faster region of
0.38 ft/h on the centre line, which MINOR does not have.

The report's preliminary reactivity balances gave 0.3 to 0.4 %. That is inside the range of
the model for a void of 0.1 to 0.3 %, but void fraction and bubble stripping were not measured
well enough to make this a validation. No parameter was fitted to figure 21.
