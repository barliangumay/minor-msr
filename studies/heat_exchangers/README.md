# The heat exchanger method against three ORNL exchangers

`run.py` compares `minor/design/exchanger.py` with the exchangers in `minor/data/exchangers/` and writes `results.toml`. Targets were fixed in the plan of 28 December 2026.

| Check | Calculated / reported | Target | |
|---|---|---|---|
| MSDR, area | 0.91 | 0.85 to 1.15 | met |
| MSRE as designed, area | 0.88 | 0.85 to 1.15 | met |
| MSDR, pressure drop in the tubes | 1.14 | 0.80 to 1.20 | met |
| MSRE in operation, overall coefficient, salt data of 1970 | 1.09 to 1.15 | none | |
| MSRE in operation, overall coefficient, salt data of MINOR | 0.95 to 1.00 | none | |
| MSBR, area | 1.13 | none | its tubes are indented, ours are smooth |
| Pressure drop in the shell, MSDR, MSRE, MSBR | 1.04, 1.55, 0.99 | none | the MSRE exchanger has other baffles, cut straight |

- Both areas with a target come out too small, and with the salt data of 1970 the coefficient is up to 15 % above the measured one. A design made with this method therefore gets 15 % more area.
- The MSRE area hides errors that cancel: the coefficient in the shell is 1.85 times the reported one, which Kern's method gave. ORNL later called that method up to 20 % too low (ORNL-TM-3002, p. 16), which explains only a small part.
- For the MSBR the method counts 26 passages between baffles, from the whole tube length; with the 21 baffles of the report there are 22 and the ratio is 0.84. The loss at the edges of the baffles follows Bell with the leakage factor of ORNL and is not fitted. Nozzles are missing.
- The MSRE exchanger reached only about 60 % of its design coefficient, because the conductivity of the salts had been overestimated several times over. An error in salt data can weigh more than any correlation used here.
- The constants of the tube bank law could not be traced to a source that can be read. They agree with ESDU 73031 and Zukauskas to 1 to 10 %.

Measured values: Gabbard, Reactor Power Measurement and Heat Transfer Performance in the MSRE, ORNL-TM-3002, 1970, table IV and p. 24, <https://media.githubusercontent.com/media/openmsr/msr-archive/master/docs/ORNL-TM-3002.pdf>.
