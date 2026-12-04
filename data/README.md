# Independently collected evidence

These are author-coded observations and links to the reports used to establish them. A row is an evidence record. The evidence tables can contain several reports about the same player. A missing event date means the onset could not be dated precisely. Keep it missing when deriving durations. Names and dates can be matched to the researcher's own player index. No vendor crosswalk is distributed.

| File | Unit | Fields and interpretation |
| --- | --- | --- |
| injury_evidence.csv | One distinct injury or absence record and its source links | Player, date recorded in the audit, documented onset when available, and original source URLs. The record date can identify a report or an observed absence. It should not be substituted for the onset. |
| international_evidence.csv | One named, retrospectively documented item of national-team evidence | Player, team, study level, event date or upper bound, evidence type, source publication date and URL. An upper-bound record establishes at least one prior appearance by that date. A later publication can document an earlier appearance. This extract covers the named records in the retrospective evidence register. |
| contract_evidence.csv | One contract term documented in a league release, roster notice or press report | Player, club, source date, end year or exact end date and source URL. A four-digit year has year precision. The extract covers the English league, MLS and press registers. |
| fee_evidence.csv | One deal with an independently reported fixed fee | Player, reported fixed consideration in euros and the supporting publication. Covers all 17 case-documented fees in the study. |
| additional_fees.csv | One independently sourced addition to the historical fee sample | Player name used for linkage, announcement date, fixed consideration in euros, sources and a display flag. This file contains the six supplementary cases. |

The injury register contains 525 items before dropping any vendor linkage fields. Of these, the private comparison classified 481 as additions relative to the two local TM archives. The public file includes independently documented updates to existing records as well. Only a subset of these records was usable by a forecast origin. The contract and international tables likewise represent selected evidence and cannot be used to estimate overall coverage.

The repository distributes dated facts and citations. Full documents, post text, API responses, bulk downloads and the three providers' player records remain with their respective sources.
