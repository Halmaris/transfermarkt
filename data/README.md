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


### Publisher records for the endpoint audit

The club-level counts in `results/published.zip` measure what the study archives actually retained. Dated Transfermarkt releases provide independent checks on the timing of the published rounds. The Polish release on 4 June matches the update visible for all 18 clubs in the archive. The Italian Serie B release on the same day and the Spanish Segunda División release on 22 June illustrate different reasons a round may be missing from the study records. [Ekstraklasa, 4 June 2026](https://www.transfermarkt.co.uk/ekstraklasa-market-values-monka-reaches-euro-10m-benchmark-haaland-cousin-brunes-stands-out/view/news/480539), [Serie B, 4 June 2026](https://www.transfermarkt.it/nuovi-valori-serie-b-boom-hasa-e-rao-plus-agli-azzurri-di-baldini-stankovic-e-liberali/view/news/480543), [Segunda División, 22 June 2026](https://www.transfermarkt.es/valores-de-mercado-segunda-division-lopy-es-el-gran-triunfador-chupe-alcanza-los-10-m-euro-/view/news/481597). Accessed 12 December 2026.
