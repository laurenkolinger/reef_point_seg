# Every point comes from the tested position table

Status: accepted
Source: [2026-12-17-vega-reads-tested-positions.md](/mnt/rip/vicarius_drive/docs/superpowers/plans/2026-12-17-vega-reads-tested-positions.md), Lauren's choice of 2026-12-17 ("VEGA reads the tested table"), after the placement check at `/mnt/rip/chain_build/vega_placement_2026-12-17/report.md`.
Last updated: 2026-12-17 (LO)

Choose Images (step 3) built each photo's name from the workbook frame number, and Place Points (step 4) took positions from `cpc_all` for frames before 2020 and read the drawn letters on the `_pts` copies from 2020 on. Workbook frame numbers differ from photo numbers in every survey of 2009 to 2012 and in 38 transects that slip partway, so those labels went to the wrong photo; the letter reader placed points of 2020 to 2022 a median 34 to 37 px from the cross. The tested position table (`supporting_data/point_positions_v1/positions_v1.csv`, built and tested on 2026-12-16) already holds, for each of 1,140,352 points, the photo it was scored on, its place on that photo and the analyst's code.

We decided that step 3 takes photo, position and code from that table for every year, writes the points of the frames it chooses to `selected_points.csv`, and gives each frame the route `table`; step 4 copies those points and the named photo as they are. A frame's name is still built (`TCRMP{date}_clip_{site}_T{t}{nn}`), but from the table's photo number, and the photo file is the one the table names: nothing looks a photo up by name. A missing or malformed table stops step 3; there is no fallback to `cpc_all`, to `all_points.csv` or to the letter reader.

## Considered options

- Correct the frame numbers in `all_points.csv` and keep the two old routes. Rejected: it fixes the photo but keeps the letter reader's offset and `cpc_all`'s gap before 2013.
- Fix the letter reader. Rejected: the marked copies were already read again, with crosses, for the tested table; a second reader would repeat that work and need its own tests.
- Read the table in step 4 only. Rejected: step 3 would still choose frames by workbook numbers, so the chosen labels and the photo would still disagree.

## Consequences

- New selections need no graphics card to route; 2009 to 2013 become available when the year range includes them (2009 to 2011 photos are 655 px wide).
- Projects chosen before 2026-12-17 keep their `cpc` and `ocr_needed` routes, which step 4 still serves, so their outlines and records do not change.
- The 649 photos of `TCRMP2018_clip/WS` are absent from VEGA's photo copy and cannot be chosen until they are copied in; SHR, 29 October 2024, keeps the plain survey's photos where the 3D survey's photos build the same names.
- A later version of the table changes only selections made after it; a project keeps the points in its own `selected_points.csv`.
