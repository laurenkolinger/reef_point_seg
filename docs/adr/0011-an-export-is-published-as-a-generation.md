# An export is published as a generation behind one pointer

Status: accepted
Source: tracker row A05 of /mnt/rip/vicarius_drive/.superpowers/sdd/2026-12-31-one-plan/tracker.csv and criterion wf_vega_alexandria.recoverable_export of /mnt/rip/vicarius_drive/.superpowers/sdd/2026-12-31-one-plan/criteria.yaml ("Interrupted exports preserve the previous valid release").
Last updated: 2026-12-31 (LO)

Both annotators wrote each export batch into the export folder in place: label files rewritten one by one, the manifest rewritten after them. A cut part way (the process killed, the disk full, an exception) left a mix of the new batch and the last export, and Train read every file in `all_images/` and `all_labels/`, so it trained on whatever the cut left, files no manifest named included. The cross-project composite was built beside its name, but its swap left a moment with no set at its name, a first build wrote straight into the name, and leftovers were removed.

We decided that an annotator export is written into a new generation folder, `<export>/_export/g-<NNNN>-<stamp>/`, seeded from the current generation by hard links and new symbolic links (no picture is copied), with every changed file replaced by rename. `release.json` is written last; then one rename of the link `_export/current` publishes it. The export's top-level names are fixed relative links into `_export/current/`, so every reader keeps its paths. The next export takes a lock on this machine's own disk, moves a cut attempt's pieces and generations older than the one before the current one into `<export>/_superseded/<stamp>/`, and says so in one sentence. A composite is always built beside its name, `release.json` last, and put in place by one rename or one atomic exchange. Train reads only the pictures and label files a release names.

## Considered options

- A full copy of the export, pictures included, per generation. Rejected: it multiplies storage.
- Two alternating slots refreshed in place. Rejected: a cut while refreshing the inactive slot leaves it half old and half new, and the bookkeeping of which slot is good is the problem the pointer solves.
- Renaming the old folders aside and the new ones in. Rejected: between the two renames there is no export at its name, and a cut there leaves Train nothing.
- Checksums over the old in-place layout. Rejected: they show that an export is half written but cannot keep the last one.
- Generations outside the export folder. Rejected: hard links need one file system, and the laptop round trip needs the export to travel as one folder.

## Consequences

- Each export adds one generation of links (one entry per picture and per label file, no picture bytes); the one before the current stays for a rollback and older ones move to `_superseded/`, which nothing removes.
- The first export of an existing project moves its old export into a first generation by hard links and atomic exchanges, readable at every instant; its old real folders move to `_superseded/`.
- A tool that writes into `all_labels/` or `all_images/` at the top of an export now writes into the published generation through the link; only the annotators' export routes write exports, through `scripts/_export_release.py`.
- Train refuses a release that names a file that is gone, and says how many files it left unread.
- The 129 empty label files of the November composite are named by that set's `composite.json`, which predates this rule, so they stay in its training data until the set is rebuilt (the negatives rule of 2026-12-31 then leaves them out) or a person decides each one.
