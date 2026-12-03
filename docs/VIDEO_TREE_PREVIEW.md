# Video tree preview

The Videos page still opens on the lanes. **Tree (preview)** is the other layout, at `/videos?view=tree`. It is a placeholder for choosing a branch. It is not a second library.

The lanes on `/videos` list the filmed episodes 001–012. This tree is a separate sketch and does not follow that list past 004.

The tree reads bottom-up. Fundamentals 001–008 are the roots and sit on the trunk at the bottom. 001–004 are the live episodes (head and flow, watts, volts, the fire triangle). Their downloaded state comes from the same episode list as the lanes. Watched ticks use the same browser list (`firstbook.watched`). The sketch's 005–008 (heat, water, power, food and light) are still marked **Placeholder – not filmed yet**. Those four boxes are not the filmed episodes 005–008.

Project branches grow upward from the root they build on: the lanes in `config/branches.json` (micro-hydro, batteries and inverters, fire, water treatment) plus Pico MPPT alternator charging, Starlink off-grid 12/48 V, coil winding and magnets, and 12 V lighting. Each of those steps is about two minutes and is not filmed yet.

Two query switches sit on top of that:

| Param | Effect |
| --- | --- |
| `skills=1` | Shows skill chips and the legend. Off unless you ask. |
| `skill=<id>` | Dims episodes that do not use that skill. Ids: `soldering`, `measuring-voltage`, `safe-mains`, `coil-winding`, `knots-woodcraft`, `datasheet`, `fire-safety`. |
| `sourcing=branch` | Turns the salvage list into its own branch, grouped by device. The default is `twigs`: small leaves on the branch tips. |
| `open=<id>` | Opens that episode's card (title, length, downloaded / watched / placeholder state, previous and next in the branch, a flat-vector still, sourcing notes, and Watch when the episode is live). |

Under about 860 px the drawing collapses to vertical lanes. Fundamentals stay at the bottom.

The placeholder copy lives in `config/video_tree_preview.json`. `firstbook/video_tree.py` loads it and merges the live episodes. The page script is `static/js/video_tree.js` and does not need a network.
