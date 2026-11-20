# 23: Multi-channel and XOA 4 focus layouts

**Status:** ready-for-agent

## Parent

The xenium-loader spec, `spec.md` in this feature directory. Its section "Focus image" lists
the layouts this ticket adds, with the writer's part under "Test builders" (the
`focus_channels` field and the layout that follows the stamped major). Ticket numbers below
18 that the spec cites are the map's decision tickets.

## What to build

The focus image loads from every layout a supported XOA output can have, with its channel
names, through the reader ticket 22 built.

- **Four files, XOA 2 and 3.** A segmentation-kit output holds four single-channel focus
  files linked through their OME XML, which tifffile reads as one channel-first series. The
  loader returns one four-channel image.
- **XOA 4 naming.** The focus files are named by channel index and channel name, and the
  channel names are in the OME XML.
- Channel names are read from the file in every layout.

The writer gains `focus_channels`, 1 by default or 4. Four writes four single-channel,
tiled, multi-level files linked through the OME XML. The file layout follows the stamped XOA
major: 4 and above writes the XOA 4 names; 2 and 3, and any below-floor stamp, write the XOA
2 and 3 names. There is no separate layout switch. Each stored level is stamped as ticket 22
stamps them.

## Blocked by

- 22: The focus image from its stored pyramid levels. This ticket extends its reader and its
  writer output.

## Prior art

Ticket 22's reader and its tests. Decision ticket 03 records that the installed tifffile
reads the four-file layout natively as one series, and that upstream's reader warned once
per read task on that layout at compute.

## Acceptance criteria

- [ ] A four-file XOA 3 output loads as one image with four channels and their names
- [ ] A one-channel and a four-channel XOA 4 output each load with the channel names the
      file carries
- [ ] In every layout the image has the structure and the stamped `scale1` value ticket 22
      pins
- [ ] Each case computes a coarse crop, so a warning raised at compute on the multi-file
      layout is seen
- [ ] The cases are `XeniumConfig` values (`focus_channels` and the stamped version) passed
      through the `xenium_sample` fixture, parametrized in the rasters class
- [ ] The writer's file layout follows the stamped major with no separate switch

## Skills

sidus-loader-modality, sidus-dataflow-management, sidus-pytest-conventions,
sidus-documentation, tdd, sidus-spatial-coordinate-systems
