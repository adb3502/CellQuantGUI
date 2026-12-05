# Credits for the bundled images and typefaces

Every image here is a public micrograph used under its licence. The app shows the same
list under Help > About CellQuant > Image credits. Nothing is fetched at runtime.

Modifications common to all images: resized (longest side as shipped), re-encoded as WebP;
cell and nucleus outlines computed with Cellpose (cpsam) on a reduced copy and drawn over
the image in the app. Per-channel layers (where present) keep one RGB channel each.

## Osteosarcoma cells (`osteosarcoma`)

- Author: Howard Vindin
- Source: https://commons.wikimedia.org/wiki/File:Osteosarcoma_cells_stained_for_actin,_microtubules,_and_nuclei_(dark).png
- Licence: CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/)
- Channels: Nuclei (DAPI), Microtubules (Anti-tubulin), F-actin (Phalloidin)

## Bovine pulmonary artery endothelial cells (`bpae-rod-1`)

- Author: Erin Rod
- Source: https://commons.wikimedia.org/wiki/File:Bovine_Pulmonary_Artery_Endothelial_Cells_Fluorescent_Image.jpg
- Licence: CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/)
- Channels: Nuclei (Nuclear stain), F-actin (Phalloidin), Mitochondria (Mitochondrial stain)

## Bovine pulmonary artery endothelial cells (`bpae-rod-2`)

- Author: Erin Rod
- Source: https://commons.wikimedia.org/wiki/File:Bovine_Pulmonary_Artery_Endothelial_Cells_Fluorescent_Image_2.jpg
- Licence: CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/)
- Channels: Nuclei (Nuclear stain), F-actin (Phalloidin), Mitochondria (Mitochondrial stain)

## Bovine pulmonary artery endothelial cells (`bpae-rod-3`)

- Author: Erin Rod
- Source: https://commons.wikimedia.org/wiki/File:Bovine_Pulmonary_Artery_Endothelial_Cells_Fluorescent_Image_3.jpg
- Licence: CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/)
- Channels: Nuclei (Nuclear stain), F-actin (Phalloidin), Mitochondria (Mitochondrial stain)

## Indian muntjac fibroblasts (`muntjac`)

- Author: ZEISS Microscopy (sample courtesy of Michael W. Davidson, Florida State University)
- Source: https://commons.wikimedia.org/wiki/File:Indian_Muntjac_fibroblast_cells_(24271618921).jpg
- Licence: CC BY 2.0 (https://creativecommons.org/licenses/by/2.0/)
- Channels: Nuclei (DAPI), F-actin (Alexa Fluor 488 phalloidin), Mitochondria (MitoTracker Red CMXRos)
- Further changes: Cropped to remove the burned-in scale bar.

## Sample experiment (`src/cellquant/samples/bpae`)

Built from the three images by Erin Rod above (CC BY 4.0): each cropped to two 960 x 960 px
halves, resized to 512 x 512 px and split into one 8-bit TIFF per channel. The two
"conditions" are halves of the same images, not treatments. See README.txt there.

## Typefaces

- Source Sans 3 and Source Code Pro, Copyright 2010-2020 Adobe, SIL Open Font License 1.1
  (text in OFL-Source.txt). Bundled from the @fontsource packages.
