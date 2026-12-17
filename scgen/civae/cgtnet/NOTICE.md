# CGTNet-XG

This directory contains the CGTNet-XG encoder adapted from the MateriaViva team’s [CGTNet implementation](https://github.com/AI4QC/materia-viva), under [CC BY-NC 4.0](LICENSE). The SCGEN adaptation retains the SO(2) attention, spherical grid, periodic geometry, radial basis, self-interaction and invariant fold used for crystal encoding. It uses PyG scatter and omits property prediction heads. The CGCNN element features in `elements.json` come from JARVIS Tools as recorded in the file.
