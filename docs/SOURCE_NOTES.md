# Source notes

The initial implementation was assembled from the supplied merged LadderGP
script and split into modules by responsibility. The package also includes two
small reporting corrections:

- structures rejected because the fingerprint reports an invalid denominator
  are counted separately from structures rejected by racing;
- the plotting hypervolume helper clips quality at the documented reference
  value of zero, matching the archive calculation.

The algorithm and recorded reference values otherwise remain research
prototype material. No external source code, datasets, or certification tools
are bundled.
