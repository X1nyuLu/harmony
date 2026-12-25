# HARMONY data and model terms

The [MIT license](LICENSE) covers original HARMONY software contributions. It grants no rights to model weights, metadata or source datasets.

The [HarmoSpec test split](test/README.md) includes processed spectra from two sources. Cite the relevant databases when using these records.

- **NIST Chemistry WebBook, Standard Reference Database 69** supplies infrared spectra. See the [database](https://webbook.nist.gov/chemistry/), [citation](https://doi.org/10.18434/T4D303) and [NIST Standard Reference Data notice](https://www.nist.gov/srd/public-law) on prior permission.
- **AIST Spectral Database for Organic Compounds (SDBS)** supplies infrared and Raman spectra. See the [database](https://sdbs.db.aist.go.jp/) and [SDBS FAQ](https://sdbs.db.aist.go.jp/Htmls/faq_eng.html) for usage and citation guidance.

Confirm the applicable permissions before redistributing these records, including through a repository, archive or LMDB export. The test split excludes training and validation records. The Hugging Face model repository distributes the forward weights separately.
