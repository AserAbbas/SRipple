# Building and checking the SRipple guide

From the root of a fresh checkout, run these commands in a Python 3.12 virtual environment.

```sh
python -m pip install -r tools/docs-requirements.txt
python tools/build_docs.py site
python -m http.server 8000 --directory site --bind 127.0.0.1
```

Open [the local guide](http://127.0.0.1:8000/). Choose a new or empty output folder for each build. The script runs MkDocs in strict mode. It stages the existing guides, citation files, example notebook, preview and data files in a temporary directory. Edit the corresponding files in the repository to update the guide.

## Checking equations

The documentation build converts TeX into native MathML before indexing the pages. The typesetter is a documentation dependency only. Use single dollar signs for inline math and double dollar signs on their own lines for display math. Separate adjacent displays with a blank line. The build also accepts backslash-bracket displays. Check the Kelvin–Voigt and Kjartansson moduli, the residue fraction and the sensor table on both wide and narrow screens. Check search results for stray TeX.

## Automated checks

- [Documentation](https://github.com/AserAbbas/SRipple/actions/workflows/docs.yml) builds the guide and attaches a downloadable HTML archive to the run. Read the Docs uses the same build command through `.readthedocs.yaml`.
- [Tests](https://github.com/AserAbbas/SRipple/actions/workflows/tests.yml) runs the numerical tests. The Linux Python 3.12 job saves a per-file coverage table in the job summary and a Cobertura XML report in the coverage artifact. Line coverage measures which statements the tests executed. It does not measure numerical accuracy.
- [Code quality](https://github.com/AserAbbas/SRipple/actions/workflows/quality.yml) runs Ruff. Syntax errors, invalid comparisons and undefined names fail the check. Unused imports and variables appear in the summary for review.
- [Codecov](https://github.com/AserAbbas/SRipple/actions/workflows/codecov.yml) accepts reports from successful main-branch push runs of Tests. The upload uses GitHub OpenID Connect. To retry the upload, run the workflow with the numeric Tests run ID.

The manually started distribution workflow also runs the tests, documentation and quality workflows at the same revision. A public upload requires all three checks and the distribution build to pass, the intended version tag and an explicit publish selection. None of these checks publishes a package to PyPI.

## Before tagging a release

Add `date-released: YYYY-MM-DD` to the top level of `CITATION.cff` using the actual release date. Confirm the version, rebuild the distributions and check the citation in the source archive and wheel before tagging that commit. The publication workflow checks the tag, version and date. Untagged candidate checks can run without a date.

For a new numerical reference, run both installed notebooks against the previous arrays first. Inspect any differences in units and relative to each array peak, and explain changes before replacing a reference. Rebuild the package and verify a second installation against the refreshed arrays. Keep these checks separate from comparisons with independent solutions.

## Refresh both notebook previews

After both installed examples pass, use the environment with Mistune 3 and Pygments to run `python tools/build_previews.py check-output`. Supply the folder produced by `verification/check_notebooks.py`. The previews use the visible settings in this checkout and the eight exported figures. Check that the settings match the executed examples. Then rebuild the guide and packages.
