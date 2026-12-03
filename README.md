# Sepsis, liver biochemistry and recorded AKI

Analysis code for *First-day liver biochemical patterns and subsequent acute kidney injury in sepsis: timing of severity assessment and urine-output ascertainment in two ICU cohorts*.

## Requirements and data access

Use Python 3.11 (analysis environment 3.11.3), PostgreSQL 15 and the packages in requirements.txt. MIMIC-IV v2.2 requires the hospital, ICU and derived schemas used by mimiciv_frozen.sql, including derived Sepsis-3, KDIGO, ventilation and timed urine-output concepts. eICU-CRD v2.0 requires the eicu schema. Access is governed by the respective PhysioNet data use agreements at https://physionet.org/content/mimiciv/2.2/ and https://physionet.org/content/eicu-crd/2.0/. Each database must be available under its corresponding name (mimiciv or eicu). Configure your read-only connection using libpq service settings or PGHOST, PGPORT and PGUSER with a local password file.

Set STUDY_PRIVATE_DIR to a secured directory for derived patient-level records and STUDY_OUTPUT_DIR to a separate, secured directory for intermediate and aggregate results. Use absolute paths outside this repository. Paths and connection details are supplied by the person running the analysis. Run commands from the repository root. Allow sufficient local storage for the SQL extracts.

## Rebuild the primary and paired analyses

Install the dependencies with `python -m pip install -r requirements.txt`. In steps marked DB, replace DB with mimiciv and then eicu, completing both databases before proceeding to the next step.

| Step | Command | Output or purpose |
|---|---|---|
| 1 | `python pipeline/01_extract.py DB` | Read-only SQL extraction and laboratory timing. Restricted files go under results_v3 in the private directory. |
| 2 | `python pipeline/02_compute.py DB` | Creatinine staging, cohorts, first events, person-time and original four-cause models. |
| 3 | `python pipeline/summarize_v3.py` | Aggregate descriptive and original-model tables for both cohorts. |
| 4 | `python pipeline/05_independent_check.py` | Numerical cross-check of standardized risks and risk differences using the v3 model outputs. |
| 5 | `python pipeline/03_physiology.py DB` | Adds documented first-day physiology and writes the sorted primary cohorts under results_v4. |
| 6 | `python pipeline/primary.py` | Table 2 inference. Fits four cause-specific models and checks the four standardized risk differences, standard errors, Holm P values and joint P per database against expected_primary.csv. The global_p from the earlier models.py coefficient test addresses a different hypothesis. |
| 7 | `python pipeline/panel.py DB` | Rebuilds physiologic information available by liver panel sampling. |
| 8 | `python pipeline/severity.py DB` | Standardization by adjustment window, with paired MIMIC-IV estimates under the original urine-inclusive definition. |
| 9 | `python pipeline/urine_review.py` | Restricted urine window and patient-paired comparisons. Reconstructs first events using MIMIC-IV; writes urine_counts.csv and urine_rd.csv. |

Steps 7–9 use the full-day and sampling-time models from the subsequent analyses. The joint test of standardized RDs and within-database Holm correction were supplementary inference on the original primary contrasts. The stricter urine-window comparison was post hoc.

## Additional version 4 analyses

After steps 1–5, full_day.py DB fits fixed-horizon physiology models and marker curves. 03_overlap.py DB evaluates generalized overlap; 04_observation.py summarizes testing opportunities across both cohorts; 05_hazard.py DB fits expanded hazard models; 07_common_target.py compares both cohorts at a shared case mix; 11_progression.py DB analyzes the secondary risk set. These files are under pipeline. Some later supplementary analyses in the article extend the original v4 specifications. The commands above cover the main contrasts, timing and paired ascertainment analyses. The repository does not reconstruct the Word submission or the journal's typeset figures.

## Release checks and citation

expected_primary.csv contains eight published aggregate contrasts. The release was checked by running primary.py and severity.py on the frozen cohort inputs and urine_review.py with local MIMIC-IV access. The source-to-cohort extraction is provided for authorized users; a clean-install extraction of both databases was not repeated for this release. No individual records are distributed. environment.json records the analytical runtime. Use the DOI of the archived release once available; until then identify the code by its release tag and commit.

