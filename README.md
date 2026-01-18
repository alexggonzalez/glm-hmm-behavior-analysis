
# Behavioral Engagement Analysis (GLM-HMM)

This project analyzes mouse behavioral performance by comparing trials classified as
"engaged" versus "disengaged" using GLM-HMM outputs.

## Overview
- Computes accuracy, response time, and lick rate metrics
- Performs statistical comparisons between engagement states
- Generates per-session and across-session summary plots
- Designed for behavioral neuroscience experiments involving decision-making tasks

## Methods
- Trial-level metrics computed from behavioral logs
- Welch’s t-tests for within-session comparisons
- Paired t-tests across sessions
- Visualization using matplotlib

## Requirements
- Python 3.9+
- numpy, pandas, scipy, matplotlib

## Usage
1. Place GLM-HMM trial CSV files in per-session subfolders
2. Update `TARGET_FILENAME` if needed
3. Run `analysis.py`
4. Output plots and summary tables are saved automatically

## Input Data
The script expects CSV files containing trial-level behavioral data with the following required columns:
- `engagement_label` (e.g., engaged, disengaged)
- `trialCorrect` (binary accuracy)
- `RT` (response time in ms)
- `lickNumL`, `lickNumR` (lick counts)

Each CSV should be stored in a per-session subfolder.


## Limitations
- This repository analyzes outputs from a previously fit GLM-HMM and does not implement model fitting
- Engagement labels are treated as fixed and are not re-estimated



## Notes
This code was developed as part of an undergraduate neuroscience research project.


