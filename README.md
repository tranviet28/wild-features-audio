# Where the Wild Features Are — Acoustic Prosody & Fluency Pipeline

Built for **DrivenData × MIT Gabrieli Lab / FSU: Where the Wild Features Are** (`$50,000 USD` CASH, deadline Jan 19, 2027).

## Components
- **PCM WAV Acoustic Extractor (`pipeline.py`)**: Extracts speaking rate, voiced/pause ratios, RMS prosodic dynamics, zero-crossing rate, and spectral centroid directly from 16-bit WAV audio with zero external dependencies.
- **Interpretable Ridge Fluency Model (`RidgeFluencyModel`)**: Standardized L2 regression with ranked acoustic feature importance (directly supporting the competition's interpretability & feature-discovery track).
- **DrivenData Submission Exporter**: Writes `child_id,reading_score` CSV artifacts.

## Verification
```bash
python -m unittest discover -s tests -v
```
