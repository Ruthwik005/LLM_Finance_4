"""Quoteo AI models.

quoteo_train.py  = ALL training code (one file, Colab-resumable): `python ai_models/quoteo_train.py <stage> --help`.
serving/ + export/ = the only other code: they connect a trained model to the app (`python -m ai_models.export.export_to_app`,
`ai_models.serving.load_quoter`). The backend imports `ai_models.serving` and `ai_models.quoteo_train` (feature code, numpy + pandas only).
"""
__version__ = "0.1.0"
