# Rice Leaf Disease Detection — Streamlit Deployment

## Files required
- `app.py`
- `requirements.txt`
- `runtime.txt`
- `rice_leaf_disease_model.keras` (downloaded from the completed Colab notebook)
- `model_metadata.json` (downloaded from the completed Colab notebook; recommended)

## Deploy
1. Run the project notebook in Google Colab through its final artifact-saving cell.
2. Download `rice_leaf_disease_model.keras` and `model_metadata.json`.
3. Put both files in the same repository folder as `app.py`.
4. Push the files to GitHub.
5. In Streamlit Community Cloud, create an app from that repository, select `app.py`, and deploy.

The app expects 224x224 RGB image input. The trained Keras model contains the model-specific preprocessing layers defined in the notebook. Do not add a second normalization step in `app.py`.

## Important
This is a research prototype trained on a small dataset. Do not use its output as a definitive agricultural diagnosis.
