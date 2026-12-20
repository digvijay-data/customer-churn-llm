# Web app, API and deployment

## Web app
Run python app.py and open http://127.0.0.1:5000. Fill in the customer profile or pick one of three sample customers, then press Predict churn risk. The result shows the churn probability, the risk band, revenue at risk, the model's top factors (SHAP values), the risk drivers and a retention action for each.

## JSON API
POST /api/predict with a JSON object containing all 19 customer fields returns churn (true/false), probability, risk_band and drivers. Missing or invalid fields return HTTP 400 with a message. GET /health returns the status and the name of the loaded model.

## Batch scoring
The /batch page and POST /api/predict-batch accept a CSV of customers. Every customer is scored and sorted by churn probability into a call list with risk band, revenue at risk and the top driver; invalid rows are skipped and reported. The results can be downloaded as CSV. A sample file with 40 customers is included.

## Training
Run python -m src.pipeline.train_pipeline to tune and retrain all 8 models, which takes about 6 minutes. It saves preprocessor.pkl, model.pkl, metrics.json and segment_churn_rates.json in the artifacts folder.

## Deployment
To deploy the project, use the included Dockerfile (gunicorn on port 8000) or the render.yaml blueprint for Render, which uses /health as the health check.

## Testing
The project has 23 pytest tests covering data cleaning, the stratified split, the model trainer and threshold, predictions for sample customers, model explanations, batch scoring, validation errors and the Flask routes. GitHub Actions runs ruff and pytest on every push.
