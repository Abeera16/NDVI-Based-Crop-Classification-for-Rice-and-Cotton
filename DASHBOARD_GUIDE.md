# 🚀 Dashboard Quick Start Guide

## Installation & Setup

### 1. Install Dependencies
```bash
cd ml-sem-project
pip install -r requirements_dashboard.txt
```

### 2. Verify Models Exist
Check that you have trained models in the `models/` folder:
```
models/
├── bagging_best_2021_22.pkl
├── bagging_default_2021_22.pkl
├── rf_best_2021_22.pkl
├── rf_default_2021_22.pkl
├── svm_best_2021_22.pkl
├── svm_default_2021_22.pkl
├── xgb_best_2021_22.pkl
└── xgb_default_2021_22.pkl
```

If models don't exist, train them first:
```bash
python run_rf_model.py
python run_svm_model.py
python run_xgb_model.py
python run_bagging_model.py
```

### 3. Start the Dashboard
```bash
streamlit run app.py
```

The dashboard will automatically open in your browser at `http://localhost:8501`

## Using the Dashboard

### Step-by-Step Workflow

#### 1️⃣ Select a Model
- Open the sidebar (left panel)
- Choose a trained model from the dropdown
- Example: `rf_best_2021_22.pkl`

#### 2️⃣ Upload Test Data
- Click "Browse files" in the sidebar
- Upload a CSV file with:
  - NDVI columns: NDVI01, NDVI02, ..., NDVI12
  - Label column: 'label' (values: 'rice' or 'cotton')
- Use `sample_test_data.csv` for testing

#### 3️⃣ Review Data
- Check the data preview
- Verify sample count and features
- View class distribution

#### 4️⃣ Run Evaluation
- Click the "🚀 Run Model Evaluation" button
- Wait for preprocessing and prediction
- View results in multiple tabs

#### 5️⃣ Analyze Results
Explore the 4 tabs:

**Tab 1: Confusion Matrix**
- Visual heatmap of predictions
- True positives and false positives

**Tab 2: Classification Report**
- Detailed metrics per class
- Precision, recall, F1-score

**Tab 3: Class-wise Metrics**
- Bar charts comparing performance
- Easy comparison between classes

**Tab 4: Predictions**
- Individual predictions table
- Confidence scores (if available)
- Download full predictions as CSV

#### 6️⃣ Feature Importance (Optional)
- Available for tree-based models (RF, XGBoost)
- Shows which NDVI periods are most important

## Test Data Format

### Required Columns
Your CSV must have exactly these columns:

```csv
NDVI01,NDVI02,NDVI03,NDVI04,NDVI05,NDVI06,NDVI07,NDVI08,NDVI09,NDVI10,NDVI11,NDVI12,label
```

### Example Data
```csv
NDVI01,NDVI02,NDVI03,NDVI04,NDVI05,NDVI06,NDVI07,NDVI08,NDVI09,NDVI10,NDVI11,NDVI12,label
0.45,0.48,0.51,0.54,0.57,0.60,0.58,0.55,0.52,0.49,0.46,0.43,cotton
0.52,0.55,0.58,0.61,0.64,0.67,0.65,0.62,0.59,0.56,0.53,0.50,rice
```

### Valid Labels
- `cotton` (lowercase)
- `rice` (lowercase)

## Preprocessing Pipeline

The dashboard automatically applies:

### ✅ Applied to Test Data:
1. **Label Encoding**: cotton=0, rice=1
2. **Standard Scaling**: Normalizes features (mean=0, std=1)

### ❌ NOT Applied to Test Data:
1. **SMOTE**: Only used during training
2. **Outlier Removal**: Only used during training

This matches the standard ML evaluation protocol.

## Metrics Explained

### Accuracy
- Overall correctness of predictions
- Formula: (Correct Predictions) / (Total Predictions)

### Precision
- Of all predicted positives, how many were correct?
- Formula: True Positives / (True Positives + False Positives)

### Recall
- Of all actual positives, how many did we find?
- Formula: True Positives / (True Positives + False Negatives)

### F1-Score
- Harmonic mean of precision and recall
- Balances both metrics

## Troubleshooting

### Error: "No trained models found"
**Solution**: Train models first using the run_*.py scripts

### Error: "Missing required columns"
**Solution**: Ensure your CSV has all NDVI01-NDVI12 columns and 'label' column

### Error: "Invalid labels found"
**Solution**: Labels must be exactly 'rice' or 'cotton' (lowercase)

### Dashboard won't start
**Solution**: 
```bash
pip install --upgrade streamlit
streamlit run app.py
```

### Model loading error
**Solution**: Check that the model file path is correct:
```
E:\ABEERAAMIR_468332\ml-sem-project\models\
```

## Tips for Best Results

### 1. Data Quality
- Ensure NDVI values are between -1 and 1
- Remove any missing values
- Use consistent decimal precision

### 2. Model Selection
- **Best models** (e.g., `rf_best_2021_22.pkl`): Hyperparameter tuned
- **Default models** (e.g., `rf_default_2021_22.pkl`): Standard parameters

### 3. Sample Size
- Minimum 10 samples recommended
- More samples = more reliable metrics

### 4. Class Balance
- Try to have similar numbers of rice and cotton samples
- Imbalanced data may affect metrics

## Advanced Features

### Download Predictions
- Click "📥 Download Full Predictions" button
- Get CSV with all predictions and confidence scores
- Use for further analysis

### Feature Importance
- Available for Random Forest and XGBoost models
- Shows which NDVI periods matter most
- Helps understand model decisions

### Interactive Visualizations
- Hover over charts for details
- Zoom and pan on plots
- Click legend items to toggle visibility

## Performance Expectations

### Model Comparison
Based on typical performance:

| Model | Expected Accuracy | Speed |
|-------|------------------|-------|
| Random Forest | 85-95% | Fast |
| XGBoost | 85-95% | Fast |
| SVM | 80-90% | Medium |
| Bagging | 85-92% | Fast |

### Processing Time
- Upload: < 1 second
- Preprocessing: 1-2 seconds
- Prediction: 1-3 seconds
- Visualization: 1-2 seconds

**Total: ~5-10 seconds for complete evaluation**

## Dashboard Controls

### Sidebar Controls
- 🤖 Model selection dropdown
- 📁 File upload button
- 💡 Help tooltips

### Main Panel
- 🔍 Data preview expander
- 🚀 Evaluation button
- 📊 Tabbed results view
- 📥 Download buttons

### Keyboard Shortcuts
- `Ctrl + R`: Refresh dashboard
- `Ctrl + K`: Open command palette
- `Esc`: Close modals

## Example Workflow

```bash
# 1. Start dashboard
streamlit run app.py

# 2. In browser:
#    - Select: rf_best_2021_22.pkl
#    - Upload: sample_test_data.csv
#    - Click: Run Model Evaluation
#    - View: All tabs
#    - Download: Predictions CSV

# 3. Try different models:
#    - Select: xgb_best_2021_22.pkl
#    - Click: Run Model Evaluation
#    - Compare: Results with RF model
```

## Support

### Common Questions

**Q: Can I upload Excel files?**
A: No, only CSV format is supported. Convert Excel to CSV first.

**Q: How many samples can I upload?**
A: No hard limit, but 10-10,000 samples work best.

**Q: Can I train new models from the dashboard?**
A: No, use the run_*.py scripts for training.

**Q: Can I compare multiple models?**
A: Run evaluation separately for each model and compare results.

### Getting Help

1. Check error messages in the dashboard
2. Review this guide
3. Check README.md for detailed documentation
4. Verify data format matches sample_test_data.csv

---

**Happy Analyzing! 🌾📊**
