import streamlit as st
import pandas as pd
import pickle
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import os
import io

# Page configuration
st.set_page_config(
    page_title="NDVI Crop Classification Dashboard",
    page_icon="🛰️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ---------------------------------------------------------------------------
# Design system
# ---------------------------------------------------------------------------
# Palette is grounded in the subject matter: deep field-green + satellite
# indigo for structure, harvest gold as the single accent, rice-blue and
# cotton-gold to distinguish the two crop classes throughout every chart.
st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@500;600;700&family=Inter:wght@400;500;600;700&display=swap');

    :root {
        --pine-950: #0F241C;
        --pine-900: #16332A;
        --pine-800: #1B3A2F;
        --pine-700: #2F5443;
        --pine-600: #3E6259;
        --sage-100: #EEF1E9;
        --sage-50:  #F5F6F1;
        --paper:    #FCFCFA;
        --ink:      #1C2420;
        --ink-muted:#5B665F;
        --gold:     #C9A227;
        --gold-soft:#F2E4B8;
        --rice:     #2E6F95;
        --cotton:   #C9A227;
        --border:   #DCE3D8;
        --success:  #2F7D4F;
        --warning:  #B8860B;
        --error:    #B23A2E;
    }

    html, body, [class*="css"]  {
        font-family: 'Inter', sans-serif;
        color: var(--ink);
    }

    .stApp {
        background: var(--sage-50);
    }

    h1, h2, h3, h4, h5, h6 {
        font-family: 'Space Grotesk', sans-serif !important;
        color: var(--pine-900) !important;
        letter-spacing: -0.01em;
    }

    /* ---- Main block spacing ---- */
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 3rem;
        max-width: 1180px;
    }

    /* ---- Hero header ---- */
    .app-hero {
        background: linear-gradient(120deg, var(--pine-900) 0%, var(--pine-700) 100%);
        border-radius: 14px;
        padding: 2.1rem 2.4rem;
        margin-bottom: 1.75rem;
        position: relative;
        overflow: hidden;
        border-bottom: 3px solid var(--gold);
    }
    .app-hero::after {
        content: "";
        position: absolute;
        top: 0; right: 0; bottom: 0;
        width: 45%;
        background:
            repeating-linear-gradient(115deg, rgba(255,255,255,0.05) 0 2px, transparent 2px 26px);
        pointer-events: none;
    }
    .app-hero h1 {
        color: #FFFFFF !important;
        font-size: 2.1rem;
        font-weight: 700;
        margin: 0 0 0.4rem 0;
    }
    .app-hero p {
        color: #C9D6CE;
        font-size: 1.02rem;
        max-width: 640px;
        margin: 0;
        line-height: 1.5;
    }
    .app-hero .tag {
        display: inline-block;
        background: rgba(201, 162, 39, 0.16);
        color: var(--gold);
        border: 1px solid rgba(201, 162, 39, 0.4);
        border-radius: 20px;
        padding: 0.15rem 0.75rem;
        font-size: 0.78rem;
        font-weight: 600;
        margin-bottom: 0.9rem;
    }

    /* ---- Sidebar ---- */
    section[data-testid="stSidebar"] {
        background: var(--pine-900);
        border-right: 1px solid var(--pine-950);
    }
    section[data-testid="stSidebar"] * {
        color: #E7ECE6;
    }
    section[data-testid="stSidebar"] h1,
    section[data-testid="stSidebar"] h2,
    section[data-testid="stSidebar"] h3 {
        color: #FFFFFF !important;
    }
    section[data-testid="stSidebar"] .stMarkdown p {
        color: #B7C4BB;
    }
    section[data-testid="stSidebar"] hr {
        border-color: rgba(255,255,255,0.12);
    }
    .sidebar-brand {
        display: flex;
        align-items: center;
        gap: 0.6rem;
        padding-bottom: 0.4rem;
    }
    .sidebar-brand .mark {
        width: 40px; height: 40px;
        border-radius: 10px;
        background: linear-gradient(135deg, var(--gold) 0%, #A9821E 100%);
        display: flex; align-items: center; justify-content: center;
        font-size: 1.25rem;
    }
    .sidebar-brand .name {
        font-family: 'Space Grotesk', sans-serif;
        font-weight: 700;
        font-size: 1.05rem;
        color: #FFFFFF;
        line-height: 1.15;
    }
    .sidebar-brand .sub {
        font-size: 0.74rem;
        color: #9FB0A6;
    }
    .sidebar-section-label {
        text-transform: none;
        font-size: 0.82rem;
        font-weight: 600;
        color: #9FB0A6;
        margin: 1.1rem 0 0.35rem 0;
    }

    /* Sidebar form controls need a light surface to stay legible */
    section[data-testid="stSidebar"] [data-baseweb="select"] > div,
    section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] {
        background: var(--pine-800);
        border: 1px solid rgba(255,255,255,0.14);
        border-radius: 8px;
    }
    section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"]:hover {
        border-color: var(--gold);
    }

    /* ---- Buttons ---- */
    .stButton > button, .stDownloadButton > button {
        background: var(--pine-800);
        color: #FFFFFF;
        border: 1px solid var(--pine-800);
        border-radius: 8px;
        font-weight: 600;
        padding: 0.6rem 1.1rem;
        transition: background 0.15s ease, border-color 0.15s ease;
    }
    .stButton > button:hover, .stDownloadButton > button:hover {
        background: var(--gold);
        border-color: var(--gold);
        color: var(--pine-950);
    }
    .stButton > button[kind="primary"] {
        background: var(--gold);
        border-color: var(--gold);
        color: var(--pine-950);
    }
    .stButton > button[kind="primary"]:hover {
        background: #B08F20;
        border-color: #B08F20;
        color: #FFFFFF;
    }

    /* ---- Metric cards ---- */
    div[data-testid="stMetric"] {
        background: var(--paper);
        border: 1px solid var(--border);
        border-top: 3px solid var(--gold);
        border-radius: 8px;
        padding: 0.9rem 1rem 0.7rem 1rem;
    }
    div[data-testid="stMetricLabel"] {
        color: var(--ink-muted);
        font-weight: 600;
    }
    div[data-testid="stMetricValue"] {
        color: var(--pine-900);
        font-family: 'Space Grotesk', sans-serif;
    }

    /* ---- Tabs ---- */
    button[data-baseweb="tab"] {
        font-weight: 600;
        color: var(--ink-muted);
    }
    button[data-baseweb="tab"][aria-selected="true"] {
        color: var(--pine-900);
    }
    div[data-baseweb="tab-highlight"] {
        background-color: var(--gold) !important;
        height: 3px !important;
    }
    div[data-baseweb="tab-border"] {
        background-color: var(--border) !important;
    }

    /* ---- Expander ---- */
    details[data-testid="stExpander"] {
        border: 1px solid var(--border);
        border-radius: 8px;
        background: var(--paper);
    }
    details[data-testid="stExpander"] summary {
        font-weight: 600;
        color: var(--pine-900);
    }

    /* ---- Alerts ---- */
    div[data-testid="stAlert"] {
        border-radius: 8px;
        border-left-width: 4px;
    }

    /* ---- Dataframes ---- */
    div[data-testid="stDataFrame"] {
        border: 1px solid var(--border);
        border-radius: 8px;
        overflow: hidden;
    }

    /* ---- Section divider spacing ---- */
    hr {
        margin: 1.4rem 0;
        border-color: var(--border);
    }

    /* ---- Feature panel (welcome screen) ---- */
    .feature-panel {
        background: var(--paper);
        border: 1px solid var(--border);
        border-radius: 10px;
        padding: 1.3rem 1.5rem;
        height: 100%;
    }
    .feature-panel h4 {
        margin-top: 0;
        font-size: 1.02rem;
    }
    .feature-panel ul {
        margin: 0.4rem 0 0 0;
        padding-left: 1.1rem;
        color: var(--ink);
        line-height: 1.85;
    }
    .step-panel ol {
        margin: 0.4rem 0 0 0;
        padding-left: 1.1rem;
        color: var(--ink);
        line-height: 1.85;
    }

    /* ---- Footer ---- */
    .app-footer {
        background: var(--pine-900);
        border-radius: 12px;
        padding: 1.1rem 1.5rem;
        text-align: center;
        margin-top: 1rem;
    }
    .app-footer p {
        color: #B7C4BB;
        margin: 0.15rem 0;
        font-size: 0.88rem;
    }
    .app-footer .brand {
        color: #FFFFFF;
        font-family: 'Space Grotesk', sans-serif;
        font-weight: 600;
    }
    </style>
""", unsafe_allow_html=True)

# Shared chart palette — reused across every figure so the two crop classes
# read consistently: rice stays blue (water-fed), cotton stays gold (fibre/harvest).
PINE = "#1B3A2F"
PINE_LIGHT = "#3E6259"
GOLD = "#C9A227"
RICE_COLOR = "#2E6F95"
COTTON_COLOR = "#C9A227"
CHART_FONT = dict(family="Inter, sans-serif", color="#1C2420")
NDVI_SCALE = [[0, "#F2E4B8"], [0.5, "#3E6259"], [1, "#16332A"]]

# Header
st.markdown("""
    <div class="app-hero">
        <span class="tag">🛰️ Remote Sensing · Model Evaluation</span>
        <h1>NDVI Crop Classification Dashboard</h1>
        <p>Evaluate trained classifiers that tell rice and cotton apart from twelve-month
        NDVI time series — upload a test set, pick a model, and review accuracy,
        confusion patterns, and per-field predictions in one place.</p>
    </div>
""", unsafe_allow_html=True)

# Sidebar
with st.sidebar:
    st.markdown("""
        <div class="sidebar-brand">
            <div class="mark">🛰️</div>
            <div>
                <div class="name">Field Classifier</div>
                <div class="sub">NDVI · Rice vs. Cotton</div>
            </div>
        </div>
    """, unsafe_allow_html=True)
    st.markdown("---")

    # Model selection
    st.markdown('<div class="sidebar-section-label">Model</div>', unsafe_allow_html=True)

    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    models_dir = os.path.join(BASE_DIR, "models")
    try:
        available_models = [f for f in os.listdir(models_dir) if f.endswith('.pkl')]
        if not available_models:
            st.error("No trained models found in models folder!")
            st.stop()
        
        selected_model = st.selectbox(
            "Trained model",
            available_models,
            help="Select a pre-trained model for evaluation"
        )
        
        model_path = os.path.join(models_dir, selected_model)
        
    except Exception as e:
        st.error(f"Error loading models: {str(e)}")
        st.stop()
    
    st.markdown('<div class="sidebar-section-label">Test data</div>', unsafe_allow_html=True)
    uploaded_file = st.file_uploader(
        "Upload CSV file",
        type=['csv'],
        help="Upload raw test data with NDVI features and 'label' column"
    )
    
    st.markdown("---")
    st.info("Your CSV needs NDVI01–NDVI12 columns plus a **label** column of 'rice' or 'cotton'.")

# Main content
if uploaded_file is not None:
    try:
        # Load data
        with st.spinner("Loading test data..."):
            test_data = pd.read_csv(uploaded_file)
            st.success(f"Data loaded — {test_data.shape[0]} rows × {test_data.shape[1]} columns.")
        
        # Display data preview
        with st.expander("View raw data preview", expanded=False):
            st.dataframe(test_data.head(10), use_container_width=True)
            
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Total samples", test_data.shape[0])
            with col2:
                st.metric("Features", test_data.shape[1] - 1)
            with col3:
                if 'label' in test_data.columns:
                    st.metric("Classes", test_data['label'].nunique())
        
        # Validate data
        st.markdown("### Data preprocessing")
        
        with st.spinner("Validating and preprocessing data..."):
            # Check for required columns
            required_cols = ['label'] + [f'NDVI{str(i).zfill(2)}' for i in range(1, 13)]
            missing_cols = [col for col in required_cols if col not in test_data.columns]
            
            if missing_cols:
                st.error(f"Missing required columns: {', '.join(missing_cols)}")
                st.stop()
            
            # Separate features and labels
            X_test = test_data.drop('label', axis=1)
            y_test = test_data['label']
            
            # Validate labels
            valid_labels = ['rice', 'cotton']
            invalid_labels = set(y_test.unique()) - set(valid_labels)
            if invalid_labels:
                st.error(f"Invalid labels found: {invalid_labels}. Only 'rice' and 'cotton' are allowed.")
                st.stop()
            
            # Preprocessing steps
            preprocessing_steps = []
            
            # 1. Label Encoding
            label_encoder = LabelEncoder()
            y_test_encoded = label_encoder.fit_transform(y_test)
            preprocessing_steps.append("Label encoding applied (cotton = 0, rice = 1)")
            
            # 2. Feature Scaling
            scaler = StandardScaler()
            X_test_scaled = scaler.fit_transform(X_test)
            preprocessing_steps.append("Standard scaling applied (mean = 0, std = 1)")
            
            # Display preprocessing info
            col1, col2 = st.columns(2)
            with col1:
                st.success("**Preprocessing steps**")
                for step in preprocessing_steps:
                    st.write(f"— {step}")
            
            with col2:
                st.info("Test data is **not** processed with SMOTE or outlier removal, matching the training protocol.")
                
                # Class distribution
                class_dist = pd.DataFrame({
                    'Class': y_test.value_counts().index,
                    'Count': y_test.value_counts().values
                })
                class_colors = {'rice': RICE_COLOR, 'cotton': COTTON_COLOR}
                fig_dist = px.pie(class_dist, values='Count', names='Class',
                                 title='Class distribution in test data',
                                 color='Class',
                                 color_discrete_map=class_colors,
                                 hole=0.45)
                fig_dist.update_layout(font=CHART_FONT, title_font=dict(family="Space Grotesk, sans-serif", size=16, color=PINE),
                                        legend=dict(orientation="h", y=-0.1))
                st.plotly_chart(fig_dist, use_container_width=True)
        
        st.markdown("---")
        
        # Model Evaluation
        st.markdown("### Model evaluation")
        
        if st.button("Run model evaluation", type="primary", use_container_width=True):
            try:
                # Load model
                with st.spinner(f"Loading model: {selected_model}..."):
                    with open(model_path, 'rb') as f:
                        model = pickle.load(f)
                    st.success(f"Model loaded — {type(model).__name__}")
                
                # Make predictions
                with st.spinner("Making predictions..."):
                    y_pred = model.predict(X_test_scaled)
                    y_pred_proba = None
                    
                    # Get prediction probabilities if available
                    if hasattr(model, 'predict_proba'):
                        y_pred_proba = model.predict_proba(X_test_scaled)
                
                # Calculate metrics
                accuracy = accuracy_score(y_test_encoded, y_pred)
                cm = confusion_matrix(y_test_encoded, y_pred)
                report = classification_report(y_test_encoded, y_pred, 
                                              target_names=label_encoder.classes_,
                                              output_dict=True)
                
                # Display metrics
                st.markdown("### Performance metrics")
                
                col1, col2, col3, col4 = st.columns(4)
                
                with col1:
                    st.metric("Accuracy", f"{accuracy*100:.2f}%")
                
                with col2:
                    precision = report['weighted avg']['precision']
                    st.metric("Precision", f"{precision*100:.2f}%")
                
                with col3:
                    recall = report['weighted avg']['recall']
                    st.metric("Recall", f"{recall*100:.2f}%")
                
                with col4:
                    f1 = report['weighted avg']['f1-score']
                    st.metric("F1-score", f"{f1*100:.2f}%")
                
                st.markdown("---")
                
                # Visualizations
                st.markdown("### Visualizations")
                
                tab1, tab2, tab3, tab4 = st.tabs(["Confusion matrix", "Classification report",
                                                   "Class-wise metrics", "Predictions"])
                
                with tab1:
                    # Confusion Matrix
                    fig_cm = go.Figure(data=go.Heatmap(
                        z=cm,
                        x=label_encoder.classes_,
                        y=label_encoder.classes_,
                        colorscale=NDVI_SCALE,
                        text=cm,
                        texttemplate='%{text}',
                        textfont={"size": 16, "color": "#FFFFFF"},
                        hoverongaps=False
                    ))
                    
                    fig_cm.update_layout(
                        title='Confusion matrix',
                        xaxis_title='Predicted label',
                        yaxis_title='True label',
                        height=460,
                        font=CHART_FONT,
                        title_font=dict(family="Space Grotesk, sans-serif", size=16, color=PINE)
                    )
                    
                    st.plotly_chart(fig_cm, use_container_width=True)
                    
                    # Add interpretation
                    col1, col2 = st.columns(2)
                    with col1:
                        st.info(f"**True positives — cotton:** {cm[0][0]}")
                        st.info(f"**True positives — rice:** {cm[1][1]}")
                    with col2:
                        st.warning(f"**False positives — cotton:** {cm[0][1]}")
                        st.warning(f"**False positives — rice:** {cm[1][0]}")
                
                with tab2:
                    # Classification Report
                    report_df = pd.DataFrame(report).transpose()
                    report_df = report_df.round(4)
                    
                    st.dataframe(
                        report_df.style.background_gradient(cmap='Greens', subset=['precision', 'recall', 'f1-score']),
                        use_container_width=True
                    )
                
                with tab3:
                    # Class-wise metrics bar chart
                    metrics_data = []
                    for class_name in label_encoder.classes_:
                        metrics_data.append({
                            'Class': class_name,
                            'Precision': report[class_name]['precision'],
                            'Recall': report[class_name]['recall'],
                            'F1-Score': report[class_name]['f1-score']
                        })
                    
                    metrics_df = pd.DataFrame(metrics_data)
                    
                    fig_metrics = go.Figure()
                    fig_metrics.add_trace(go.Bar(name='Precision', x=metrics_df['Class'], 
                                                y=metrics_df['Precision'], marker_color=PINE))
                    fig_metrics.add_trace(go.Bar(name='Recall', x=metrics_df['Class'], 
                                                y=metrics_df['Recall'], marker_color=RICE_COLOR))
                    fig_metrics.add_trace(go.Bar(name='F1-Score', x=metrics_df['Class'], 
                                                y=metrics_df['F1-Score'], marker_color=GOLD))
                    
                    fig_metrics.update_layout(
                        title='Class-wise performance metrics',
                        xaxis_title='Class',
                        yaxis_title='Score',
                        barmode='group',
                        height=460,
                        font=CHART_FONT,
                        title_font=dict(family="Space Grotesk, sans-serif", size=16, color=PINE),
                        legend=dict(orientation="h", y=-0.15)
                    )
                    
                    st.plotly_chart(fig_metrics, use_container_width=True)
                
                with tab4:
                    # Predictions table
                    predictions_df = pd.DataFrame({
                        'True Label': label_encoder.inverse_transform(y_test_encoded),
                        'Predicted Label': label_encoder.inverse_transform(y_pred),
                        'Correct': y_test_encoded == y_pred
                    })
                    
                    if y_pred_proba is not None:
                        predictions_df['Confidence (Cotton)'] = y_pred_proba[:, 0]
                        predictions_df['Confidence (Rice)'] = y_pred_proba[:, 1]
                    
                    st.dataframe(
                        predictions_df.head(50).style.applymap(
                            lambda x: 'background-color: #DCEBDF' if x == True else 'background-color: #F6DCD8' if x == False else '',
                            subset=['Correct']
                        ),
                        use_container_width=True
                    )
                    
                    # Download predictions
                    csv = predictions_df.to_csv(index=False)
                    st.download_button(
                        label="Download full predictions",
                        data=csv,
                        file_name=f"predictions_{selected_model.replace('.pkl', '')}.csv",
                        mime="text/csv"
                    )
                
                # Feature importance (if available)
                if hasattr(model, 'feature_importances_'):
                    st.markdown("---")
                    st.markdown("### Feature importance")
                    
                    feature_names = [f'NDVI{str(i).zfill(2)}' for i in range(1, 13)]
                    importance_df = pd.DataFrame({
                        'Feature': feature_names,
                        'Importance': model.feature_importances_
                    }).sort_values('Importance', ascending=False)
                    
                    fig_importance = px.bar(
                        importance_df,
                        x='Importance',
                        y='Feature',
                        orientation='h',
                        title='Feature importance ranking',
                        color='Importance',
                        color_continuous_scale=[GOLD, PINE]
                    )
                    
                    fig_importance.update_layout(
                        height=460,
                        font=CHART_FONT,
                        title_font=dict(family="Space Grotesk, sans-serif", size=16, color=PINE)
                    )
                    st.plotly_chart(fig_importance, use_container_width=True)
                
                st.success("Evaluation completed successfully.")
                
            except Exception as e:
                st.error(f"Error during evaluation: {str(e)}")
                st.exception(e)
    
    except Exception as e:
        st.error(f"Error processing data: {str(e)}")
        st.exception(e)

else:
    # Welcome screen
    st.markdown("### Welcome")
    st.write("Select a model and upload test data from the sidebar to run an evaluation.")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("""
        <div class="feature-panel">
        <h4>What this dashboard does</h4>
        <ul>
            <li>Uploads raw test data in CSV format</li>
            <li>Selects from your trained models</li>
            <li>Applies scaling and encoding automatically</li>
            <li>Reports accuracy, precision, recall, and F1</li>
            <li>Renders interactive evaluation charts</li>
            <li>Exports predictions as a CSV</li>
        </ul>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown("""
        <div class="feature-panel step-panel">
        <h4>Get started</h4>
        <ol>
            <li>Pick a model from the sidebar</li>
            <li>Upload a CSV with NDVI01–NDVI12 and label</li>
            <li>Select "Run model evaluation"</li>
        </ol>
        </div>
        """, unsafe_allow_html=True)
    
    st.markdown("")
    st.info("Start by selecting a model and uploading test data from the sidebar.")
    
    # Sample data format
    with st.expander("View sample data format"):
        sample_data = pd.DataFrame({
            'NDVI01': [0.45, 0.52],
            'NDVI02': [0.48, 0.55],
            'NDVI03': [0.51, 0.58],
            'NDVI04': [0.54, 0.61],
            'NDVI05': [0.57, 0.64],
            'NDVI06': [0.60, 0.67],
            'NDVI07': [0.58, 0.65],
            'NDVI08': [0.55, 0.62],
            'NDVI09': [0.52, 0.59],
            'NDVI10': [0.49, 0.56],
            'NDVI11': [0.46, 0.53],
            'NDVI12': [0.43, 0.50],
            'label': ['cotton', 'rice']
        })
        st.dataframe(sample_data, use_container_width=True)

# Footer
st.markdown("""
    <div class="app-footer">
        <p class="brand">NDVI Crop Classification System</p>
        <p>Built with Streamlit · For support, contact your system administrator</p>
    </div>
""", unsafe_allow_html=True)
