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
    page_icon="🌾",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
    <style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #2E7D32;
        text-align: center;
        padding: 1rem;
        background: linear-gradient(90deg, #E8F5E9 0%, #C8E6C9 100%);
        border-radius: 10px;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 10px;
        border-left: 5px solid #2E7D32;
    }
    .stAlert {
        border-radius: 10px;
    }
    </style>
""", unsafe_allow_html=True)

# Title
st.markdown('<div class="main-header">🌾 NDVI-Based Crop Classification Dashboard</div>', unsafe_allow_html=True)

# Sidebar
with st.sidebar:
    st.image("https://img.icons8.com/color/96/000000/artificial-intelligence.png", width=80)
    st.title("📊 Dashboard Controls")
    st.markdown("---")
    
   

    # Model selection
    st.subheader("🤖 Select Model")

    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    models_dir = os.path.join(BASE_DIR, "models")
    try:
        available_models = [f for f in os.listdir(models_dir) if f.endswith('.pkl')]
        if not available_models:
            st.error("No trained models found in models folder!")
            st.stop()
        
        selected_model = st.selectbox(
            "Choose a trained model:",
            available_models,
            help="Select a pre-trained model for evaluation"
        )
        
        model_path = os.path.join(models_dir, selected_model)
        
    except Exception as e:
        st.error(f"Error loading models: {str(e)}")
        st.stop()
    
    st.markdown("---")
    st.subheader("📁 Upload Test Data")
    uploaded_file = st.file_uploader(
        "Upload CSV file",
        type=['csv'],
        help="Upload raw test data with NDVI features and 'label' column"
    )
    
    st.markdown("---")
    st.info("💡 **Tip:** Ensure your CSV has NDVI columns (NDVI01-NDVI12) and a 'label' column with 'rice' or 'cotton'")

# Main content
if uploaded_file is not None:
    try:
        # Load data
        with st.spinner("📥 Loading test data..."):
            test_data = pd.read_csv(uploaded_file)
            st.success(f"✅ Data loaded successfully! Shape: {test_data.shape}")
        
        # Display data preview
        with st.expander("🔍 View Raw Data Preview", expanded=False):
            st.dataframe(test_data.head(10), use_container_width=True)
            
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Total Samples", test_data.shape[0])
            with col2:
                st.metric("Features", test_data.shape[1] - 1)
            with col3:
                if 'label' in test_data.columns:
                    st.metric("Classes", test_data['label'].nunique())
        
        # Validate data
        st.subheader("🔧 Data Preprocessing")
        
        with st.spinner("🔄 Validating and preprocessing data..."):
            # Check for required columns
            required_cols = ['label'] + [f'NDVI{str(i).zfill(2)}' for i in range(1, 13)]
            missing_cols = [col for col in required_cols if col not in test_data.columns]
            
            if missing_cols:
                st.error(f"❌ Missing required columns: {', '.join(missing_cols)}")
                st.stop()
            
            # Separate features and labels
            X_test = test_data.drop('label', axis=1)
            y_test = test_data['label']
            
            # Validate labels
            valid_labels = ['rice', 'cotton']
            invalid_labels = set(y_test.unique()) - set(valid_labels)
            if invalid_labels:
                st.error(f"❌ Invalid labels found: {invalid_labels}. Only 'rice' and 'cotton' are allowed.")
                st.stop()
            
            # Preprocessing steps
            preprocessing_steps = []
            
            # 1. Label Encoding
            label_encoder = LabelEncoder()
            y_test_encoded = label_encoder.fit_transform(y_test)
            preprocessing_steps.append("✅ Label Encoding (cotton=0, rice=1)")
            
            # 2. Feature Scaling
            scaler = StandardScaler()
            X_test_scaled = scaler.fit_transform(X_test)
            preprocessing_steps.append("✅ Standard Scaling (mean=0, std=1)")
            
            # Display preprocessing info
            col1, col2 = st.columns(2)
            with col1:
                st.success("**Preprocessing Steps:**")
                for step in preprocessing_steps:
                    st.write(step)
            
            with col2:
                st.info("**Note:** Test data is NOT processed with SMOTE or outlier removal (as per training protocol)")
                
                # Class distribution
                class_dist = pd.DataFrame({
                    'Class': y_test.value_counts().index,
                    'Count': y_test.value_counts().values
                })
                fig_dist = px.pie(class_dist, values='Count', names='Class', 
                                 title='Class Distribution in Test Data',
                                 color_discrete_sequence=['#4CAF50', '#FF9800'])
                st.plotly_chart(fig_dist, use_container_width=True)
        
        st.markdown("---")
        
        # Model Evaluation
        st.subheader("🎯 Model Evaluation")
        
        if st.button("🚀 Run Model Evaluation", type="primary", use_container_width=True):
            try:
                # Load model
                with st.spinner(f"📦 Loading model: {selected_model}..."):
                    with open(model_path, 'rb') as f:
                        model = pickle.load(f)
                    st.success(f"✅ Model loaded: {type(model).__name__}")
                
                # Make predictions
                with st.spinner("🔮 Making predictions..."):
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
                st.markdown("### 📈 Performance Metrics")
                
                col1, col2, col3, col4 = st.columns(4)
                
                with col1:
                    st.markdown('<div class="metric-card">', unsafe_allow_html=True)
                    st.metric("🎯 Accuracy", f"{accuracy*100:.2f}%")
                    st.markdown('</div>', unsafe_allow_html=True)
                
                with col2:
                    st.markdown('<div class="metric-card">', unsafe_allow_html=True)
                    precision = report['weighted avg']['precision']
                    st.metric("🎪 Precision", f"{precision*100:.2f}%")
                    st.markdown('</div>', unsafe_allow_html=True)
                
                with col3:
                    st.markdown('<div class="metric-card">', unsafe_allow_html=True)
                    recall = report['weighted avg']['recall']
                    st.metric("🔍 Recall", f"{recall*100:.2f}%")
                    st.markdown('</div>', unsafe_allow_html=True)
                
                with col4:
                    st.markdown('<div class="metric-card">', unsafe_allow_html=True)
                    f1 = report['weighted avg']['f1-score']
                    st.metric("⚖️ F1-Score", f"{f1*100:.2f}%")
                    st.markdown('</div>', unsafe_allow_html=True)
                
                st.markdown("---")
                
                # Visualizations
                st.markdown("### 📊 Visualizations")
                
                tab1, tab2, tab3, tab4 = st.tabs(["🔲 Confusion Matrix", "📋 Classification Report", 
                                                   "📊 Class-wise Metrics", "🎲 Predictions"])
                
                with tab1:
                    # Confusion Matrix
                    fig_cm = go.Figure(data=go.Heatmap(
                        z=cm,
                        x=label_encoder.classes_,
                        y=label_encoder.classes_,
                        colorscale='Greens',
                        text=cm,
                        texttemplate='%{text}',
                        textfont={"size": 16},
                        hoverongaps=False
                    ))
                    
                    fig_cm.update_layout(
                        title='Confusion Matrix',
                        xaxis_title='Predicted Label',
                        yaxis_title='True Label',
                        height=500
                    )
                    
                    st.plotly_chart(fig_cm, use_container_width=True)
                    
                    # Add interpretation
                    col1, col2 = st.columns(2)
                    with col1:
                        st.info(f"✅ **True Positives (Cotton):** {cm[0][0]}")
                        st.info(f"✅ **True Positives (Rice):** {cm[1][1]}")
                    with col2:
                        st.warning(f"⚠️ **False Positives (Cotton):** {cm[0][1]}")
                        st.warning(f"⚠️ **False Positives (Rice):** {cm[1][0]}")
                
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
                                                y=metrics_df['Precision'], marker_color='#4CAF50'))
                    fig_metrics.add_trace(go.Bar(name='Recall', x=metrics_df['Class'], 
                                                y=metrics_df['Recall'], marker_color='#2196F3'))
                    fig_metrics.add_trace(go.Bar(name='F1-Score', x=metrics_df['Class'], 
                                                y=metrics_df['F1-Score'], marker_color='#FF9800'))
                    
                    fig_metrics.update_layout(
                        title='Class-wise Performance Metrics',
                        xaxis_title='Class',
                        yaxis_title='Score',
                        barmode='group',
                        height=500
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
                            lambda x: 'background-color: #C8E6C9' if x == True else 'background-color: #FFCDD2' if x == False else '',
                            subset=['Correct']
                        ),
                        use_container_width=True
                    )
                    
                    # Download predictions
                    csv = predictions_df.to_csv(index=False)
                    st.download_button(
                        label="📥 Download Full Predictions",
                        data=csv,
                        file_name=f"predictions_{selected_model.replace('.pkl', '')}.csv",
                        mime="text/csv"
                    )
                
                # Feature importance (if available)
                if hasattr(model, 'feature_importances_'):
                    st.markdown("---")
                    st.markdown("### 🌟 Feature Importance")
                    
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
                        title='Feature Importance Ranking',
                        color='Importance',
                        color_continuous_scale='Greens'
                    )
                    
                    fig_importance.update_layout(height=500)
                    st.plotly_chart(fig_importance, use_container_width=True)
                
                st.success("✅ Evaluation completed successfully!")
                
            except Exception as e:
                st.error(f"❌ Error during evaluation: {str(e)}")
                st.exception(e)
    
    except Exception as e:
        st.error(f"❌ Error processing data: {str(e)}")
        st.exception(e)

else:
    # Welcome screen
    st.markdown("### 👋 Welcome to the Crop Classification Dashboard!")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("""
        #### 🎯 Features:
        - 📤 Upload raw test data (CSV format)
        - 🤖 Select from trained models
        - 🔄 Automatic preprocessing (scaling, encoding)
        - 📊 Comprehensive evaluation metrics
        - 📈 Interactive visualizations
        - 💾 Download predictions
        """)
    
    with col2:
        st.markdown("""
        #### 📋 Requirements:
        - CSV file with NDVI features (NDVI01-NDVI12)
        - 'label' column with 'rice' or 'cotton'
        - Minimum 10 samples recommended
        
        #### 🚀 Get Started:
        1. Select a model from sidebar
        2. Upload your test data
        3. Click "Run Model Evaluation"
        """)
    
    st.info("👈 **Start by selecting a model and uploading test data from the sidebar**")
    
    # Sample data format
    with st.expander("📄 View Sample Data Format"):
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
st.markdown("---")
st.markdown("""
    <div style='text-align: center; color: #666; padding: 1rem;'>
        <p>🌾 NDVI-Based Crop Classification System | Built with Streamlit</p>
        <p>📧 For support, contact your system administrator</p>
    </div>
""", unsafe_allow_html=True)
