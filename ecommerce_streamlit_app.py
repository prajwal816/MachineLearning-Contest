import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score, f1_score, precision_score, recall_score
import plotly.express as px
import plotly.graph_objects as go

st.set_page_config(page_title="Ecommerce Customer Analysis", layout="wide")

@st.cache_data
def load_data():
    """Load and preprocess the ecommerce customer data"""
    df = pd.read_csv('Ecommerce Customers.csv')
    return df

def preprocess_data(df):
    """Preprocess the data for machine learning"""
    # Select numerical features for prediction
    features = ['Avg. Session Length', 'Time on App', 'Time on Website', 'Length of Membership']
    X = df[features]
    y = df['Yearly Amount Spent']
    return X, y, features

def train_model(X, y, model_type):
    """Train the selected model and return metrics"""
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    if model_type == "Random Forest":
        model = RandomForestRegressor(n_estimators=100, random_state=42)
    else:
        model = LinearRegression()
    
    model.fit(X_train_scaled, y_train)
    y_pred = model.predict(X_test_scaled)
    
    # Calculate metrics
    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    
    return model, scaler, X_test, y_test, y_pred, {
        'MSE': mse,
        'RMSE': rmse,
        'MAE': mae,
        'R²': r2
    }

def main():
    st.title("🛒 Ecommerce Customer Spending Prediction")
    st.markdown("---")
    
    # Load data
    df = load_data()
    
    # Sidebar
    st.sidebar.header("Model Configuration")
    model_type = st.sidebar.selectbox("Select Model", ["Random Forest", "Linear Regression"])
    
    # Main content
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.subheader("Dataset Overview")
        st.dataframe(df.head())
        
        st.subheader("Dataset Statistics")
        st.dataframe(df.describe())
    
    with col2:
        st.subheader("Dataset Info")
        st.write(f"**Shape:** {df.shape}")
        st.write(f"**Features:** {df.shape[1]}")
        st.write(f"**Samples:** {df.shape[0]}")
        
        # Missing values
        missing = df.isnull().sum()
        if missing.sum() > 0:
            st.write("**Missing Values:**")
            st.write(missing[missing > 0])
        else:
            st.write("**No missing values** ✅")
    
    # Correlation heatmap
    st.subheader("Feature Correlation Heatmap")
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(df[numeric_cols].corr(), annot=True, cmap='coolwarm', center=0, ax=ax)
    st.pyplot(fig)
    
    # Train model
    if st.button("Train Model", type="primary"):
        with st.spinner("Training model..."):
            X, y, features = preprocess_data(df)
            model, scaler, X_test, y_test, y_pred, metrics = train_model(X, y, model_type)
            
            st.success("Model trained successfully!")
            
            # Display metrics
            st.subheader("📊 Model Performance Metrics")
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                st.metric("R² Score", f"{metrics['R²']:.4f}")
            with col2:
                st.metric("RMSE", f"{metrics['RMSE']:.2f}")
            with col3:
                st.metric("MAE", f"{metrics['MAE']:.2f}")
            with col4:
                st.metric("MSE", f"{metrics['MSE']:.2f}")
            
            # Prediction vs Actual plot
            st.subheader("Prediction vs Actual Values")
            fig = px.scatter(x=y_test, y=y_pred, 
                           labels={'x': 'Actual Values', 'y': 'Predicted Values'},
                           title='Actual vs Predicted Values')
            fig.add_shape(type="line", x0=y_test.min(), y0=y_test.min(), 
                         x1=y_test.max(), y1=y_test.max(),
                         line=dict(dash="dash", color="red"))
            st.plotly_chart(fig, use_container_width=True)
            
            # Residuals plot
            st.subheader("Residuals Analysis")
            residuals = y_test - y_pred
            fig = px.scatter(x=y_pred, y=residuals,
                           labels={'x': 'Predicted Values', 'y': 'Residuals'},
                           title='Residuals vs Predicted Values')
            fig.add_hline(y=0, line_dash="dash", line_color="red")
            st.plotly_chart(fig, use_container_width=True)
            
            # Feature importance (for Random Forest)
            if model_type == "Random Forest":
                st.subheader("Feature Importance")
                importance_df = pd.DataFrame({
                    'Feature': features,
                    'Importance': model.feature_importances_
                }).sort_values('Importance', ascending=False)
                
                fig = px.bar(importance_df, x='Importance', y='Feature', 
                           orientation='h', title='Feature Importance')
                st.plotly_chart(fig, use_container_width=True)
    
    # Prediction section
    st.markdown("---")
    st.subheader("🔮 Make Predictions")
    
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        session_length = st.number_input("Avg. Session Length", min_value=0.0, value=33.0, step=0.1)
    with col2:
        time_on_app = st.number_input("Time on App", min_value=0.0, value=12.0, step=0.1)
    with col3:
        time_on_website = st.number_input("Time on Website", min_value=0.0, value=37.0, step=0.1)
    with col4:
        membership_length = st.number_input("Length of Membership", min_value=0.0, value=3.0, step=0.1)
    
    if st.button("Predict Spending"):
        # This would require the trained model to be stored
        st.info("Train a model first to make predictions!")

if __name__ == "__main__":
    main()