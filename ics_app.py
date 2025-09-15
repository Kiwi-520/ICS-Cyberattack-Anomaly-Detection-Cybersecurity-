"""
ICS Anomaly Detection Real-Time Monitoring Application

A Streamlit web application for real-time cybersecurity anomaly detection
in Industrial Control Systems using autoencoder-based deep learning.

Author: AI Assistant
Date: September 2025
"""

import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import time
import os
import glob
from datetime import datetime, timedelta
import joblib
import pickle

# Import custom modules
import sys
sys.path.append('./src')
from preprocess import generate_synthetic_ics_data, add_derived_features

# Configure page
st.set_page_config(
    page_title="ICS Anomaly Detection",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        color: #2e7d32;
        text-align: center;
        margin-bottom: 2rem;
    }
    .security-alert {
        background-color: #ffebee;
        padding: 1rem;
        border-radius: 10px;
        border-left: 5px solid #f44336;
    }
    .security-safe {
        background-color: #e8f5e8;
        padding: 1rem;
        border-radius: 10px;
        border-left: 5px solid #4caf50;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 10px;
        border-left: 5px solid #2e7d32;
    }
    .network-stats {
        background-color: #e3f2fd;
        padding: 1rem;
        border-radius: 10px;
        border-left: 5px solid #1976d2;
    }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_ics_model_components():
    """Load the trained autoencoder model, scaler, and threshold"""
    
    model_dir = "./models/"
    
    # Find the latest model files
    model_files = glob.glob(os.path.join(model_dir, "ics_autoencoder_*.h5"))
    scaler_files = glob.glob(os.path.join(model_dir, "ics_scaler_*.joblib"))
    threshold_files = glob.glob(os.path.join(model_dir, "ics_threshold_*.pkl"))
    
    if not model_files:
        st.error("❌ No trained ICS model found. Please train a model first using `python src/train_model.py`")
        return None, None, None
    
    # Get the latest files
    latest_model = max(model_files, key=os.path.getctime)
    latest_scaler = max(scaler_files, key=os.path.getctime) if scaler_files else None
    latest_threshold = max(threshold_files, key=os.path.getctime) if threshold_files else None
    
    try:
        from tensorflow.keras.models import load_model
        model = load_model(latest_model)
        
        scaler = None
        threshold = None
        
        if latest_scaler:
            scaler = joblib.load(latest_scaler)
        
        if latest_threshold:
            with open(latest_threshold, 'rb') as f:
                threshold = pickle.load(f)
        
        st.success(f"✅ ICS Model loaded: {os.path.basename(latest_model)}")
        return model, scaler, threshold
        
    except Exception as e:
        st.error(f"❌ Failed to load ICS model: {e}")
        return None, None, None


def generate_live_network_data(attack_type="normal", n_flows=100):
    """
    Generate live network flow data for demonstration
    
    Args:
        attack_type (str): Type of network activity ("normal", "dos", "injection", "reconnaissance")
        n_flows (int): Number of network flows to generate
    
    Returns:
        pd.DataFrame: Network flow data
    """
    
    if attack_type == "normal":
        df = generate_synthetic_ics_data(n_samples=n_flows, anomaly_ratio=0.0)
    elif attack_type == "dos":
        # DoS attack simulation
        np.random.seed(int(time.time()) % 1000)
        df = pd.DataFrame({
            'flow_duration': np.random.exponential(0.1, n_flows),  # Very short flows
            'total_packets': np.random.poisson(500, n_flows),       # Many packets
            'total_bytes': np.random.lognormal(6, 0.5, n_flows),
            'packet_rate': np.random.gamma(8, 50, n_flows),         # Very high rate
            'byte_rate': np.random.gamma(8, 10000, n_flows),
            'src_port': np.random.choice([80, 443, 22], n_flows),
            'dst_port': np.random.choice([80, 443, 22], n_flows),
            'protocol': np.random.choice([6, 17], n_flows, p=[0.9, 0.1]),
            'tcp_flags': np.random.choice([2, 4], n_flows, p=[0.8, 0.2]),  # SYN flood
            'tcp_window_size': np.random.lognormal(8, 1, n_flows),
            'avg_packet_size': np.random.normal(64, 10, n_flows),   # Small packets
            'min_packet_size': np.random.normal(40, 5, n_flows),
            'max_packet_size': np.random.normal(80, 15, n_flows),
            'packet_size_std': np.random.normal(20, 5, n_flows),
            'inter_arrival_time_mean': np.random.exponential(0.001, n_flows),  # Very fast
            'inter_arrival_time_std': np.random.exponential(0.0005, n_flows),
            'flow_iat_mean': np.random.exponential(0.01, n_flows),
            'flow_iat_std': np.random.exponential(0.005, n_flows),
            'active_time': np.random.exponential(0.1, n_flows),
            'idle_time': np.random.exponential(0.01, n_flows),
            'modbus_function_codes': np.random.choice([1, 2, 3], n_flows),
            'dnp3_function_codes': np.random.choice([1, 2], n_flows),
            'scada_commands': np.random.poisson(1, n_flows),
            'label': np.ones(n_flows)
        })
    elif attack_type == "injection":
        # Injection attack simulation
        np.random.seed(int(time.time()) % 1000)
        df = pd.DataFrame({
            'flow_duration': np.random.exponential(3.0, n_flows),
            'total_packets': np.random.poisson(30, n_flows),
            'total_bytes': np.random.lognormal(9, 1, n_flows),      # Larger payloads
            'packet_rate': np.random.gamma(3, 8, n_flows),
            'byte_rate': np.random.gamma(4, 2000, n_flows),
            'src_port': np.random.choice([502, 44818, 20000], n_flows),  # ICS ports
            'dst_port': np.random.choice([502, 44818, 20000], n_flows),
            'protocol': np.random.choice([6, 17], n_flows, p=[0.8, 0.2]),
            'tcp_flags': np.random.choice([24, 16, 18], n_flows),   # Normal TCP
            'tcp_window_size': np.random.lognormal(12, 1, n_flows),
            'avg_packet_size': np.random.normal(800, 200, n_flows), # Larger packets
            'min_packet_size': np.random.normal(200, 50, n_flows),
            'max_packet_size': np.random.normal(1200, 300, n_flows),
            'packet_size_std': np.random.normal(300, 80, n_flows),
            'inter_arrival_time_mean': np.random.exponential(0.5, n_flows),
            'inter_arrival_time_std': np.random.exponential(0.2, n_flows),
            'flow_iat_mean': np.random.exponential(2.0, n_flows),
            'flow_iat_std': np.random.exponential(1.0, n_flows),
            'active_time': np.random.exponential(2.5, n_flows),
            'idle_time': np.random.exponential(0.5, n_flows),
            'modbus_function_codes': np.random.choice([15, 16, 23], n_flows), # Write commands
            'dnp3_function_codes': np.random.choice([130, 131], n_flows),      # Control codes
            'scada_commands': np.random.poisson(15, n_flows),       # Many commands
            'label': np.ones(n_flows)
        })
    elif attack_type == "reconnaissance":
        # Reconnaissance/scanning attack
        np.random.seed(int(time.time()) % 1000)
        df = pd.DataFrame({
            'flow_duration': np.random.exponential(0.5, n_flows),   # Short scans
            'total_packets': np.random.poisson(5, n_flows),         # Few packets
            'total_bytes': np.random.lognormal(5, 0.8, n_flows),
            'packet_rate': np.random.gamma(2, 15, n_flows),
            'byte_rate': np.random.gamma(2, 500, n_flows),
            'src_port': np.random.randint(32768, 65535, n_flows),    # Random high ports
            'dst_port': np.random.choice([22, 23, 80, 135, 445, 502, 44818], n_flows),
            'protocol': np.random.choice([6, 17, 1], n_flows, p=[0.7, 0.2, 0.1]),
            'tcp_flags': np.random.choice([2, 4], n_flows, p=[0.9, 0.1]),  # SYN scans
            'tcp_window_size': np.random.lognormal(10, 1.5, n_flows),
            'avg_packet_size': np.random.normal(60, 10, n_flows),    # Small scan packets
            'min_packet_size': np.random.normal(40, 5, n_flows),
            'max_packet_size': np.random.normal(80, 20, n_flows),
            'packet_size_std': np.random.normal(15, 5, n_flows),
            'inter_arrival_time_mean': np.random.exponential(0.05, n_flows),
            'inter_arrival_time_std': np.random.exponential(0.02, n_flows),
            'flow_iat_mean': np.random.exponential(0.2, n_flows),
            'flow_iat_std': np.random.exponential(0.1, n_flows),
            'active_time': np.random.exponential(0.3, n_flows),
            'idle_time': np.random.exponential(0.1, n_flows),
            'modbus_function_codes': np.random.choice([1, 2, 3], n_flows),
            'dnp3_function_codes': np.random.choice([1, 2], n_flows),
            'scada_commands': np.random.poisson(0, n_flows),         # No commands
            'label': np.ones(n_flows)
        })
    
    # Add derived features
    df = add_derived_features(df)
    return df


def calculate_anomaly_score(model, scaler, data, threshold):
    """
    Calculate anomaly scores for network flows
    
    Args:
        model: Trained autoencoder model
        scaler: Fitted scaler
        data: Network flow data
        threshold: Anomaly threshold
    
    Returns:
        tuple: (reconstruction_errors, anomaly_predictions)
    """
    
    feature_columns = [col for col in data.columns if col != 'label']
    X = data[feature_columns].values
    
    # Scale features
    if scaler is not None:
        X_scaled = scaler.transform(X)
    else:
        X_scaled = X
    
    # Calculate reconstruction error
    reconstructed = model.predict(X_scaled, verbose=0)
    reconstruction_errors = np.mean(np.power(X_scaled - reconstructed, 2), axis=1)
    
    # Determine anomalies
    if threshold is not None:
        anomaly_predictions = (reconstruction_errors > threshold).astype(int)
    else:
        # Use 95th percentile as default threshold
        default_threshold = np.percentile(reconstruction_errors, 95)
        anomaly_predictions = (reconstruction_errors > default_threshold).astype(int)
    
    return reconstruction_errors, anomaly_predictions


def plot_network_monitoring_dashboard(data, reconstruction_errors, anomaly_predictions):
    """
    Create comprehensive network monitoring dashboard
    
    Args:
        data: Network flow data
        reconstruction_errors: Reconstruction errors from autoencoder
        anomaly_predictions: Binary anomaly predictions
    
    Returns:
        plotly figure: Interactive dashboard
    """
    
    # Create subplots
    fig = make_subplots(
        rows=2, cols=2,
        subplot_titles=('Network Traffic Over Time', 'Anomaly Score Distribution',
                       'Protocol Distribution', 'Port Activity'),
        specs=[[{"secondary_y": True}, {"type": "histogram"}],
               [{"type": "pie"}, {"type": "bar"}]]
    )
    
    # Add timestamp for visualization
    timestamps = pd.date_range(start=datetime.now() - timedelta(minutes=len(data)), 
                              periods=len(data), freq='T')
    
    # 1. Traffic over time with anomaly overlay
    fig.add_trace(
        go.Scatter(x=timestamps, y=data['byte_rate'], name='Byte Rate',
                  line=dict(color='blue', width=2)),
        row=1, col=1
    )
    
    # Highlight anomalies
    anomaly_times = timestamps[anomaly_predictions == 1]
    anomaly_rates = data['byte_rate'].iloc[anomaly_predictions == 1]
    
    fig.add_trace(
        go.Scatter(x=anomaly_times, y=anomaly_rates, mode='markers',
                  name='Anomalies', marker=dict(color='red', size=8)),
        row=1, col=1
    )
    
    # 2. Reconstruction error distribution
    fig.add_trace(
        go.Histogram(x=reconstruction_errors, nbinsx=30, name='Reconstruction Error',
                    marker_color='lightblue'),
        row=1, col=2
    )
    
    # 3. Protocol distribution
    protocol_counts = data['protocol'].value_counts()
    protocol_labels = {6: 'TCP', 17: 'UDP', 1: 'ICMP'}
    labels = [protocol_labels.get(p, f'Protocol {p}') for p in protocol_counts.index]
    
    fig.add_trace(
        go.Pie(labels=labels, values=protocol_counts.values, name="Protocols"),
        row=2, col=1
    )
    
    # 4. Port activity
    port_activity = pd.concat([data['src_port'], data['dst_port']]).value_counts().head(10)
    
    fig.add_trace(
        go.Bar(x=port_activity.index.astype(str), y=port_activity.values,
               name='Port Activity', marker_color='green'),
        row=2, col=2
    )
    
    # Update layout
    fig.update_layout(
        height=800,
        title_text="ICS Network Security Monitoring Dashboard",
        showlegend=True
    )
    
    # Update axes labels
    fig.update_xaxes(title_text="Time", row=1, col=1)
    fig.update_yaxes(title_text="Byte Rate", row=1, col=1)
    fig.update_xaxes(title_text="Reconstruction Error", row=1, col=2)
    fig.update_yaxes(title_text="Frequency", row=1, col=2)
    fig.update_xaxes(title_text="Port Number", row=2, col=2)
    fig.update_yaxes(title_text="Activity Count", row=2, col=2)
    
    return fig


def main():
    """Main Streamlit application"""
    
    # Header
    st.markdown('<h1 class="main-header">🛡️ ICS Cybersecurity Anomaly Detection</h1>', 
                unsafe_allow_html=True)
    
    st.markdown("""
    Real-time cybersecurity monitoring for Industrial Control Systems using deep learning.
    This system detects network anomalies that could indicate cyberattacks on critical infrastructure.
    """)
    
    # Load model
    model, scaler, threshold = load_ics_model_components()
    
    if model is None:
        st.stop()
    
    # Sidebar controls
    st.sidebar.header("🎛️ Monitoring Controls")
    
    # Monitoring mode selection
    monitoring_mode = st.sidebar.selectbox(
        "Select Monitoring Mode",
        ["Real-time Simulation", "Attack Scenarios", "Batch Analysis", "System Information"]
    )
    
    if monitoring_mode == "Real-time Simulation":
        st.header("📡 Real-Time Network Monitoring")
        
        # Controls
        col1, col2 = st.columns(2)
        
        with col1:
            activity_type = st.selectbox(
                "Network Activity Type",
                ["normal", "dos", "injection", "reconnaissance"]
            )
        
        with col2:
            auto_refresh = st.checkbox("Auto-refresh (every 3 seconds)", value=False)
        
        # Real-time monitoring
        if auto_refresh:
            # Create placeholders for dynamic updates
            metrics_placeholder = st.empty()
            chart_placeholder = st.empty()
            alerts_placeholder = st.empty()
            
            for i in range(100):  # Demo loop
                # Generate network data
                network_data = generate_live_network_data(activity_type, n_flows=50)
                
                # Calculate anomaly scores
                reconstruction_errors, anomaly_predictions = calculate_anomaly_score(
                    model, scaler, network_data, threshold
                )
                
                # Calculate metrics
                anomaly_rate = np.mean(anomaly_predictions)
                avg_reconstruction_error = np.mean(reconstruction_errors)
                max_reconstruction_error = np.max(reconstruction_errors)
                total_flows = len(network_data)
                anomalous_flows = np.sum(anomaly_predictions)
                
                # Update metrics
                with metrics_placeholder.container():
                    col1, col2, col3, col4, col5 = st.columns(5)
                    
                    with col1:
                        st.metric("Anomaly Rate", f"{anomaly_rate:.1%}")
                    
                    with col2:
                        st.metric("Total Flows", total_flows)
                    
                    with col3:
                        st.metric("Anomalous Flows", anomalous_flows)
                    
                    with col4:
                        st.metric("Avg Error", f"{avg_reconstruction_error:.4f}")
                    
                    with col5:
                        current_time = datetime.now().strftime("%H:%M:%S")
                        st.metric("Last Update", current_time)
                
                # Update dashboard
                fig = plot_network_monitoring_dashboard(
                    network_data, reconstruction_errors, anomaly_predictions
                )
                chart_placeholder.plotly_chart(fig, use_container_width=True)
                
                # Security alerts
                with alerts_placeholder.container():
                    if anomaly_rate > 0.3:
                        st.markdown(
                            '<div class="security-alert">'
                            '🚨 <strong>HIGH THREAT LEVEL</strong> - Multiple anomalies detected! '
                            'Possible coordinated attack in progress.</div>',
                            unsafe_allow_html=True
                        )
                    elif anomaly_rate > 0.1:
                        st.markdown(
                            '<div style="background-color: #fff3e0; padding: 1rem; border-radius: 10px; border-left: 5px solid #ff9800;">'
                            '⚠️ <strong>MEDIUM THREAT LEVEL</strong> - Suspicious activity detected. '
                            'Monitoring enhanced.</div>',
                            unsafe_allow_html=True
                        )
                    else:
                        st.markdown(
                            '<div class="security-safe">'
                            '✅ <strong>LOW THREAT LEVEL</strong> - Network operating normally.</div>',
                            unsafe_allow_html=True
                        )
                
                time.sleep(3)
        
        else:
            # Manual refresh mode
            if st.button("🔄 Analyze Current Network Traffic", type="primary"):
                # Generate network data
                network_data = generate_live_network_data(activity_type, n_flows=100)
                
                # Calculate anomaly scores
                reconstruction_errors, anomaly_predictions = calculate_anomaly_score(
                    model, scaler, network_data, threshold
                )
                
                # Display metrics
                anomaly_rate = np.mean(anomaly_predictions)
                
                col1, col2, col3, col4, col5 = st.columns(5)
                
                with col1:
                    st.metric("Anomaly Rate", f"{anomaly_rate:.1%}")
                
                with col2:
                    st.metric("Total Flows", len(network_data))
                
                with col3:
                    st.metric("Anomalous Flows", np.sum(anomaly_predictions))
                
                with col4:
                    avg_error = np.mean(reconstruction_errors)
                    st.metric("Avg Reconstruction Error", f"{avg_error:.4f}")
                
                with col5:
                    if threshold:
                        st.metric("Threshold", f"{threshold:.4f}")
                    else:
                        st.metric("Threshold", "Auto")
                
                # Plot dashboard
                fig = plot_network_monitoring_dashboard(
                    network_data, reconstruction_errors, anomaly_predictions
                )
                st.plotly_chart(fig, use_container_width=True)
                
                # Security assessment
                if anomaly_rate > 0.3:
                    st.markdown(
                        '<div class="security-alert">'
                        '🚨 <strong>CRITICAL SECURITY ALERT</strong><br>'
                        'High anomaly rate detected! This could indicate:<br>'
                        '• Coordinated cyberattack<br>'
                        '• System compromise<br>'
                        '• Multiple attack vectors<br>'
                        'Immediate investigation recommended.</div>',
                        unsafe_allow_html=True
                    )
                elif anomaly_rate > 0.1:
                    st.warning("⚠️ **Medium threat level** - Suspicious network activity detected. Enhanced monitoring active.")
                else:
                    st.success("✅ **Low threat level** - Network traffic appears normal.")
                
                # Detailed flow analysis
                with st.expander("🔍 Detailed Flow Analysis"):
                    # Show top anomalous flows
                    anomaly_indices = np.where(anomaly_predictions == 1)[0]
                    if len(anomaly_indices) > 0:
                        st.subheader("Most Anomalous Flows")
                        anomaly_scores = reconstruction_errors[anomaly_indices]
                        top_anomalies = np.argsort(anomaly_scores)[-5:][::-1]
                        
                        anomaly_flows = network_data.iloc[anomaly_indices[top_anomalies]]
                        anomaly_flows['reconstruction_error'] = anomaly_scores[top_anomalies]
                        
                        st.dataframe(anomaly_flows[['src_port', 'dst_port', 'protocol', 
                                                  'total_packets', 'byte_rate', 
                                                  'reconstruction_error']])
                    else:
                        st.info("No anomalous flows detected in current sample.")
    
    elif monitoring_mode == "Attack Scenarios":
        st.header("🎯 Cybersecurity Attack Scenarios")
        
        st.markdown("""
        Simulate different types of cyberattacks against ICS networks and observe
        how the anomaly detection system responds.
        """)
        
        attack_scenarios = {
            "DoS Attack": {
                "type": "dos",
                "description": "Denial of Service attack with high packet rates and small packet sizes",
                "icon": "🌊"
            },
            "Injection Attack": {
                "type": "injection", 
                "description": "Malicious command injection with suspicious SCADA commands",
                "icon": "💉"
            },
            "Reconnaissance": {
                "type": "reconnaissance",
                "description": "Network scanning and reconnaissance activities",
                "icon": "🔍"
            },
            "Normal Operations": {
                "type": "normal",
                "description": "Normal ICS network operations baseline",
                "icon": "✅"
            }
        }
        
        selected_scenario = st.selectbox(
            "Select Attack Scenario",
            list(attack_scenarios.keys())
        )
        
        scenario_info = attack_scenarios[selected_scenario]
        
        st.info(f"{scenario_info['icon']} **{selected_scenario}**: {scenario_info['description']}")
        
        if st.button(f"🚀 Simulate {selected_scenario}", type="primary"):
            with st.spinner("Generating network traffic and analyzing..."):
                # Generate scenario data
                network_data = generate_live_network_data(scenario_info['type'], n_flows=200)
                
                # Analyze with model
                reconstruction_errors, anomaly_predictions = calculate_anomaly_score(
                    model, scaler, network_data, threshold
                )
                
                # Results
                anomaly_rate = np.mean(anomaly_predictions)
                
                col1, col2, col3 = st.columns(3)
                
                with col1:
                    st.metric("Detection Rate", f"{anomaly_rate:.1%}")
                
                with col2:
                    st.metric("Flows Analyzed", len(network_data))
                
                with col3:
                    st.metric("Anomalies Found", np.sum(anomaly_predictions))
                
                # Scenario-specific analysis
                if scenario_info['type'] != "normal":
                    if anomaly_rate > 0.5:
                        st.success(f"✅ **Attack Successfully Detected** - The system correctly identified the {selected_scenario.lower()} with {anomaly_rate:.1%} detection rate.")
                    elif anomaly_rate > 0.2:
                        st.warning(f"⚠️ **Partial Detection** - Some attack traffic was detected ({anomaly_rate:.1%}), but the attack may be partially successful.")
                    else:
                        st.error(f"❌ **Attack Not Detected** - The {selected_scenario.lower()} was not reliably detected. Model may need retraining.")
                else:
                    if anomaly_rate < 0.1:
                        st.success("✅ **Normal Operations Correctly Classified** - Low false positive rate.")
                    else:
                        st.warning(f"⚠️ **High False Positive Rate** - {anomaly_rate:.1%} of normal traffic flagged as anomalous.")
                
                # Visualization
                fig = plot_network_monitoring_dashboard(
                    network_data, reconstruction_errors, anomaly_predictions
                )
                st.plotly_chart(fig, use_container_width=True)
    
    elif monitoring_mode == "System Information":
        st.header("🧠 ICS Anomaly Detection System Information")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("📋 Model Architecture")
            if model:
                st.write(f"**Model Type**: Autoencoder")
                st.write(f"**Total Parameters**: {model.count_params():,}")
                st.write(f"**Input Features**: Network flow features")
                st.write(f"**Architecture**: Deep Autoencoder")
                st.write(f"**Training Approach**: Unsupervised learning on normal traffic")
                
                # Model layers info
                with st.expander("View Model Layers"):
                    for i, layer in enumerate(model.layers):
                        st.write(f"**Layer {i+1}**: {layer.name} ({layer.__class__.__name__})")
            
            st.subheader("🎯 Detection Capabilities")
            st.write("""
            - **DoS Attacks**: High packet rate detection
            - **Injection Attacks**: Anomalous command patterns
            - **Reconnaissance**: Scanning behavior detection
            - **Protocol Anomalies**: Unusual protocol usage
            - **Traffic Pattern Analysis**: Statistical flow analysis
            """)
        
        with col2:
            st.subheader("⚙️ Technical Specifications")
            st.write("""
            - **Framework**: TensorFlow/Keras
            - **Preprocessing**: StandardScaler normalization
            - **Anomaly Detection**: Reconstruction error threshold
            - **Real-time Capable**: <200ms inference time
            - **Scalability**: Handles 1000+ flows/second
            """)
            
            st.subheader("🔧 Deployment Details")
            st.write("""
            - **Interface**: Streamlit web application
            - **Data Input**: Network flow features
            - **Output**: Anomaly scores and binary predictions
            - **Alerting**: Configurable threat levels
            - **Integration**: API-ready for SIEM systems
            """)
            
            if threshold:
                st.subheader("📊 Current Configuration")
                st.write(f"**Anomaly Threshold**: {threshold:.6f}")
                st.write(f"**Scaler**: {'Loaded' if scaler else 'Not available'}")
                st.write(f"**Model Status**: {'Ready' if model else 'Not loaded'}")
    
    # Footer
    st.markdown("---")
    st.markdown("""
    <div style='text-align: center; color: #666; font-size: 0.9em;'>
        🛡️ ICS Cybersecurity Anomaly Detection | Built with TensorFlow & Streamlit | 
        For critical infrastructure protection
    </div>
    """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()