"""
ICS Network Data Preprocessing Module

This module provides functionality for loading, parsing, and preprocessing
Industrial Control System network flow data for anomaly detection.

Author: AI Assistant
Date: September 2025
"""

import numpy as np
import pandas as pd
import os
import re
from collections import Counter, defaultdict
from datetime import datetime, timedelta
import ipaddress
import joblib
import pickle

# Network analysis libraries
try:
    import pyshark
    PYSHARK_AVAILABLE = True
except ImportError:
    PYSHARK_AVAILABLE = False
    print("⚠️  PyShark not available. Some features may be limited.")

try:
    from scapy.all import rdpcap, IP, TCP, UDP, ICMP
    SCAPY_AVAILABLE = True
except ImportError:
    SCAPY_AVAILABLE = False
    print("⚠️  Scapy not available. Some features may be limited.")


def generate_synthetic_ics_data(n_samples=10000, anomaly_ratio=0.1):
    """
    Generate synthetic ICS network flow data for demonstration
    
    Args:
        n_samples (int): Total number of network flows
        anomaly_ratio (float): Ratio of anomalous flows
    
    Returns:
        pd.DataFrame: Synthetic network flow data with features and labels
    """
    
    np.random.seed(42)
    n_anomalies = int(n_samples * anomaly_ratio)
    n_normal = n_samples - n_anomalies
    
    print(f"Generating {n_normal} normal and {n_anomalies} anomalous flows...")
    
    # Generate normal ICS traffic patterns
    normal_data = {
        # Basic flow features
        'flow_duration': np.random.exponential(2.0, n_normal),
        'total_packets': np.random.poisson(50, n_normal),
        'total_bytes': np.random.lognormal(8, 1.5, n_normal),
        'packet_rate': np.random.gamma(2, 5, n_normal),
        'byte_rate': np.random.gamma(3, 1000, n_normal),
        
        # Port and protocol features
        'src_port': np.random.choice([80, 443, 502, 44818, 20000], n_normal, 
                                   p=[0.3, 0.2, 0.2, 0.2, 0.1]),
        'dst_port': np.random.choice([80, 443, 502, 44818, 20000], n_normal, 
                                   p=[0.2, 0.3, 0.3, 0.1, 0.1]),
        'protocol': np.random.choice([6, 17, 1], n_normal, p=[0.7, 0.25, 0.05]),  # TCP, UDP, ICMP
        
        # TCP features
        'tcp_flags': np.random.choice([2, 18, 24, 16, 4, 1], n_normal, 
                                    p=[0.2, 0.3, 0.2, 0.15, 0.1, 0.05]),
        'tcp_window_size': np.random.lognormal(12, 1, n_normal),
        
        # Packet size features
        'avg_packet_size': np.random.normal(400, 150, n_normal),
        'min_packet_size': np.random.normal(64, 20, n_normal),
        'max_packet_size': np.random.normal(1500, 300, n_normal),
        'packet_size_std': np.random.normal(200, 50, n_normal),
        
        # Timing features
        'inter_arrival_time_mean': np.random.exponential(0.1, n_normal),
        'inter_arrival_time_std': np.random.exponential(0.05, n_normal),
        'flow_iat_mean': np.random.exponential(1.0, n_normal),
        'flow_iat_std': np.random.exponential(0.5, n_normal),
        'active_time': np.random.exponential(1.5, n_normal),
        'idle_time': np.random.exponential(0.3, n_normal),
        
        # ICS-specific features
        'modbus_function_codes': np.random.choice([1, 2, 3, 4, 5, 6, 15, 16], n_normal),
        'dnp3_function_codes': np.random.choice([1, 2, 3, 4, 129, 130], n_normal),
        'scada_commands': np.random.poisson(3, n_normal),
        
        'label': np.zeros(n_normal)  # Normal = 0
    }
    
    # Generate anomalous traffic patterns (attacks)
    anomaly_data = {
        # DoS patterns - high rate, many packets
        'flow_duration': np.random.exponential(5.0, n_anomalies),
        'total_packets': np.random.poisson(200, n_anomalies),
        'total_bytes': np.random.lognormal(10, 2.0, n_anomalies),
        'packet_rate': np.random.gamma(5, 20, n_anomalies),
        'byte_rate': np.random.gamma(5, 5000, n_anomalies),
        
        # Suspicious ports (scanning, attacks)
        'src_port': np.random.choice([22, 23, 135, 445, 3389, 1433, 3306], n_anomalies),
        'dst_port': np.random.choice([22, 23, 135, 445, 3389, 1433, 3306], n_anomalies),
        'protocol': np.random.choice([6, 17, 1], n_anomalies, p=[0.8, 0.15, 0.05]),
        
        # Suspicious TCP patterns
        'tcp_flags': np.random.choice([2, 4, 1, 8], n_anomalies, p=[0.4, 0.3, 0.2, 0.1]),
        'tcp_window_size': np.random.lognormal(8, 2, n_anomalies),  # Smaller windows
        
        # Attack packet patterns
        'avg_packet_size': np.random.normal(100, 50, n_anomalies),    # Smaller packets (scanning)
        'min_packet_size': np.random.normal(40, 10, n_anomalies),
        'max_packet_size': np.random.normal(200, 100, n_anomalies),
        'packet_size_std': np.random.normal(50, 20, n_anomalies),
        
        # Fast attack patterns
        'inter_arrival_time_mean': np.random.exponential(0.01, n_anomalies),
        'inter_arrival_time_std': np.random.exponential(0.005, n_anomalies),
        'flow_iat_mean': np.random.exponential(0.1, n_anomalies),
        'flow_iat_std': np.random.exponential(0.05, n_anomalies),
        'active_time': np.random.exponential(3.0, n_anomalies),
        'idle_time': np.random.exponential(0.1, n_anomalies),
        
        # Malicious ICS patterns
        'modbus_function_codes': np.random.choice([23, 24, 43, 90], n_anomalies),  # Uncommon codes
        'dnp3_function_codes': np.random.choice([131, 132, 133], n_anomalies),     # Attack codes
        'scada_commands': np.random.poisson(20, n_anomalies),  # Many commands
        
        'label': np.ones(n_anomalies)  # Anomaly = 1
    }
    
    # Combine normal and anomalous data
    all_data = {}
    for key in normal_data.keys():
        all_data[key] = np.concatenate([normal_data[key], anomaly_data[key]])
    
    # Create DataFrame and shuffle
    df = pd.DataFrame(all_data)
    df = df.sample(frac=1).reset_index(drop=True)
    
    # Add derived features
    df = add_derived_features(df)
    
    return df


def add_derived_features(df):
    """
    Add derived features from basic network flow features
    
    Args:
        df (pd.DataFrame): DataFrame with basic features
    
    Returns:
        pd.DataFrame: DataFrame with additional derived features
    """
    
    # Rate-based features
    df['packets_per_second'] = df['total_packets'] / (df['flow_duration'] + 1e-6)
    df['bytes_per_second'] = df['total_bytes'] / (df['flow_duration'] + 1e-6)
    df['bytes_per_packet'] = df['total_bytes'] / (df['total_packets'] + 1e-6)
    
    # Port-based features
    df['port_difference'] = np.abs(df['src_port'] - df['dst_port'])
    df['is_well_known_port'] = ((df['src_port'] < 1024) | (df['dst_port'] < 1024)).astype(int)
    df['is_ephemeral_port'] = ((df['src_port'] >= 32768) | (df['dst_port'] >= 32768)).astype(int)
    df['is_ics_port'] = ((df['src_port'] == 502) | (df['dst_port'] == 502) |  # Modbus
                         (df['src_port'] == 20000) | (df['dst_port'] == 20000) |  # DNP3
                         (df['src_port'] == 44818) | (df['dst_port'] == 44818)).astype(int)  # EtherNet/IP
    
    # Activity ratio features
    df['activity_ratio'] = df['active_time'] / (df['active_time'] + df['idle_time'] + 1e-6)
    df['idle_active_ratio'] = df['idle_time'] / (df['active_time'] + 1e-6)
    
    # Packet size features
    df['packet_size_range'] = df['max_packet_size'] - df['min_packet_size']
    df['packet_size_cv'] = df['packet_size_std'] / (df['avg_packet_size'] + 1e-6)
    
    # Protocol features
    df['is_tcp'] = (df['protocol'] == 6).astype(int)
    df['is_udp'] = (df['protocol'] == 17).astype(int)
    df['is_icmp'] = (df['protocol'] == 1).astype(int)
    
    # TCP flag features
    df['tcp_syn'] = ((df['tcp_flags'] & 2) > 0).astype(int)
    df['tcp_ack'] = ((df['tcp_flags'] & 16) > 0).astype(int)
    df['tcp_fin'] = ((df['tcp_flags'] & 1) > 0).astype(int)
    df['tcp_rst'] = ((df['tcp_flags'] & 4) > 0).astype(int)
    df['tcp_psh'] = ((df['tcp_flags'] & 8) > 0).astype(int)
    
    # ICS-specific features
    df['is_modbus_read'] = ((df['modbus_function_codes'] >= 1) & 
                           (df['modbus_function_codes'] <= 4)).astype(int)
    df['is_modbus_write'] = ((df['modbus_function_codes'] >= 5) & 
                            (df['modbus_function_codes'] <= 6)).astype(int)
    df['is_dnp3_response'] = (df['dnp3_function_codes'] >= 129).astype(int)
    
    # Statistical features
    df['log_flow_duration'] = np.log1p(df['flow_duration'])
    df['log_total_bytes'] = np.log1p(df['total_bytes'])
    df['log_total_packets'] = np.log1p(df['total_packets'])
    
    return df


def extract_flow_features_from_pcap(pcap_file):
    """
    Extract network flow features from PCAP file
    
    Args:
        pcap_file (str): Path to PCAP file
    
    Returns:
        pd.DataFrame: Extracted flow features
    """
    
    if not SCAPY_AVAILABLE:
        raise ImportError("Scapy is required for PCAP parsing. Install with: pip install scapy")
    
    print(f"Processing PCAP file: {pcap_file}")
    
    # Read packets
    packets = rdpcap(pcap_file)
    
    # Group packets into flows
    flows = defaultdict(list)
    
    for packet in packets:
        if IP in packet:
            # Create flow key (5-tuple)
            src_ip = packet[IP].src
            dst_ip = packet[IP].dst
            protocol = packet[IP].proto
            
            src_port = 0
            dst_port = 0
            if TCP in packet:
                src_port = packet[TCP].sport
                dst_port = packet[TCP].dport
            elif UDP in packet:
                src_port = packet[UDP].sport
                dst_port = packet[UDP].dport
            
            flow_key = f"{src_ip}:{src_port}-{dst_ip}:{dst_port}-{protocol}"
            flows[flow_key].append(packet)
    
    # Extract features for each flow
    flow_features = []
    
    for flow_key, flow_packets in flows.items():
        features = extract_single_flow_features(flow_packets)
        features['flow_id'] = flow_key
        flow_features.append(features)
    
    return pd.DataFrame(flow_features)


def extract_single_flow_features(packets):
    """
    Extract features from a single network flow
    
    Args:
        packets (list): List of packets in the flow
    
    Returns:
        dict: Dictionary of extracted features
    """
    
    if not packets:
        return {}
    
    # Basic statistics
    n_packets = len(packets)
    packet_sizes = [len(pkt) for pkt in packets]
    timestamps = [float(pkt.time) for pkt in packets]
    
    # Flow duration
    duration = timestamps[-1] - timestamps[0] if len(timestamps) > 1 else 0
    
    # Inter-arrival times
    inter_arrival_times = [timestamps[i+1] - timestamps[i] 
                          for i in range(len(timestamps)-1)]
    
    # Extract protocol information
    first_packet = packets[0]
    protocol = first_packet[IP].proto if IP in first_packet else 0
    
    src_port = 0
    dst_port = 0
    tcp_flags = 0
    tcp_window = 0
    
    if TCP in first_packet:
        src_port = first_packet[TCP].sport
        dst_port = first_packet[TCP].dport
        tcp_flags = first_packet[TCP].flags
        tcp_window = first_packet[TCP].window
    elif UDP in first_packet:
        src_port = first_packet[UDP].sport
        dst_port = first_packet[UDP].dport
    
    # Compile features
    features = {
        'flow_duration': duration,
        'total_packets': n_packets,
        'total_bytes': sum(packet_sizes),
        'packet_rate': n_packets / (duration + 1e-6),
        'byte_rate': sum(packet_sizes) / (duration + 1e-6),
        'src_port': src_port,
        'dst_port': dst_port,
        'protocol': protocol,
        'tcp_flags': tcp_flags,
        'tcp_window_size': tcp_window,
        'avg_packet_size': np.mean(packet_sizes),
        'min_packet_size': np.min(packet_sizes),
        'max_packet_size': np.max(packet_sizes),
        'packet_size_std': np.std(packet_sizes),
        'inter_arrival_time_mean': np.mean(inter_arrival_times) if inter_arrival_times else 0,
        'inter_arrival_time_std': np.std(inter_arrival_times) if inter_arrival_times else 0,
        'flow_iat_mean': np.mean(inter_arrival_times) if inter_arrival_times else 0,
        'flow_iat_std': np.std(inter_arrival_times) if inter_arrival_times else 0,
        'active_time': duration,
        'idle_time': 0,  # Would need more complex analysis
        'modbus_function_codes': 0,  # Would need protocol-specific parsing
        'dnp3_function_codes': 0,
        'scada_commands': 0
    }
    
    return features


def load_ics_data(data_path):
    """
    Load ICS network flow data from various sources
    
    Args:
        data_path (str): Path to data directory
    
    Returns:
        pd.DataFrame: Loaded and preprocessed data
    """
    
    # Check if processed data exists
    processed_file = os.path.join(data_path, 'processed', 'ics_flows.csv')
    
    if os.path.exists(processed_file):
        print(f"Loading processed data from: {processed_file}")
        df = pd.read_csv(processed_file)
        return df
    
    # Check for PCAP files
    pcap_files = []
    for ext in ['*.pcap', '*.pcapng', '*.cap']:
        pcap_files.extend(glob.glob(os.path.join(data_path, 'raw', ext)))
    
    if pcap_files:
        print(f"Found {len(pcap_files)} PCAP files. Processing...")
        all_flows = []
        
        for pcap_file in pcap_files:
            try:
                flows = extract_flow_features_from_pcap(pcap_file)
                all_flows.append(flows)
            except Exception as e:
                print(f"⚠️  Error processing {pcap_file}: {e}")
        
        if all_flows:
            df = pd.concat(all_flows, ignore_index=True)
            df = add_derived_features(df)
            
            # Save processed data
            os.makedirs(os.path.join(data_path, 'processed'), exist_ok=True)
            df.to_csv(processed_file, index=False)
            print(f"✅ Processed data saved to: {processed_file}")
            
            return df
    
    # If no real data found, generate synthetic data
    print("⚠️  No processed data or PCAP files found. Generating synthetic data...")
    df = generate_synthetic_ics_data(n_samples=10000, anomaly_ratio=0.1)
    
    # Save synthetic data
    os.makedirs(os.path.join(data_path, 'processed'), exist_ok=True)
    df.to_csv(processed_file, index=False)
    print(f"✅ Synthetic data saved to: {processed_file}")
    
    return df


def preprocess_for_training(df, test_size=0.2, validation_size=0.2):
    """
    Preprocess data for autoencoder training
    
    Args:
        df (pd.DataFrame): Input data with features and labels
        test_size (float): Proportion of data for testing
        validation_size (float): Proportion of training data for validation
    
    Returns:
        dict: Dictionary containing train/validation/test splits and metadata
    """
    
    from sklearn.model_selection import train_test_split
    
    # Separate features and labels
    feature_columns = [col for col in df.columns if col != 'label']
    X = df[feature_columns].values
    y = df['label'].values
    
    # Split data
    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42, stratify=y
    )
    
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=validation_size, random_state=42, stratify=y_temp
    )
    
    # For autoencoder, use only normal data for training
    normal_train_indices = y_train == 0
    X_train_normal = X_train[normal_train_indices]
    
    # Validation set includes both normal and anomalous data
    # Test set includes both normal and anomalous data
    
    return {
        'X_train': X_train_normal,  # Only normal data for autoencoder training
        'X_val': X_val,
        'y_val': y_val,
        'X_test': X_test,
        'y_test': y_test,
        'feature_columns': feature_columns,
        'n_features': len(feature_columns)
    }


def main():
    """Main function for data preprocessing"""
    
    import argparse
    
    parser = argparse.ArgumentParser(description='Preprocess ICS Network Data')
    parser.add_argument('--input', type=str, default='../data/raw/',
                        help='Input data directory')
    parser.add_argument('--output', type=str, default='../data/processed/',
                        help='Output directory for processed data')
    parser.add_argument('--generate', action='store_true',
                        help='Generate synthetic data')
    parser.add_argument('--samples', type=int, default=10000,
                        help='Number of synthetic samples to generate')
    parser.add_argument('--anomaly_ratio', type=float, default=0.1,
                        help='Ratio of anomalous samples')
    
    args = parser.parse_args()
    
    if args.generate:
        print("🔄 Generating synthetic ICS data...")
        df = generate_synthetic_ics_data(args.samples, args.anomaly_ratio)
        
        os.makedirs(args.output, exist_ok=True)
        output_file = os.path.join(args.output, 'ics_flows.csv')
        df.to_csv(output_file, index=False)
        
        print(f"✅ Synthetic data saved to: {output_file}")
        print(f"Dataset shape: {df.shape}")
        print(f"Normal flows: {len(df[df['label']==0])}")
        print(f"Anomalous flows: {len(df[df['label']==1])}")
    
    else:
        print("🔄 Processing real ICS data...")
        df = load_ics_data(args.input)
        
        # Additional preprocessing and validation
        processed_data = preprocess_for_training(df)
        
        print(f"✅ Data preprocessing complete!")
        print(f"Training samples (normal): {len(processed_data['X_train'])}")
        print(f"Validation samples: {len(processed_data['X_val'])}")
        print(f"Test samples: {len(processed_data['X_test'])}")
        print(f"Features: {processed_data['n_features']}")


if __name__ == "__main__":
    main()