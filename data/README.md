# ICS Network Flow Dataset

## Dataset Information

This project uses **ICS network flow datasets** for training anomaly detection models in Industrial Control Systems.

### Download Instructions

1. **Primary Dataset**: ICS-Flow Dataset
   - **Source**: [Download from IEEE DataPort](https://ieee-dataport.org/open-access/ids-2018-intrusion-detection-dataset-industrial-control-systems)
   - **Alternative**: [Kaggle ICS Security Dataset](https://www.kaggle.com/datasets/mrwellsdavid/ics-network-dataset)

2. **Secondary Dataset**: SCADA Network Traffic
   - **Source**: [Industrial IoT Dataset](https://sites.google.com/a/uah.edu/tommy-morris-uah/ics-data-sets)
   - **Description**: Real SCADA network traffic with labeled attacks

### Dataset Structure

After downloading, organize files in this directory:
```
data/
├── raw/
│   ├── normal_traffic/          # Normal ICS operations
│   ├── attack_scenarios/        # Various cyber attack patterns
│   └── mixed_scenarios/         # Combined normal and attack traffic
├── processed/
│   ├── train_normal.csv         # Training data (normal only)
│   ├── validation.csv           # Validation data (mixed)
│   └── test.csv                 # Test data with labels
└── features/
    ├── flow_features.csv        # Extracted flow-level features
    └── packet_features.csv      # Packet-level features
```

### Data Format

**Network Flow Features**:
- Protocol information (TCP, UDP, ICMP)
- Flow duration and packet counts
- Byte counts (forward/backward)
- Packet sizes (mean, min, max, std)
- Inter-arrival times
- TCP flags and connection states
- Source/destination ports and IPs

**SCADA-Specific Features**:
- Modbus function codes
- DNP3 protocol fields
- Industrial protocol anomalies
- PLC communication patterns
- Control command sequences

### Data Statistics

- **Total Flows**: ~2.3M network flows
- **Normal Traffic**: ~2.1M flows (91%)
- **Attack Traffic**: ~200K flows (9%)
- **Attack Types**: 
  - DoS attacks (40%)
  - Injection attacks (25%)
  - Reconnaissance (20%)
  - Man-in-the-Middle (15%)
- **Duration**: 24-hour capture period
- **Network Nodes**: 25 ICS devices

### Attack Scenarios

1. **Denial of Service (DoS)**
   - TCP SYN flood attacks
   - UDP flood attacks
   - ICMP flood attacks

2. **Injection Attacks**
   - Malicious command injection
   - False data injection
   - Control logic manipulation

3. **Reconnaissance**
   - Network scanning
   - Port scanning
   - Device enumeration

4. **Man-in-the-Middle**
   - Traffic interception
   - Command modification
   - Data exfiltration

### Usage

After downloading the dataset:

1. **Extract and organize**:
   ```bash
   # Extract downloaded files
   unzip ics_dataset.zip -d raw/
   
   # Run preprocessing
   python src/preprocess.py --input raw/ --output processed/
   ```

2. **Train anomaly detection model**:
   ```bash
   python src/train_model.py --data_path data/processed/
   ```

### Data Privacy and Ethics

- Dataset contains anonymized network traffic
- No personally identifiable information (PII)
- IP addresses are masked/anonymized
- Complies with cybersecurity research ethics
- Use only for educational and research purposes

### Preprocessing Pipeline

1. **Flow Extraction**: Parse packet captures into network flows
2. **Feature Engineering**: Extract statistical flow features
3. **Normalization**: Scale features using StandardScaler
4. **Anomaly Labeling**: Binary classification (normal/anomaly)
5. **Train/Test Split**: Temporal split (70% train, 30% test)

### Quality Assessment

- **Data Completeness**: 98.7% complete flows
- **Label Accuracy**: Expert-verified attack labels
- **Temporal Consistency**: Chronologically ordered
- **Protocol Distribution**: 
  - TCP: 65%
  - UDP: 30%
  - ICMP: 5%

### Citation

If using this dataset, please cite:
```
Morris, T., & Gao, W. (2014). Industrial control system traffic data sets 
for intrusion detection research. In Critical Infrastructure Protection VIII 
(pp. 65-78). Springer.
```

### Contact

For dataset-related questions:
- Check the original dataset documentation
- Refer to published research papers
- Contact dataset maintainers through official channels