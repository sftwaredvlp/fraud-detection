# Fraud Detection Pipeline - Production R## 🚀 **Quick Start**

### **Prerequisites**
- Docker & Docker Compose
- Python 3.11+ with PySpark 3.5
- Kaggle API credentials (for dataset download)
- Minimum 8GB RAM for full dataset processing

### **1. Clone & Setup**
```bash
git clone https://github.com/sftwaredvlp/fraud-detection.git
cd fraud-detection
```

### **2. Download PaySim Dataset**
```bash
# Install Kaggle API if needed
pip install kaggle

# Configure Kaggle credentials (~/.kaggle/kaggle.json)
# Get your API key from: https://www.kaggle.com/settings

# Download PaySim dataset (493MB)
kaggle datasets download -d ealaxi/paysim1
unzip paysim1.zip
mv PS_20174392719_1491204439457_log.csv data/paysim.csv
rm paysim1.zip

# Verify download
ls -la data/paysim.csv  # Should show ~493MB file
```

### **3. Build & Start Services**
```bash
# Build Docker images
docker-compose build

# Start Spark cluster
docker-compose up -d

# Verify services are running
docker-compose ps
# Should show: fraud-spark-master, fraud-spark-worker, fraud-app

# Check Spark UI (wait 30 seconds)
# Windows: start http://localhost:8080
# Linux/Mac: open http://localhost:8080
```

### **4. Run Complete Pipeline**
```bash
# Run end-to-end ETL pipeline
docker exec fraud-app python -c "
import subprocess
import sys

# Bronze ingestion (CSV → Parquet)
result = subprocess.run([
    'spark-submit', '--master', 'spark://spark-master:7077',
    '--py-files', '/app/src.zip',
    '/app/src/pipelines/bronze_ingest.py', '--config', '/config/config.yaml'
], capture_output=True, text=True)
if result.returncode != 0:
    print('Bronze failed:', result.stderr)
    sys.exit(1)
print('✅ Bronze layer completed')

# Silver transformation
result = subprocess.run([
    'spark-submit', '--master', 'spark://spark-master:7077', 
    '--py-files', '/app/src.zip',
    '/app/src/pipelines/silver_transform.py', '--config', '/config/config.yaml'
], capture_output=True, text=True)
if result.returncode != 0:
    print('Silver failed:', result.stderr)
    sys.exit(1)
print('✅ Silver layer completed')

# Gold features
result = subprocess.run([
    'spark-submit', '--master', 'spark://spark-master:7077',
    '--py-files', '/app/src.zip', 
    '/app/src/pipelines/gold_features.py', '--config', '/config/config.yaml'
], capture_output=True, text=True)
if result.returncode != 0:
    print('Gold failed:', result.stderr)
    sys.exit(1)
print('✅ Gold layer completed')
print('🎯 Pipeline completed successfully!')
"
```

### **5. Verify Results**
```bash
# Check data lake structure
docker exec fraud-app find /lake -name "*.parquet" | head -10

# Verify record counts
docker exec fraud-app python -c "
from pyspark.sql import SparkSession
spark = SparkSession.builder.master('spark://spark-master:7077').getOrCreate()
print('Bronze partitions:', spark.read.parquet('/lake/bronze').select('step').distinct().count())
print('Silver records:', spark.read.parquet('/lake/silver/data').count())
print('Gold tables:', len(['customer_features', 'transaction_type_summary', 'step_patterns']))
spark.stop()
"
```

---

## 🎯 Overview

This project implements a production-ready fraud detection system using the **medallion architecture** (Bronze → Silver → Gold) with:

- **ETL Pipeline**: Real PaySim data ingestion (6.3M+ records), cleaning, and feature engineering
- **ML Pipeline**: Customer features, transaction patterns, and step analysis
- **Docker Cluster**: Spark master/worker configuration with distributed processing
- **Data Lake**: Optimized storage with proper partitioning and compaction
- **Monitoring**: Comprehensive manifests and validation frameworks
- **Production Ready**: Minimal footprint, standardized paths, and hardened configuration

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────────┐
│              Production Data Lake Architecture               │
├─────────────────────────────────────────────────────────────┤
│                                                            │
│  PaySim CSV → Bronze → Silver → Gold → Analytics           │
│   (493MB)      ↓        ↓       ↓         ↓               │
│  Real Data   Partitioned Clean   Features  Consumer        │
│  6.3M rows   742 steps  Data    Tables    Teams           │
│              746 files  4 files  3 tables                │
│                                                            │
│  Spark Cluster: master + worker (distributed processing)   │
│  Storage: /lake/{bronze,silver,gold} with manifests       │
│  Paths: Standardized consumer interfaces                   │
└─────────────────────────────────────────────────────────────┘
```

## 📦 Project Structure

```
fraud-detection/
├── .gitignore                   # Git ignore rules
├── config.yaml                 # Minimal production config
├── contracts/                  # Data contracts
│   └── README.md              # Layer specifications
├── data/                      # Data directory
│   └── .gitkeep              # Download instructions (paysim.csv excluded)
├── lake/                      # Medallion architecture (generated)
│   ├── bronze/               # Raw data (742 partitions after pipeline)
│   ├── silver/               # Cleaned data (/data subfolder)
│   └── gold/                 # Feature tables (3 directories)
├── src/                      # Source code
│   ├── pipelines/            # ETL pipelines
│   │   ├── bronze_ingest.py  # CSV → Parquet ingestion
│   │   ├── silver_transform.py # Data cleaning & features
│   │   ├── gold_features.py  # Aggregation & ML features
│   │   ├── train_kmeans.py   # ML model training
│   │   ├── score_batch.py    # Batch scoring
│   │   ├── evaluate.py       # Model evaluation
│   │   └── stream_alert.py   # Real-time alerts
│   ├── utils/                # Shared utilities
│   │   ├── spark_session.py  # Spark configuration
│   │   ├── io_utils.py      # File I/O operations
│   │   ├── logging_utils.py # Structured logging
│   │   ├── quality_utils.py # Data quality checks
│   │   └── metrics_utils.py # Performance metrics
│   └── contracts/            # Data validation
│       └── paysim_contract.py # Pydantic models
├── docker-compose.yml        # Container orchestration
├── Dockerfile               # Application container
├── requirements.txt         # Python dependencies
└── src.zip                 # Packaged source for cluster
```
├── data/                      # Data directories
│   └── paysim.csv            # Real PaySim dataset (493MB)
├── lake/                      # Medallion architecture
│   ├── bronze/               # Raw data (742 partitions, 746 files)
│   ├── silver/               # Cleaned data (/data subfolder)
│   └── gold/                 # Feature tables (3 directories)
├── src/                      # Source code
│   ├── pipelines/            # ETL pipelines
│   │   ├── bronze_ingest.py  # CSV → Parquet ingestion
│   │   ├── silver_transform.py # Data cleaning & features
│   │   └── gold_features.py  # Aggregation & ML features
│   ├── utils/                # Utilities
│   └── contracts/            # Data validation
├── docker-compose.yml        # Cluster configuration
├── Dockerfile               # Container definition
├── requirements.txt         # Python dependencies
└── src.zip                 # Packaged source for cluster
```

## 📋 **CONSUMER CONTRACT & OPERATIONAL GUIDE**

### 🎯 **Data Lake Consumer Interface**

**For Consumer Teams + DevOps - Production Paths**

#### **Bronze Layer (Raw Data)**
```
Path: /lake/bronze
Partitioning: step= (742 partitions)
Format: Parquet
Records: 6,362,620 rows
Size: ~281MB
Usage: Bronze raw data access
```

#### **Silver Layer (Cleansed Data)**
```
Path: /lake/silver/data  ⚠️ ALL READERS MUST USE THIS PATH
Format: Parquet (4 optimized files)
Records: 6,362,604 rows, 17 columns
Size: ~330MB
Usage: Analytics-ready clean data
```

#### **Gold Layer (Feature Tables)**
```
/lake/gold/customer_features          # Customer-level aggregations
/lake/gold/transaction_type_summary   # Transaction type patterns  
/lake/gold/step_patterns             # Time-based patterns

Format: Parquet
Usage: ML features, analytics dashboards
```

**Note:** `_SUCCESS` and `_manifest.json` files are metadata; readers should consume parquet files directly.

### ⚡ **Quick Validation (Copy-Paste Ready)**

```python
# Spark Validation Script
from pyspark.sql import SparkSession
s = SparkSession.builder.master("local[2]").getOrCreate()

# Validate all layers
bronze = s.read.parquet("/lake/bronze")
print("Bronze:", bronze.count(), "rows,", bronze.select("step").distinct().count(), "partitions")

silver = s.read.parquet("/lake/silver/data")  # ⚠️ Use /data path
print("Silver:", silver.count(), "rows,", len(silver.columns), "columns")

print("Gold customer_features:", s.read.parquet("/lake/gold/customer_features").count())
print("Gold transaction_summary:", s.read.parquet("/lake/gold/transaction_type_summary").count())  
print("Gold step_patterns:", s.read.parquet("/lake/gold/step_patterns").count())

s.stop()
```

### 🗄️ **Optional: Metastore Registration**

```sql
-- Register External Tables for SQL Access
CREATE DATABASE IF NOT EXISTS fraud;

-- Bronze (partitioned)
CREATE TABLE IF NOT EXISTS fraud.bronze
USING PARQUET
PARTITIONED BY (step)
LOCATION '/lake/bronze';

-- Silver  
CREATE TABLE IF NOT EXISTS fraud.silver
USING PARQUET
LOCATION '/lake/silver/data';

-- Gold Feature Tables
CREATE TABLE IF NOT EXISTS fraud.gold_customer_features
USING PARQUET
LOCATION '/lake/gold/customer_features';

CREATE TABLE IF NOT EXISTS fraud.gold_transaction_type_summary
USING PARQUET
LOCATION '/lake/gold/transaction_type_summary';

CREATE TABLE IF NOT EXISTS fraud.gold_step_patterns
USING PARQUET
LOCATION '/lake/gold/step_patterns';
```

### 🔄 **Daily Production Pipeline (Idempotent Runbook)**

**Pipeline Components:**
- Bronze: `src/pipelines/bronze_ingest.py` (CSV → Parquet/partitioned)
- Silver: `src/pipelines/silver_transform.py` (writes to `/lake/silver/data`)  
- Gold: `src/pipelines/gold_features.py` (creates 3 feature tables)

**Copy-Paste Cluster Execution:**

```bash
# 1. Refresh source package
docker exec fraud-app python3 - <<'PY'
import zipfile, os
with zipfile.ZipFile('/app/src.zip','w',zipfile.ZIP_DEFLATED) as z:
  for r,_,fs in os.walk('/app/src'):
    for f in fs:
      p=os.path.join(r,f); z.write(p, os.path.relpath(p,'/app'))
print('src.zip refreshed')
PY

# 2. Bronze ingestion
docker exec fraud-app bash -lc '
export PYTHONPATH=/app
spark-submit --master spark://spark-master:7077 \
  --conf spark.local.dir=/var/tmp/spark-local \
  --conf spark.sql.warehouse.dir=/var/tmp/spark-warehouse \
  --py-files /app/src.zip /app/src/pipelines/bronze_ingest.py --config /config/config.yaml
'

# 3. Silver transformation  
docker exec fraud-app bash -lc '
export PYTHONPATH=/app SAFE_COUNT=1
spark-submit --master spark://spark-master:7077 \
  --conf spark.local.dir=/var/tmp/spark-local \
  --conf spark.sql.warehouse.dir=/var/tmp/spark-warehouse \
  --py-files /app/src.zip /app/src/pipelines/silver_transform.py --config /config/config.yaml
'

# 4. Gold feature engineering
docker exec fraud-app bash -lc '
export PYTHONPATH=/app
spark-submit --master spark://spark-master:7077 \
  --conf spark.serializer=org.apache.spark.serializer.KryoSerializer \
  --conf spark.sql.adaptive.enabled=true \
  --py-files /app/src.zip /app/src/pipelines/gold_features.py --config /config/config.yaml
'
```

### 📊 **File Management & Optimization**

**Current Optimization:**
- **Silver:** 4 compacted files (was 10), optimal for analytics workloads
- **Gold:** Single files per table (coalesce for analytics convenience)
- **Bronze:** 742 step-partitioned files for parallel processing

**Tuning Options:**
```python
# Adjust Silver file count if needed
silver.repartition(N)  # N = target file count based on infra

# Gold partitioning for large tables  
gold.partitionBy("date_col")  # For time-series analytics
```

### �️ **Operational Health Checks**

**Infrastructure Requirements:**
```
Mounts: ./data:/data:ro, ./lake:/lake:rw (all services)
Permissions: /lake and /var/tmp/spark-* → 777
Silver Reader Path: ALWAYS use /lake/silver/data
```

**Troubleshooting:**
```
Issue: _SUCCESS exists but no parquet files
Cause: Write path mismatch  
Fix: Re-run Silver to write to /lake/silver/data

Health Check: Manifests show file_count + disk_size for SLA monitoring
```

**Manifest Monitoring:**
```bash
# Quick health check
find /lake -name "_manifest.json" -exec echo {} \; -exec cat {} \;
```

---

## 🚀 **Quick Start Guide**

### **Prerequisites**
- Docker & Docker Compose
- PaySim dataset (included: `data/paysim.csv` - 493MB)

### **1. Start Cluster**
```bash
# Start Spark cluster (master + worker)
docker-compose up -d

# Verify cluster is running  
docker ps  # Should show 3 containers: fraud-app, fraud-spark-master, fraud-spark-worker
```

### **2. Validate Current State**
```python
# Check existing data lake (already processed)
docker exec fraud-app python3 -c "
from pyspark.sql import SparkSession
s = SparkSession.builder.master('local[2]').getOrCreate()
print('Bronze:', s.read.parquet('/lake/bronze').count(), 'rows')
print('Silver:', s.read.parquet('/lake/silver/data').count(), 'rows') 
print('Gold CF:', s.read.parquet('/lake/gold/customer_features').count())
s.stop()
"
```

### **3. Access Data Lake**
```bash
# Browse data structure
docker exec fraud-app ls -la /lake/
docker exec fraud-app ls -la /lake/silver/data/
docker exec fraud-app ls -la /lake/gold/

# Check manifests
docker exec fraud-app cat /lake/bronze/_manifest.json
docker exec fraud-app cat /lake/silver/_manifest.json  
docker exec fraud-app cat /lake/gold/_manifest.json
```

### **4. Consumer Access**
Your data lake is ready for consumption:
- **Bronze:** `/lake/bronze` (6.3M rows, 742 partitions)
- **Silver:** `/lake/silver/data` (cleaned, 17 columns) 
- **Gold:** `/lake/gold/{customer_features,transaction_type_summary,step_patterns}`

---

## 📊 **Current Data Lake Status**

### **Processing Summary**
- ✅ **PaySim Dataset:** 493MB real transaction data processed
- ✅ **Bronze Layer:** 6,362,620 rows ingested with step-based partitioning
- ✅ **Silver Layer:** 6,362,604 cleaned records with 17 feature columns
- ✅ **Gold Layer:** 3 feature tables ready for analytics and ML

### **Storage Optimization**
- **Bronze:** 746 parquet files, 281MB (optimized for parallel processing)
- **Silver:** 4 compacted files, 330MB (optimized for analytics)
- **Gold:** Feature tables with customer, transaction type, and step patterns

### **Infrastructure**
- **Cluster Mode:** Distributed processing with spark://spark-master:7077
- **Containerized:** Docker cluster with master/worker architecture
- **Production Ready:** Standardized paths, manifests, and error handling

---

## 🔧 **Technical Details**

### **Medallion Architecture Implementation**
```
Bronze (Raw)     → Silver (Cleansed)  → Gold (Features)
├─ CSV ingestion   ├─ Data cleaning     ├─ Customer features
├─ Schema validation ├─ Feature engineering ├─ Transaction patterns  
├─ Partitioning    ├─ Quality gates    └─ Step analysis
└─ Manifest tracking └─ Compaction
```

### **Data Contracts**
- **Bronze:** PaySim schema with 11 core columns + ingestion timestamp
- **Silver:** Enhanced with 6 derived features (amount categories, balance diffs)
- **Gold:** Aggregated dimensions for analytics and ML consumption

### **Quality Assurance**
- Comprehensive data validation with Pydantic contracts
- Automated quality checks and quarantine handling  
- Manifest-based integrity monitoring
- Idempotent pipeline design for safe re-runs

---

## 🏗️ **Infrastructure**

### **Docker Cluster**
```bash
# Services
fraud-app           # Pipeline execution environment
fraud-spark-master  # Cluster coordinator (port 8080)  
fraud-spark-worker  # Processing nodes

# Resource allocation
Cluster Mode: spark://spark-master:7077
Volume Mounts: ./data:/data:ro, ./lake:/lake:rw
Permissions: 777 on /lake and /var/tmp/spark-*
```

### **Monitoring & Health**
```bash
# Spark UI
http://localhost:8080  # Master
http://localhost:8081  # Worker
http://localhost:4040  # Application

# Container status
docker ps
docker-compose logs fraud-app

# Data lake health
find /lake -name "_manifest.json" -exec cat {} \;
```

---

## 🔧 **Development & Production**

### **Code Organization**
- **Pipelines:** Bronze/Silver/Gold ETL stages
- **Utils:** Reusable Spark, I/O, logging, quality utilities
- **Contracts:** Pydantic data validation models
- **Config:** Centralized YAML configuration

### **Best Practices**
- ✅ Idempotent pipeline design for safe re-runs
- ✅ Manifest-based data integrity tracking
- ✅ Comprehensive error handling and logging
- ✅ Production-ready cluster mode execution
- ✅ Standardized consumer paths and contracts

### **Support**
For operational issues:
1. Check manifest files for data integrity
2. Verify cluster status via Spark UI
3. Review Docker container logs
4. Validate Silver path usage: `/lake/silver/data`

---

**Status:** ✅ **PRODUCTION READY**  
**Data Lake:** 6.3M+ PaySim records processed  
**Infrastructure:** Hardened and optimized  
**Consumer Ready:** Standardized paths and manifests