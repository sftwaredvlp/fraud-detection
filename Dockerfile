# Multi-stage build for production-ready fraud detection pipeline
FROM python:3.11-slim as base

# Install system dependencies for Spark and Java
RUN apt-get update && apt-get install -y \
    openjdk-11-jdk \
    wget \
    curl \
    procps \
    && rm -rf /var/lib/apt/lists/*

# Set Java environment
ENV JAVA_HOME=/usr/lib/jvm/java-11-openjdk-amd64
ENV PATH=$PATH:$JAVA_HOME/bin

# Install Spark
ENV SPARK_VERSION=3.5.0
ENV HADOOP_VERSION=3
ENV SPARK_HOME=/opt/spark
ENV PATH=$PATH:$SPARK_HOME/bin:$SPARK_HOME/sbin

RUN wget -q https://archive.apache.org/dist/spark/spark-${SPARK_VERSION}/spark-${SPARK_VERSION}-bin-hadoop${HADOOP_VERSION}.tgz \
    && tar -xzf spark-${SPARK_VERSION}-bin-hadoop${HADOOP_VERSION}.tgz \
    && mv spark-${SPARK_VERSION}-bin-hadoop${HADOOP_VERSION} $SPARK_HOME \
    && rm spark-${SPARK_VERSION}-bin-hadoop${HADOOP_VERSION}.tgz

# Create app user for security
RUN useradd --create-home --shell /bin/bash app
USER app
WORKDIR /home/app

# Set up Python environment
ENV PATH="/home/app/.local/bin:$PATH"
ENV PYTHONPATH="/home/app/fraud-detection/src:$PYTHONPATH"

# Copy requirements and install Python dependencies
COPY requirements.txt .
RUN pip install --user --no-cache-dir -r requirements.txt

# Copy application code
COPY --chown=app:app . ./fraud-detection/
WORKDIR /home/app/fraud-detection

# Create necessary directories with proper permissions
RUN mkdir -p data lake artifacts outputs stream_in \
    && mkdir -p lake/bronze lake/silver lake/gold lake/quarantine \
    && mkdir -p outputs/eda outputs/metrics outputs/alerts outputs/audit outputs/checkpoints outputs/reports

# Expose Spark UI port for monitoring
EXPOSE 4040

# Default command runs bash for interactive use
CMD ["/bin/bash"]