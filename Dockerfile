#  Base image with Python
FROM python:3.10-slim

#  Set working directory inside container
WORKDIR /app

#  Copy requirements.txt and install dependencies
COPY requirements.txt /app/
RUN pip install --no-cache-dir -r requirements.txt

#  Copy your submission files
COPY bilstm_best_epoch_30.onnx /app/
COPY inference.py /app/

#  Set default command
# Organizer will mount /test_input and /output
ENTRYPOINT ["python", "inference.py", "--data", "/test_input", "--output", "/output"]

