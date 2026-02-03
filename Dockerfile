# Gunakan base image Debian slim (stabil untuk Prophet)
FROM python:3.12-slim

# Set working directory
WORKDIR /app

# Update apt dan install dependencies minimal
RUN apt-get update -y \
    && apt-get install -y --no-install-recommends \
        build-essential \
        gfortran \
    && rm -rf /var/lib/apt/lists/*

# Upgrade pip dan install semua packages (tambah python-multipart di sini!)
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir fastapi uvicorn prophet pandas numpy python-multipart

# Copy file aplikasi dan model
COPY app.py .
COPY prophet_model_total.json .
COPY synthetic_sales_general.csv .

# Expose port
EXPOSE 8000

# Jalankan app
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]