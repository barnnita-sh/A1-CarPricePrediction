# Car Price Prediction

A machine learning project for predicting car prices using multiple vehicle features. The project includes a complete analysis pipeline and a web-based prediction application.

## Overview

This project implements a regression model to predict car prices based on vehicle characteristics such as mileage, engine capacity, fuel type, transmission, and ownership history. The model is trained using a dataset of car specifications and selling prices, and is served through an interactive web application.

## Features

- **Machine Learning Model**: Trained regression model for accurate car price predictions
- **Interactive Web Application**: Dash-based interface for real-time predictions
- **Data Processing**: Comprehensive data cleaning and feature engineering pipeline
- **Model Persistence**: Serialized model and encoder for reliable predictions
- **Docker Support**: Containerized deployment for easy distribution
- **Exploratory Analysis**: Jupyter notebooks documenting analysis and model development

## Project Structure

```
A1-assignment/
├── A1-CarPricePrediction.ipynb       # Main analysis and model development
├── Assignment.ipynb                   # Additional analysis notebook
├── Assignment_new.ipynb               # Updated analysis notebook
├── Cars.csv                           # Source dataset
├── app/
│   ├── app.py                         # Application entry point
│   ├── requirements.txt               # Python dependencies
│   ├── Dockerfile                     # Docker configuration
│   ├── docker-compose.yaml            # Docker Compose configuration
│   └── code/
│       ├── app.py                     # Dash application implementation
│       ├── Cars.csv                   # Dataset for model serving
│       ├── car_price_model.pkl        # Trained model
│       └── encoder.pkl                # Categorical feature encoder
```

## Requirements

- Python 3.11 or higher
- pip (Python package manager)

### Dependencies

- dash==2.17.1
- numpy==2.1.3
- pandas==2.2.2
- scikit-learn==1.9.0

## Installation

### Development Environment

1. Clone or download the project:
```bash
cd A1-assignment
```

2. Create and activate a virtual environment:
```bash
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
```

3. Install dependencies:
```bash
pip install -r app/requirements.txt
```

## Usage

### Running the Web Application

Start the Dash application:
```bash
python app/app.py
```

The application will be available at `http://localhost:8050`

### Using Docker

Build and run the application using Docker Compose:
```bash
cd app
docker-compose up --build
```

Alternatively, build and run manually:
```bash
cd app
docker build -t car-price-predictor .
docker run -p 8050:8050 car-price-predictor
```

### Model Development

Open and execute the Jupyter notebooks for analysis and model training:
```bash
jupyter notebook A1-CarPricePrediction.ipynb
```

## Model Information

### Input Features

**Numeric Features:**
- year: Vehicle manufacturing year
- km_driven: Total kilometers driven
- mileage: Fuel efficiency (km/liter)
- engine: Engine displacement (cc)
- max_power: Maximum power output (bhp)
- seats: Number of seats

**Categorical Features:**
- fuel: Fuel type (Diesel, Petrol)
- seller_type: Type of seller
- transmission: Transmission type (Manual, Automatic)
- owner: Owner history
- brand: Vehicle manufacturer

### Data Processing

The model applies the following preprocessing steps:
- Filters vehicles by fuel type (Diesel and Petrol only)
- Parses and converts numeric features from string format
- Extracts brand from vehicle name
- Maps owner categories to numeric values
- Handles missing and invalid data

## Project Notes

- The model uses pickled serialization for easy deployment
- Categorical features are transformed using a pre-fitted encoder
- Optional features (mileage, engine, max_power, seats) may contain missing values
- The application validates all input features before prediction

## License

This project is part of an academic assignment.
