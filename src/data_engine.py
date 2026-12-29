"""
RISKPULSE — PHASE 1: CALIBRATED SYNTHETIC DATA ENGINE
Generates 100,000 realistic FinTech transaction records with precise ~1% fraud class imbalance.
"""
import sys, os
sys.stdout.reconfigure(encoding='utf-8')

import numpy as np
import pandas as pd
import json, random
from datetime import datetime, timedelta

np.random.seed(42)
random.seed(42)

DATA_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "data"))
SRC_DIR = os.path.abspath(os.path.dirname(__file__))
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(SRC_DIR, exist_ok=True)

N_TRANSACTIONS = 100000

MERCHANT_CATEGORIES = {
    "Grocery & Supermarkets": {"prob": 0.30, "avg_amt": 850, "std_amt": 400},
    "Food Delivery & Dining": {"prob": 0.25, "avg_amt": 450, "std_amt": 250},
    "Utility Bills & Telecom": {"prob": 0.15, "avg_amt": 1200, "std_amt": 600},
    "E-Commerce Retail": {"prob": 0.18, "avg_amt": 2800, "std_amt": 1500},
    "Electronics & Gadgets": {"prob": 0.05, "avg_amt": 18500, "std_amt": 12000},
    "Travel & Airline Bookings": {"prob": 0.03, "avg_amt": 14000, "std_amt": 8000},
    "Crypto Currency On-Ramp": {"prob": 0.015, "avg_amt": 45000, "std_amt": 30000},
    "Online Gaming & Betting": {"prob": 0.015, "avg_amt": 12000, "std_amt": 9500},
    "Jewelry & Luxury Goods": {"prob": 0.010, "avg_amt": 65000, "std_amt": 40000},
}

CATEGORIES_LIST = list(MERCHANT_CATEGORIES.keys())
CATEGORIES_PROBS = [MERCHANT_CATEGORIES[c]["prob"] for c in CATEGORIES_LIST]
CATEGORIES_PROBS = [p / sum(CATEGORIES_PROBS) for p in CATEGORIES_PROBS]

PAYMENT_METHODS = ["UPI", "Credit Card", "Debit Card", "Net Banking", "Digital Wallet"]
PAYMENT_WEIGHTS = [0.55, 0.22, 0.12, 0.08, 0.03]

CITIES = [
    {"city": "Mumbai", "lat": 19.0760, "lon": 72.8777, "country": "IN"},
    {"city": "Delhi NCR", "lat": 28.6139, "lon": 77.2090, "country": "IN"},
    {"city": "Bengaluru", "lat": 12.9716, "lon": 77.5946, "country": "IN"},
    {"city": "Hyderabad", "lat": 17.3850, "lon": 78.4867, "country": "IN"},
    {"city": "Kolkata", "lat": 22.5726, "lon": 88.3639, "country": "IN"},
    {"city": "Pune", "lat": 18.5204, "lon": 73.8567, "country": "IN"},
    {"city": "Chennai", "lat": 13.0827, "lon": 80.2707, "country": "IN"},
    {"city": "Dubai", "lat": 25.2048, "lon": 55.2708, "country": "AE"},
    {"city": "London", "lat": 51.5074, "lon": -0.1278, "country": "GB"},
    {"city": "Singapore", "lat": 1.3521, "lon": 103.8198, "country": "SG"},
    {"city": "Lagos", "lat": 6.5244, "lon": 3.3792, "country": "NG"},
    {"city": "Moscow", "lat": 55.7558, "lon": 37.6173, "country": "RU"}
]

print(f"[...] Generating {N_TRANSACTIONS:,} calibrated FinTech transaction records...")

N_USERS = 8000
users = []
for i in range(N_USERS):
    base_city = random.choice(CITIES[:7])
    users.append({
        "user_id": f"USR-{10000 + i}",
        "user_name": f"User_{i+1}",
        "home_city": base_city["city"],
        "home_lat": base_city["lat"],
        "home_lon": base_city["lon"],
        "avg_monthly_spend": float(np.random.gamma(shape=3.0, scale=8000)),
        "typical_device_id": f"DEV-{random.randint(1000, 9999)}"
    })

start_time = datetime.now() - timedelta(days=30)
records = []

for i in range(N_TRANSACTIONS):
    user = random.choice(users)
    method = np.random.choice(PAYMENT_METHODS, p=PAYMENT_WEIGHTS)
    category = np.random.choice(CATEGORIES_LIST, p=CATEGORIES_PROBS)
    cat_meta = MERCHANT_CATEGORIES[category]
    
    time_offset_hours = np.random.uniform(0, 30 * 24)
    txn_time = start_time + timedelta(hours=time_offset_hours)
    hour = txn_time.hour
    
    base_amount = np.random.normal(cat_meta["avg_amt"], cat_meta["std_amt"])
    amount = max(15.0, round(float(base_amount), 2))
    
    user_mean = user["avg_monthly_spend"] / 30.0
    user_std = max(user_mean * 0.4, 50.0)
    amount_z_score = round((amount - user_mean) / user_std, 2)
    
    is_foreign = random.random() < 0.015
    if is_foreign:
        loc = random.choice(CITIES[7:])
    else:
        loc = next(c for c in CITIES if c["city"] == user["home_city"]) if random.random() < 0.90 else random.choice(CITIES[:7])
        
    is_fraud = 0
    fraud_reason = "None (Legitimate Transaction)"
    
    # Rare high-impact fraud patterns (~1.0% overall rate)
    rand_val = random.random()
    
    # 1. Midnight Crypto Burst
    if category in ["Crypto Currency On-Ramp", "Online Gaming & Betting"] and amount > 35000 and (hour >= 1 and hour <= 4) and rand_val < 0.20:
        is_fraud = 1
        fraud_reason = "High-Value Odd-Hour Crypto/Gaming Spike"
    # 2. Impossible Foreign Travel
    elif is_foreign and loc["country"] in ["NG", "RU"] and rand_val < 0.35:
        is_fraud = 1
        fraud_reason = "Impossible Geo-Velocity Anomaly (Foreign High-Risk IP)"
    # 3. Behavioral Extreme Outlier (Z > 5.0)
    elif amount_z_score > 5.5 and rand_val < 0.25:
        is_fraud = 1
        fraud_reason = "Severe Behavioral Spend Deviation (Z > 5.5)"
    # 4. Random carding velocity burst
    elif rand_val < 0.0035:
        is_fraud = 1
        fraud_reason = "Automated Velocity Burst / Carding Attack"

    velocity_10m = int(np.random.poisson(lam=1.1) if not is_fraud else np.random.poisson(lam=9.2))
    device_id = user["typical_device_id"] if not is_fraud or random.random() < 0.2 else f"DEV-SPOOF-{random.randint(5000, 9999)}"
    device_trust = round(float(np.random.uniform(80, 99) if not is_fraud else np.random.uniform(5, 35)), 1)
    
    records.append({
        "txn_id": f"TXN-{100000 + i}",
        "timestamp": txn_time.strftime("%Y-%m-%d %H:%M:%S"),
        "user_id": user["user_id"],
        "user_name": user["user_name"],
        "amount": amount,
        "amount_z_score": amount_z_score,
        "payment_method": method,
        "category": category,
        "city": loc["city"],
        "country": loc["country"],
        "lat": loc["lat"],
        "lon": loc["lon"],
        "velocity_10m": velocity_10m,
        "device_id": device_id,
        "device_trust": device_trust,
        "hour_of_day": hour,
        "is_fraud": is_fraud,
        "fraud_reason": fraud_reason
    })

df = pd.DataFrame(records)
df = df.sort_values(by="timestamp").reset_index(drop=True)

out_csv = os.path.join(DATA_DIR, "transactions.csv")
out_parquet = os.path.join(DATA_DIR, "transactions.parquet")

df.to_csv(out_csv, index=False)
df.to_parquet(out_parquet, index=False)

fraud_count = df["is_fraud"].sum()
fraud_rate = (fraud_count / len(df)) * 100
total_volume = df["amount"].sum()
fraud_volume = df[df["is_fraud"] == 1]["amount"].sum()

print(f"[OK] Generated {len(df):,} transactions successfully!")
print(f"     Total GMV Volume: ₹{total_volume:,.2f}")
print(f"     Fraud Count: {fraud_count:,} ({fraud_rate:.2f}% realistic rate)")
print(f"     Fraud GMV Exposure: ₹{fraud_volume:,.2f}")
print(f"     Saved dataset to:\n     {out_csv}\n     {out_parquet}")
