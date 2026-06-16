import numpy as np
import pandas as pd
from pathlib import Path

np.random.seed(42)
N = 2000

tenure = np.random.randint(1, 73, N)
monthly_charges = np.random.normal(70, 25, N).clip(20, 130)
support_calls = np.random.poisson(2, N)
contract_type = np.random.choice(["Month-to-month", "One year", "Two year"], N, p=[0.55, 0.25, 0.20])
payment_delay = np.random.poisson(3, N)
usage_hours = np.random.normal(45, 15, N).clip(1, 100)

risk = (
    0.04 * support_calls +
    0.025 * payment_delay +
    0.008 * monthly_charges -
    0.015 * tenure -
    0.01 * usage_hours +
    np.where(contract_type == "Month-to-month", 0.9, -0.4)
)
prob = 1 / (1 + np.exp(-risk))
churn = (np.random.rand(N) < prob).astype(int)

df = pd.DataFrame({
    "tenure": tenure,
    "monthly_charges": monthly_charges.round(2),
    "support_calls": support_calls,
    "contract_type": contract_type,
    "payment_delay_days": payment_delay,
    "usage_hours": usage_hours.round(2),
    "churn": churn,
})

Path("data").mkdir(exist_ok=True)
df.to_csv("data/customer_churn.csv", index=False)
print("Saved data/customer_churn.csv")
