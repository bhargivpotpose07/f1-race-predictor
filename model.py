import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor

def train_model():
    # Load datasets
    results = pd.read_csv("results.csv")
    drivers = pd.read_csv("drivers.csv")
    races = pd.read_csv("races.csv")
    circuits = pd.read_csv("circuits.csv")

    # Merge datasets
    df = results.merge(drivers, on="driverId")
    df = df.merge(races, on="raceId")
    df = df.merge(circuits, on="circuitId")

    # Check columns (optional debug)
    # print(df.columns)

    # Select correct columns
    df = df[[
        "driverRef",
        "name_y",     # circuit name
        "year",
        "grid",
        "position"
    ]]

    # Rename columns
    df.rename(columns={
        "driverRef": "driver",
        "name_y": "circuit"
    }, inplace=True)

    # Clean data
    df.replace("\\N", pd.NA, inplace=True)
    df["position"] = pd.to_numeric(df["position"], errors="coerce")
    df["grid"] = pd.to_numeric(df["grid"], errors="coerce")

    df = df.dropna()

    # 🔥 Feature: past performance
    df["driver_circuit_avg"] = df.groupby(["driver", "circuit"])["position"].transform("mean")

    # Encode categorical variables
    df = pd.get_dummies(df, columns=["driver", "circuit"])

    # Features & target
    X = df.drop("position", axis=1)
    y = df["position"]

    # Split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

    # Model
    model = RandomForestRegressor()
    model.fit(X_train, y_train)

    return model, X.columns