Proposed AI models

Real-time / Edge model — Irrigation decision (binary or small regression)

Model type: small decision-tree-like or tiny neural network (e.g., 2–3 fully connected layers) or a light XGBoost model exported to a small runtime. Runs on gateway or Pi.

Inputs: soil moisture (near-real-time), soil temp, air temp/humidity, recent rainfall, crop stage, evapotranspiration estimate.

Output: irrigate_now (yes/no) or water_quantity (liters) for next control cycle.

Cloud / Server model — Crop yield prediction

Model type: Random Forest / XGBoost or LSTM (if time-series) / Transformer-based time-series model if you have abundant historical time-series data. Ensemble methods often work best with tabular agronomic data.

Inputs: historical yield, daily meteorological data, soil data, NDVI/time-series remote-sensing indices, irrigation events, fertilizer application history.

Output: predicted yield per hectare, categorical risk (low/medium/high).

Why split?

Edge provides fast closed-loop control; cloud handles compute-heavy tasks that benefit from historical data and larger models.

Data flow diagram (textual / ASCII)
[Field Sensors] ---> (LoRa / WiFi / BLE) ---> [Edge Gateway (Raspberry Pi / MCU)]
       |                                                 |
       |                                                 |--> Local DB / Buffer
       |                                                 |--> Edge Model (Irrigation decisions)
       |                                                 |        |
       |                                                 |        v
       |                                                 |     [Irrigation Controller / Valve]
       v                                                 |
[Drone / Fixed Cameras] ---> (WiFi / Manual Upload) --->  |
                                                       v
                                               [Cloud / Server]
                                               - Data Lake (historical)
                                               - Yield prediction model (XGBoost / LSTM)
                                               - Dashboard / Alerts
                                               - Long-term training & retraining


Explanation

Sensors send frequent small messages (e.g., every 5–60 minutes) to the gateway via low-power long-range (LoRa) or WiFi.

The gateway runs an edge inference model to decide irrigation commands in real time, based on recent sensor values and simple rules.

Periodically (daily) the gateway uploads aggregated data to the cloud for logging, model retraining, and yield forecasting.

The cloud model produces seasonal yield forecasts and recommends fertilizer / irrigation schedules, which are synced back to the gateway.