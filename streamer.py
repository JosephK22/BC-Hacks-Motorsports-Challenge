import time
import serial
import pandas as pd

# --- Configuration ---
SERIAL_PORT = "/dev/cu.usbmodem5C843005561"
BAUD_RATE = 115200
CSV_FILE = "BC_Hacks_Lift_and_cost.csv"

print(f"Connecting to ESP32-S3 on {SERIAL_PORT}...")
try:
  ser = serial.Serial(SERIAL_PORT, BAUD_RATE, timeout=1)
  time.sleep(2)  # Allow serial connection to reset
except Exception as e:
  print(f"Error opening serial port: {e}")
  exit(1)

print(f"Loading dataset: {CSV_FILE}")
df = pd.read_csv(CSV_FILE)

print("Starting hardware-in-the-loop (HIL) data stream...")
try:
  for index, row in df.iterrows():
    # Format telemetry string matching firmware parser
    payload = f"{int(row['lap'])},{row['lap_distance_m']},{row['cum_energy_kwh']},{row['soc_pct']}\n"

    ser.write(payload.encode("utf-8"))

    # Print to terminal for debugging
    print(
        f"Streamed -> Lap: {row['lap']} | Dist: {row['lap_distance_m']}m |"
        f" Energy: {row['cum_energy_kwh']}kWh | SoC: {row['soc_pct']}%"
    )

    # Stable stream delay to prevent flooding the microcontroller buffer
    time.sleep(0.1)

except KeyboardInterrupt:
  print("\nStream stopped by user.")
finally:
  ser.close()
  print("Serial connection closed.")
