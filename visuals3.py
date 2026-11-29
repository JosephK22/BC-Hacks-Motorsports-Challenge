import sys
import time
import pandas as pd
import serial

# --- Configuration ---
SERIAL_PORT = "/dev/cu.usbmodem5C843005561"
BAUD_RATE = 115200
CSV_FILE = "BC_Hacks_Lift_and_cost.csv"
BOOT_WAIT_S = 3.5
SEND_INTERVAL_S = 0.2  # Slightly slower (200ms) to ensure clean packet parsing


def connect():
  print(f"Connecting to ESP32-S3 on {SERIAL_PORT}...")
  try:
    ser = serial.Serial(SERIAL_PORT, BAUD_RATE, timeout=0.1)
  except Exception as e:
    print(f"Error opening serial port: {e}")
    sys.exit(1)
  print(
      f"Waiting {BOOT_WAIT_S} seconds for ESP32-S3 boot & USB initialization..."
  )
  time.sleep(BOOT_WAIT_S)
  ser.reset_input_buffer()
  ser.reset_output_buffer()
  return ser


def main():
  ser = connect()

  print(f"Loading dataset: {CSV_FILE}")
  try:
    df = pd.read_csv(CSV_FILE)
  except Exception as e:
    print(f"Error loading CSV file: {e}")
    ser.close()
    sys.exit(1)

  print("Starting hardware-in-the-loop (HIL) telemetry stream...")
  try:
    for _, row in df.iterrows():
      # Format clean comma-separated payload with explicit newline
      payload = (
          f"{int(row['lap'])},{float(row['lap_distance_m'])},"
          f"{float(row['cum_energy_kwh'])},{float(row['soc_pct'])}\n"
      )
      ser.write(payload.encode("utf-8"))

      print(
          f"Sent -> Lap: {int(row['lap'])} | Dist:"
          f" {row['lap_distance_m']}m"
      )

      # Read any response/debug print from ESP32
      while ser.in_waiting:
        resp = ser.readline().decode("utf-8", errors="ignore").strip()
        if resp:
          print(f"   [ESP32 Response] {resp}")

      time.sleep(SEND_INTERVAL_S)

    print("Stream complete.")
  except KeyboardInterrupt:
    print("\nStream stopped by user.")
  finally:
    ser.close()
    print("Serial connection closed.")


if __name__ == "__main__":
  main() 
