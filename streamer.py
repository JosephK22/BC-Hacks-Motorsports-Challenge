import sys
import time
import pandas as pd
import serial

# --- Configuration ---
SERIAL_PORT = "/dev/cu.usbmodem5C843005561"
BAUD_RATE = 115200
CSV_FILE = "BC_Hacks_Lift_and_cost.csv"
BOOT_WAIT_S = 3
ACK_TIMEOUT_S = 6
ACK_ATTEMPTS = 3
SEND_INTERVAL_S = 0.1


def connect():
  print(f"Connecting to ESP32-S3 on {SERIAL_PORT}...")
  try:
    ser = serial.Serial(SERIAL_PORT, BAUD_RATE, timeout=0.2)
  except Exception as e:
    print(f"Error opening serial port: {e}")
    sys.exit(1)
  print(
      f"Waiting {BOOT_WAIT_S} seconds for ESP32-S3 boot & serial"
      " initialization..."
  )
  time.sleep(BOOT_WAIT_S)
  ser.reset_input_buffer()
  return ser


def handshake(ser):
  for attempt in range(1, ACK_ATTEMPTS + 1):
    print(f"Sending INIT_START (attempt {attempt}/{ACK_ATTEMPTS})...")
    ser.write(b"INIT_START\n")
    deadline = time.time() + ACK_TIMEOUT_S
    while time.time() < deadline:
      resp = ser.readline().decode("utf-8", errors="ignore").strip()
      if not resp:
        continue
      print(f"ESP32 response: {resp}")
      if "ACK" in resp:
        return True
  return False


def drain(ser):
  """Read and print echo lines sent back by the ESP32 to confirm data arrival."""
  while ser.in_waiting:
    line = ser.readline().decode("utf-8", errors="ignore").strip()
    if line:
      print(f"   [ESP32 Echo] {line}")


def main():
  ser = connect()

  print(f"Loading dataset: {CSV_FILE}")
  try:
    df = pd.read_csv(CSV_FILE)
  except Exception as e:
    print(f"Error loading CSV file: {e}")
    ser.close()
    sys.exit(1)

  if not handshake(ser):
    print("No ACK from ESP32. Check USB CDC settings, baud rate, and wiring.")
    ser.close()
    sys.exit(1)

  print("ACK received. Starting hardware-in-the-loop (HIL) data stream...")
  try:
    for _, row in df.iterrows():
      payload = (
          f"{int(row['lap'])},{row['lap_distance_m']},"
          f"{row['cum_energy_kwh']},{row['soc_pct']}\n"
      )
      ser.write(payload.encode("utf-8"))

      print(
          f"Streamed -> Lap: {int(row['lap'])} | Dist:"
          f" {row['lap_distance_m']}m | Energy: {row['cum_energy_kwh']}kWh |"
          f" SoC: {row['soc_pct']}%"
      )

      drain(ser)
      time.sleep(SEND_INTERVAL_S)
    print("Stream complete.")
  except KeyboardInterrupt:
    print("\nStream stopped by user.")
  finally:
    ser.close()
    print("Serial connection closed.")


if __name__ == "__main__":
  main()
