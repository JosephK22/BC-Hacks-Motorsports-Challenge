// wheel_receiver.ino - reference ESP32 / ESP32-S3 sketch for the steering-wheel cue.
//
// main.py sends one line per update over USB serial (115200 baud):
//   lap,lap_distance_m,cum_energy_kwh,soc_pct,blue_led,red_led,buzzer_on,buzzer_freq_hz\n
//   e.g.  3,412.5,0.861,88.2,0,1,0,1050
// and this sketch shows it on the wheel exactly like visuals12.py does on screen:
//   POWER: blue LED on, red LED off, buzzer on (1050 Hz)
//   COAST: blue LED off, red LED on, buzzer off
//
// SET THE PINS BELOW to match your board's wiring before flashing.
// Buzzer: a passive buzzer driven with tone(); for an active buzzer, replace tone()/noTone()
// with digitalWrite(BUZZER_PIN, HIGH/LOW).

const int BLUE_LED_PIN = 4;   // <-- change to your wiring
const int RED_LED_PIN = 5;    // <-- change to your wiring
const int BUZZER_PIN = 6;     // <-- change to your wiring

const unsigned long LINK_TIMEOUT_MS = 2000;  // no line for this long -> everything off (safe)

String buf;
unsigned long lastLineMs = 0;
int lastFreq = -1;

void setWheel(bool blue, bool red, bool buzz, int freq) {
  digitalWrite(BLUE_LED_PIN, blue ? HIGH : LOW);
  digitalWrite(RED_LED_PIN, red ? HIGH : LOW);
  if (buzz && freq > 0) {
    if (freq != lastFreq) {
      tone(BUZZER_PIN, freq);
      lastFreq = freq;
    }
  } else if (lastFreq != -1) {
    noTone(BUZZER_PIN);
    lastFreq = -1;
  }
}

void handleLine(const String &line) {
  // Split on commas: 8 fields expected.
  String f[8];
  int n = 0, start = 0;
  for (int i = 0; i <= (int)line.length() && n < 8; i++) {
    if (i == (int)line.length() || line[i] == ',') {
      f[n++] = line.substring(start, i);
      start = i + 1;
    }
  }
  if (n < 8) {
    Serial.print("ERR expected 8 fields, got ");
    Serial.println(n);
    return;
  }
  bool blue = f[4].toInt() != 0;
  bool red = f[5].toInt() != 0;
  bool buzz = f[6].toInt() != 0;
  int freq = f[7].toInt();
  setWheel(blue, red, buzz, freq);
  lastLineMs = millis();
  // Echo back (main.py prints these as "[ESP32 Echo] ...").
  Serial.print("ACK lap ");
  Serial.print(f[0]);
  Serial.print(" soc ");
  Serial.print(f[3]);
  Serial.println(red ? " COAST" : " POWER");
}

void setup() {
  pinMode(BLUE_LED_PIN, OUTPUT);
  pinMode(RED_LED_PIN, OUTPUT);
  pinMode(BUZZER_PIN, OUTPUT);
  setWheel(false, false, false, 0);
  Serial.begin(115200);
  buf.reserve(96);
}

void loop() {
  while (Serial.available()) {
    char c = (char)Serial.read();
    if (c == '\n') {
      buf.trim();
      if (buf.length()) handleLine(buf);
      buf = "";
    } else if (buf.length() < 95) {
      buf += c;
    }
  }
  if (lastLineMs && millis() - lastLineMs > LINK_TIMEOUT_MS) {
    setWheel(false, false, false, 0);  // laptop stopped sending: go quiet
    lastLineMs = 0;
  }
}
