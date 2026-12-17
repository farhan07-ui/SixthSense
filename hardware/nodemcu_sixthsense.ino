// SixthSense NodeMCU firmware
// LEDs: LEFT GPIO5 (D1), CENTRE GPIO4 (D2), RIGHT GPIO14 (D5)
// Active buzzers: LEFT GPIO12 (D6), CENTRE GPIO13 (D7), RIGHT GPIO16 (D0)
// Receives newline-terminated JSON from the backend at 115200 baud.

#include <ArduinoJson.h>

#define LEFT_LED 5
#define CENTRE_LED 4
#define RIGHT_LED 14

#define LEFT_BUZZER 12
#define CENTRE_BUZZER 13
#define RIGHT_BUZZER 16

const unsigned long BEEP_MS = 200;
const unsigned long GAP_MS = 200;
const unsigned long COMMAND_TIMEOUT_MS = 3000;

String inputData;
String currentDirection = "NONE";
String currentDistance = "NONE";

unsigned long lastCommandTime = 0;
unsigned long patternTimer = 0;
int beepCount = 0;
int beepsCompleted = 0;
bool buzzerOn = false;
bool patternActive = false;

void setup() {
  Serial.begin(115200);
  inputData.reserve(256);

  pinMode(LEFT_LED, OUTPUT);
  pinMode(CENTRE_LED, OUTPUT);
  pinMode(RIGHT_LED, OUTPUT);
  pinMode(LEFT_BUZZER, OUTPUT);
  pinMode(CENTRE_BUZZER, OUTPUT);
  pinMode(RIGHT_BUZZER, OUTPUT);

  allOutputsOff();
}

void loop() {
  readSerialData();
  updatePattern();

  if (currentDirection != "NONE" &&
      millis() - lastCommandTime > COMMAND_TIMEOUT_MS) {
    currentDirection = "NONE";
    currentDistance = "NONE";
    patternActive = false;
    allOutputsOff();
  }
}

void readSerialData() {
  while (Serial.available() > 0) {
    char c = (char)Serial.read();
    if (c == '\0') continue;

    if (c == '\n') {
      inputData.trim();
      if (inputData.length() > 0) processCommand(inputData);
      inputData = "";
    } else if (c != '\r' && isPrintable(c)) {
      inputData += c;
      if (inputData.length() > 250) inputData = "";
    }
  }
}

void processCommand(const String& data) {
  StaticJsonDocument<256> doc;
  if (deserializeJson(doc, data)) return;

  String newDirection = doc["direction"] | "NONE";
  String newDistance = doc["distance_level"] | "NONE";
  newDirection.toUpperCase();
  newDistance.toUpperCase();
  if (newDirection == "CENTER") newDirection = "CENTRE";

  if (newDirection != "LEFT" && newDirection != "CENTRE" &&
      newDirection != "RIGHT") {
    newDirection = "NONE";
  }

  bool changed = newDirection != currentDirection;
  currentDirection = newDirection;
  currentDistance = newDistance;
  lastCommandTime = millis();

  if (currentDirection == "NONE") {
    patternActive = false;
    allOutputsOff();
    return;
  }

  setDirectionLed();

  // A new direction interrupts the old pattern. Same-direction heartbeat
  // refreshes the timeout without restarting a pattern already in progress.
  if (changed || !patternActive) startPattern();
}

void setDirectionLed() {
  digitalWrite(LEFT_LED, currentDirection == "LEFT" ? HIGH : LOW);
  digitalWrite(CENTRE_LED, currentDirection == "CENTRE" ? HIGH : LOW);
  digitalWrite(RIGHT_LED, currentDirection == "RIGHT" ? HIGH : LOW);
}

void startPattern() {
  stopBuzzers();
  if (currentDirection == "LEFT") beepCount = 1;
  else if (currentDirection == "CENTRE") beepCount = 2;
  else if (currentDirection == "RIGHT") beepCount = 3;
  else beepCount = 0;

  beepsCompleted = 0;
  buzzerOn = false;
  patternActive = beepCount > 0;
  patternTimer = millis();
}

void updatePattern() {
  if (!patternActive) return;

  unsigned long now = millis();
  if (!buzzerOn && beepsCompleted < beepCount &&
      (beepsCompleted == 0 || now - patternTimer >= GAP_MS)) {
    setActiveBuzzer(HIGH);
    buzzerOn = true;
    patternTimer = now;
  } else if (buzzerOn && now - patternTimer >= BEEP_MS) {
    setActiveBuzzer(LOW);
    buzzerOn = false;
    beepsCompleted++;
    patternTimer = now;
    if (beepsCompleted >= beepCount) patternActive = false;
  }
}

void setActiveBuzzer(int state) {
  digitalWrite(LEFT_BUZZER, currentDirection == "LEFT" ? state : LOW);
  digitalWrite(CENTRE_BUZZER, currentDirection == "CENTRE" ? state : LOW);
  digitalWrite(RIGHT_BUZZER, currentDirection == "RIGHT" ? state : LOW);
}

void stopBuzzers() {
  digitalWrite(LEFT_BUZZER, LOW);
  digitalWrite(CENTRE_BUZZER, LOW);
  digitalWrite(RIGHT_BUZZER, LOW);
}

void allOutputsOff() {
  digitalWrite(LEFT_LED, LOW);
  digitalWrite(CENTRE_LED, LOW);
  digitalWrite(RIGHT_LED, LOW);
  stopBuzzers();
}
