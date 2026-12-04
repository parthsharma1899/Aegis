// Aegis wearable firmware (ESP32): streams raw sensor readings over USB serial.
//
// Sensors (pins as wired on the Aegis board):
//   MAX30102 pulse (IR)        I2C SDA 21 / SCL 22, address 0x57
//   MPU6500 accelerometer      I2C SDA 21 / SCL 22, address 0x68
//   Grove GSR v1.2             analog GPIO 34 (ADC1), raw 12-bit units
//   DS18B20 temperature probe  1-Wire GPIO 13
//
// Output, 115200 baud, one line per pulse sample at 50 Hz (the MAX30102's own
// clock sets the pace, so samples are evenly spaced):
//   n:<seq>,ir:<raw IR>,gsr:<raw ADC 0-4095>,ax:<g>,ay:<g>,az:<g>,temp:<C>
// n counts up by 1 per sample, so a gap means a lost sample. A field is left
// empty (e.g. "ax:") when its sensor could not be read, never filled with 0.
// Lines starting with '#' are status lines; the header below repeats every 5 s
// so a reader that connects mid-stream still learns the format:
//   #aegis v1 rate=50
// The format is readable by the Arduino Serial Plotter too.

#include <Wire.h>
#include <OneWire.h>
#include <DallasTemperature.h>
#include "MAX30105.h"

#define I2C_SDA 21
#define I2C_SCL 22
#define GSR_PIN 34
#define DS18B20_PIN 13
#define MPU_ADDR 0x68

// 200 Hz with 4-sample averaging gives 50 samples per second.
const int PULSE_RATE_HZ = 50;
const byte LED_POWER = 0x1F, SAMPLE_AVG = 4, LED_MODE = 2, SAMPLE_RATE = 200;
const int PULSE_WIDTH = 411, ADC_RANGE = 4096;

MAX30105 pulse;
OneWire oneWire(DS18B20_PIN);
DallasTemperature probe(&oneWire);
DeviceAddress probeAddr;
bool havePulse = false, haveProbe = false;
float tempC = NAN;
unsigned long seq = 0, lastHeader = 0, lastTemp = 0, lastRetry = 0;

bool startPulse() {
  if (!pulse.begin(Wire, I2C_SPEED_FAST)) return false;
  pulse.setup(LED_POWER, SAMPLE_AVG, LED_MODE, SAMPLE_RATE, PULSE_WIDTH, ADC_RANGE);
  return true;
}

void setup() {
  Serial.begin(115200);
  analogReadResolution(12);
  analogSetPinAttenuation(GSR_PIN, ADC_11db);  // full 0-3.3 V range
  Wire.begin(I2C_SDA, I2C_SCL);

  Wire.beginTransmission(MPU_ADDR);  // wake the MPU6500
  Wire.write(0x6B);
  Wire.write(0);
  Wire.endTransmission(true);

  havePulse = startPulse();

  probe.begin();
  haveProbe = probe.getAddress(probeAddr, 0);
  if (haveProbe) {
    probe.setWaitForConversion(false);
    probe.requestTemperatures();
  }
  lastTemp = millis();
}

int readGsr() {
  long sum = 0;
  for (int i = 0; i < 16; i++) {
    sum += analogRead(GSR_PIN);
    delayMicroseconds(200);
  }
  return sum / 16;
}

bool readAccel(float &ax, float &ay, float &az) {
  Wire.beginTransmission(MPU_ADDR);
  Wire.write(0x3B);
  if (Wire.endTransmission(false) != 0) return false;
  if (Wire.requestFrom(MPU_ADDR, 6, true) != 6) return false;
  ax = (int16_t)(Wire.read() << 8 | Wire.read()) / 16384.0;
  ay = (int16_t)(Wire.read() << 8 | Wire.read()) / 16384.0;
  az = (int16_t)(Wire.read() << 8 | Wire.read()) / 16384.0;
  return true;
}

void printSample(uint32_t ir) {
  float ax, ay, az;
  bool accelOk = readAccel(ax, ay, az);
  int gsr = readGsr();

  Serial.print("n:");     Serial.print(seq++);
  Serial.print(",ir:");   Serial.print(ir);
  Serial.print(",gsr:");  Serial.print(gsr);
  Serial.print(",ax:");   if (accelOk) Serial.print(ax, 3);
  Serial.print(",ay:");   if (accelOk) Serial.print(ay, 3);
  Serial.print(",az:");   if (accelOk) Serial.print(az, 3);
  Serial.print(",temp:"); if (!isnan(tempC)) Serial.print(tempC, 2);
  Serial.println();
}

void loop() {
  unsigned long now = millis();

  if (now - lastHeader >= 5000) {
    lastHeader = now;
    Serial.print("#aegis v1 rate=");
    Serial.println(PULSE_RATE_HZ);
    if (!havePulse) Serial.println("#error pulse sensor (MAX30102) not found");
  }

  if (!havePulse) {  // keep retrying, e.g. after a loose cable is reseated
    if (now - lastRetry >= 1000) {
      lastRetry = now;
      havePulse = startPulse();
    }
    return;
  }

  // Temperature once a second, without waiting for the conversion.
  if (haveProbe && now - lastTemp >= 1000) {
    lastTemp = now;
    float t = probe.getTempC(probeAddr);
    tempC = (t == DEVICE_DISCONNECTED_C) ? NAN : t;
    probe.requestTemperatures();
  }

  // Drain every pulse sample the sensor has buffered; one output line each.
  pulse.check();
  while (pulse.available()) {
    printSample(pulse.getFIFOIR());
    pulse.nextSample();
  }
}
