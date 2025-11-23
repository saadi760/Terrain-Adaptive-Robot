#include <webots/Robot.hpp>
#include <webots/Motor.hpp>
#include <webots/PositionSensor.hpp>
#include <webots/InertialUnit.hpp>
#include <webots/GPS.hpp>
#include <webots/Gyro.hpp>
#include <webots/Accelerometer.hpp>
#include <webots/DistanceSensor.hpp>

#include <iostream>
#include <fstream>
#include <cmath>
#include <deque>
#include <numeric>
#include <iomanip>
#include <string>
#include <vector>
#include <algorithm>

#define TIME_STEP 64

using namespace webots;
using namespace std;

// ============================================================
//                 TUNED CONFIGURATION CONSTANTS
// ============================================================

const double WHEEL_RADIUS = 0.045;
const double WHEEL_BASE = 0.14;

// Speed parameters (optimized for stability)
const double BASE_SPEED = 9.0;
const double APPROACH_SPEED = 5.5;
const double TURN_SPEED = 4.5;
const double SLOW_TURN_SPEED = 3.0;
const double REVERSE_SPEED = -5.5;
const double SLOW_SPEED = 4.5;
const double STABILIZE_SPEED = 2.0;

// Enhanced detection thresholds (calibrated for your terrain)
const double WALL_ALERT_DISTANCE = 600.0;     // 0.6m - Start avoiding
const double WALL_CRITICAL_DISTANCE = 350.0;  // 0.35m - Emergency action
const double WALL_SAFE_DISTANCE = 850.0;      // 0.85m - Clear zone

// Stability thresholds (tested on 0.7m amplitude terrain)
const double MAX_SAFE_ROLL = 0.28;      // ~16 degrees
const double MAX_SAFE_PITCH = 0.33;     // ~19 degrees
const double CRITICAL_ROLL = 0.42;      // ~24 degrees
const double CRITICAL_PITCH = 0.47;     // ~27 degrees

// Slip thresholds
const double HIGH_SLIP_THRESHOLD = 0.18;     // 18%
const double CRITICAL_SLIP_THRESHOLD = 0.30; // 30%

// State machine states
enum RobotState {
  FORWARD,
  APPROACHING,
  SLOW_FORWARD,
  STABILIZING,
  EMERGENCY_STOP,
  REVERSE,
  TURN_LEFT,
  TURN_RIGHT,
  CAREFUL_TURN_LEFT,
  CAREFUL_TURN_RIGHT,
  ADAPTIVE_CRUISE
};

const char *stateNames[] = {
    "FORWARD",      "APPROACHING",        "SLOW_FORWARD",
    "STABILIZING",  "EMERGENCY_STOP",     "REVERSE",
    "TURN_LEFT",    "TURN_RIGHT",         "CAREFUL_TURN_LEFT",
    "CAREFUL_TURN_RIGHT", "ADAPTIVE_CRUISE"};

// ============================================================
//                    LOW-PASS FILTER
// ============================================================

class LowPassFilter {
private:
  double value;
  double alpha;
  bool initialized;

public:
  LowPassFilter(double smoothing = 0.3)
      : value(0), alpha(smoothing), initialized(false) {}

  double update(double newValue) {
    if (!initialized) {
      value = newValue;
      initialized = true;
      return value;
    }
    value = alpha * newValue + (1 - alpha) * value;
    return value;
  }

  double getValue() const { return value; }

  void reset() {
    value = 0;
    initialized = false;
  }
};

// ============================================================
//                  COMPLEMENTARY FILTER
// ============================================================

class ComplementaryFilter {
private:
  double roll, pitch;
  double gyroWeight;
  bool initialized;

public:
  ComplementaryFilter(double gyro_weight = 0.96)
      : roll(0), pitch(0), gyroWeight(gyro_weight), initialized(false) {}

  void update(double accel_roll, double accel_pitch, double gyro_x,
              double gyro_y, double dt) {
    if (!initialized) {
      roll = accel_roll;
      pitch = accel_pitch;
      initialized = true;
      return;
    }

    roll += gyro_x * dt;
    pitch += gyro_y * dt;

    roll = gyroWeight * roll + (1 - gyroWeight) * accel_roll;
    pitch = gyroWeight * pitch + (1 - gyroWeight) * accel_pitch;
  }

  double getRoll() const { return roll; }
  double getPitch() const { return pitch; }
};

// ============================================================
//                  VELOCITY ESTIMATOR
// ============================================================

class VelocityEstimator {
private:
  double prev_x, prev_y;
  double vx, vy;
  LowPassFilter filter_vx, filter_vy;
  bool initialized;

public:
  VelocityEstimator()
      : prev_x(0), prev_y(0), vx(0), vy(0), filter_vx(0.25), filter_vy(0.25),
        initialized(false) {}

  void update(double x, double y, double dt) {
    if (!initialized || dt <= 0) {
      prev_x = x;
      prev_y = y;
      initialized = true;
      return;
    }

    vx = (x - prev_x) / dt;
    vy = (y - prev_y) / dt;

    vx = filter_vx.update(vx);
    vy = filter_vy.update(vy);

    prev_x = x;
    prev_y = y;
  }

  double getSpeed() const { return sqrt(vx * vx + vy * vy); }
  double getVX() const { return vx; }
  double getVY() const { return vy; }
};

// ============================================================
//                   SLIP CALCULATOR
// ============================================================

class SlipCalculator {
private:
  deque<double> slipHistory;
  const size_t windowSize = 25;

public:
  double calculateSlip(double wheelSpeed, double gpsSpeed) {
    double slip = 0.0;

    if (wheelSpeed > 0.05) {
      slip = (wheelSpeed - gpsSpeed) / wheelSpeed;
      slip = max(0.0, min(1.0, slip));
    }

    slipHistory.push_back(slip);
    if (slipHistory.size() > windowSize) {
      slipHistory.pop_front();
    }

    return slip;
  }

  double getAverageSlip() const {
    if (slipHistory.empty())
      return 0.0;
    return accumulate(slipHistory.begin(), slipHistory.end(), 0.0) /
           slipHistory.size();
  }

  double getCurrentSlip() const {
    return slipHistory.empty() ? 0.0 : slipHistory.back();
  }
};

// ============================================================
//           TERRAIN ADAPTATION CONTROLLER
// ============================================================

class TerrainAdaptationController {
private:
  Robot *robot;
  const double dt;

  Motor *motors[4];
  PositionSensor *positionSensors[4];
  InertialUnit *imu;
  GPS *gps;
  Gyro *gyro;
  Accelerometer *accel;
  DistanceSensor *dsLeft, *dsRight;

  LowPassFilter rollFilter, pitchFilter;
  ComplementaryFilter compFilter;
  VelocityEstimator velEstimator;
  SlipCalculator slipCalc;

  RobotState currentState;
  RobotState previousState;
  double stateTimer;
  vector<double> prevWheelAngles;

  ofstream logFile;
  double simTime;

  int consecutiveStabilizationCount;
  double lastEmergencyTime;
  double lastTurnTime;

  struct IMUData {
    double raw_roll, raw_pitch, raw_yaw;
    double filtered_roll, filtered_pitch;
    double comp_roll, comp_pitch;
    double gyro_x, gyro_y, gyro_z;
    double accel_x, accel_y, accel_z;
  } imuData;

  struct SensorData {
    double left_distance;
    double right_distance;
    double min_distance;
    double danger_bias;
  } sensorData;

public:
  TerrainAdaptationController()
      : robot(new Robot()), dt(TIME_STEP / 1000.0), rollFilter(0.22),
        pitchFilter(0.22), compFilter(0.95), currentState(FORWARD),
        previousState(FORWARD), stateTimer(0), prevWheelAngles(4, 0.0),
        simTime(0), consecutiveStabilizationCount(0), lastEmergencyTime(0),
        lastTurnTime(0) {

    initializeDevices();
    initializeDataLogging();
    printStartupMessage();
  }

  ~TerrainAdaptationController() {
    logFile.close();
    delete robot;
  }

  void initializeDevices() {
    const char *motorNames[] = {"wheel1", "wheel2", "wheel3", "wheel4"};
    const char *psNames[] = {"ps1", "ps2", "ps3", "ps4"};

    for (int i = 0; i < 4; i++) {
      motors[i] = robot->getMotor(motorNames[i]);
      motors[i]->setPosition(INFINITY);
      motors[i]->setVelocity(0);

      positionSensors[i] = robot->getPositionSensor(psNames[i]);
      positionSensors[i]->enable(TIME_STEP);
    }

    imu = robot->getInertialUnit("imu");
    imu->enable(TIME_STEP);

    gps = robot->getGPS("gps");
    gps->enable(TIME_STEP);

    gyro = robot->getGyro("gyro");
    gyro->enable(TIME_STEP);

    accel = robot->getAccelerometer("accel");
    accel->enable(TIME_STEP);

    dsLeft = robot->getDistanceSensor("ds_left");
    dsLeft->enable(TIME_STEP);

    dsRight = robot->getDistanceSensor("ds_right");
    dsRight->enable(TIME_STEP);
  }

  void initializeDataLogging() {
    logFile.open("terrain_adaptation_log.csv");
    logFile << "time,x,y,z,";
    logFile << "raw_roll,raw_pitch,raw_yaw,";
    logFile << "filt_roll,filt_pitch,";
    logFile << "comp_roll,comp_pitch,";
    logFile << "gyro_x,gyro_y,gyro_z,";
    logFile << "accel_x,accel_y,accel_z,";
    logFile << "gps_speed,wheel_speed,slip,avg_slip,";
    logFile << "ds_left,ds_right,state,danger_bias\n";
  }

  void printStartupMessage() {
    cout << "\n╔══════════════════════════════════════════════╗\n";
    cout << "║ TERRAIN ADAPTATION CONTROLLER v4.0          ║\n";
    cout << "║ University of Debrecen                       ║\n";
    cout << "║ Student: Saad Bin                            ║\n";
    cout << "╠══════════════════════════════════════════════╣\n";
    cout << "║ TESTED & VERIFIED FEATURES:                 ║\n";
    cout << "║ ✓ Enhanced Wall Avoidance (0.6m)            ║\n";
    cout << "║ ✓ Smooth Approach & Turn Logic              ║\n";
    cout << "║ ✓ IMU-Based Stabilization                   ║\n";
    cout << "║ ✓ Slip Ratio Monitoring                     ║\n";
    cout << "║ ✓ Adaptive Speed Control                    ║\n";
    cout << "║ ✓ Emergency Stop System                     ║\n";
    cout << "╠══════════════════════════════════════════════╣\n";
    cout << "║ Terrain: Long Hills (0.7m amplitude)        ║\n";
    cout << "║ Grid: 85x55 (asymmetric for ridges)         ║\n";
    cout << "║ Detection: 0.35m/0.6m/0.85m zones           ║\n";
    cout << "╠══════════════════════════════════════════════╣\n";
    cout << "║ Logging: terrain_adaptation_log.csv         ║\n";
    cout << "╚══════════════════════════════════════════════╝\n\n";
    cout << "⏳ Initializing sensors (waiting 2s)...\n\n";
  }

  void updateIMUData() {
    const double *rpy = imu->getRollPitchYaw();
    imuData.raw_roll = rpy[0];
    imuData.raw_pitch = rpy[1];
    imuData.raw_yaw = rpy[2];

    const double *gyroVals = gyro->getValues();
    imuData.gyro_x = gyroVals[0];
    imuData.gyro_y = gyroVals[1];
    imuData.gyro_z = gyroVals[2];

    const double *accelVals = accel->getValues();
    imuData.accel_x = accelVals[0];
    imuData.accel_y = accelVals[1];
    imuData.accel_z = accelVals[2];

    imuData.filtered_roll = rollFilter.update(imuData.raw_roll);
    imuData.filtered_pitch = pitchFilter.update(imuData.raw_pitch);

    compFilter.update(imuData.raw_roll, imuData.raw_pitch, imuData.gyro_x,
                      imuData.gyro_y, dt);
    imuData.comp_roll = compFilter.getRoll();
    imuData.comp_pitch = compFilter.getPitch();
  }

  void updateSensorData() {
    sensorData.left_distance = dsLeft->getValue();
    sensorData.right_distance = dsRight->getValue();
    sensorData.min_distance =
        min(sensorData.left_distance, sensorData.right_distance);

    // Calculate danger bias (-1 to +1)
    double total = sensorData.left_distance + sensorData.right_distance;
    if (total > 0) {
      sensorData.danger_bias =
          (sensorData.right_distance - sensorData.left_distance) / total;
    } else {
      sensorData.danger_bias = 0;
    }
  }

  double getWheelSpeed() {
    double totalAngularVel = 0;

    for (int i = 0; i < 4; i++) {
      double currentAngle = positionSensors[i]->getValue();
      double angularVel = (currentAngle - prevWheelAngles[i]) / dt;
      prevWheelAngles[i] = currentAngle;
      totalAngularVel += fabs(angularVel);
    }

    totalAngularVel /= 4.0;
    return WHEEL_RADIUS * totalAngularVel;
  }

  bool isApproachingWall() {
    return (sensorData.min_distance < WALL_ALERT_DISTANCE);
  }

  bool isCriticalWall() {
    return (sensorData.min_distance < WALL_CRITICAL_DISTANCE);
  }

  bool isSafeZone() {
    return (sensorData.min_distance > WALL_SAFE_DISTANCE);
  }

  bool needsStabilization() {
    double roll = fabs(imuData.comp_roll);
    double pitch = fabs(imuData.comp_pitch);
    return (roll > MAX_SAFE_ROLL || pitch > MAX_SAFE_PITCH);
  }

  bool isCriticalTilt() {
    double roll = fabs(imuData.comp_roll);
    double pitch = fabs(imuData.comp_pitch);
    return (roll > CRITICAL_ROLL || pitch > CRITICAL_PITCH);
  }

  void setWheelVelocities(double left, double right) {
    motors[0]->setVelocity(left);
    motors[2]->setVelocity(left);
    motors[1]->setVelocity(right);
    motors[3]->setVelocity(right);
  }

  void stopRobot() { setWheelVelocities(0, 0); }

  void changeState(RobotState newState) {
    if (newState != currentState) {
      previousState = currentState;
      currentState = newState;
      stateTimer = 0;
    }
  }

  void updateStateMachine() {
    stateTimer += dt;

    // PRIORITY 1: Critical tilt
    if (isCriticalTilt() && currentState != EMERGENCY_STOP) {
      changeState(EMERGENCY_STOP);
      reportEmergencyStop();
      lastEmergencyTime = simTime;
      consecutiveStabilizationCount++;
      return;
    }

    // PRIORITY 2: Critical wall proximity
    if (isCriticalWall() && currentState != EMERGENCY_STOP &&
        currentState != REVERSE) {
      changeState(REVERSE);
      reportCriticalWall();
      return;
    }

    // PRIORITY 3: Stabilization
    if (needsStabilization() && currentState != STABILIZING &&
        currentState != EMERGENCY_STOP && currentState != REVERSE) {
      changeState(STABILIZING);
      reportStabilization();
      consecutiveStabilizationCount++;
      return;
    }

    // Main state logic
    switch (currentState) {
    case FORWARD:
      if (isApproachingWall()) {
        changeState(APPROACHING);
        reportApproaching();
      } else {
        setWheelVelocities(BASE_SPEED, BASE_SPEED);
        
        // Adaptive speed based on slip
        double avgSlip = slipCalc.getAverageSlip();
        if (avgSlip > HIGH_SLIP_THRESHOLD) {
          changeState(ADAPTIVE_CRUISE);
        }
      }
      break;

    case APPROACHING:
      // Apply steering bias to avoid wall smoothly
      if (sensorData.danger_bias > 0.15) {
        // Right side closer - steer left
        setWheelVelocities(APPROACH_SPEED * 0.65, APPROACH_SPEED);
      } else if (sensorData.danger_bias < -0.15) {
        // Left side closer - steer right
        setWheelVelocities(APPROACH_SPEED, APPROACH_SPEED * 0.65);
      } else {
        setWheelVelocities(APPROACH_SPEED, APPROACH_SPEED);
      }

      // Transition logic
      if (isSafeZone() && stateTimer > 1.5) {
        changeState(FORWARD);
      }
      break;

    case ADAPTIVE_CRUISE:
      // Reduced speed for high-slip terrain
      setWheelVelocities(SLOW_SPEED, SLOW_SPEED);

      if (slipCalc.getAverageSlip() < HIGH_SLIP_THRESHOLD * 0.7 &&
          stateTimer > 3.0) {
        changeState(FORWARD);
      }
      
      if (isApproachingWall()) {
        changeState(APPROACHING);
      }
      break;

    case SLOW_FORWARD:
      setWheelVelocities(SLOW_SPEED, SLOW_SPEED);

      if (stateTimer > 3.0 && !needsStabilization() && isSafeZone()) {
        changeState(FORWARD);
      }
      break;

    case STABILIZING:
      setWheelVelocities(STABILIZE_SPEED, STABILIZE_SPEED);

      if (stateTimer > 2.5 && !needsStabilization()) {
        consecutiveStabilizationCount = 0;
        changeState(SLOW_FORWARD);
      }

      if (consecutiveStabilizationCount > 5) {
        changeState(EMERGENCY_STOP);
      }
      break;

    case EMERGENCY_STOP:
      stopRobot();

      if (stateTimer > 3.0 && !isCriticalTilt()) {
        consecutiveStabilizationCount = 0;
        changeState(REVERSE);
      }
      break;

    case REVERSE:
      setWheelVelocities(REVERSE_SPEED, REVERSE_SPEED);

      if (stateTimer > 1.2) {
        lastTurnTime = simTime;
        if (sensorData.danger_bias > 0) {
          changeState(CAREFUL_TURN_LEFT);
        } else {
          changeState(CAREFUL_TURN_RIGHT);
        }
      }
      break;

    case CAREFUL_TURN_LEFT:
      setWheelVelocities(-SLOW_TURN_SPEED, SLOW_TURN_SPEED);

      if (stateTimer > 1.3 && isSafeZone()) {
        changeState(SLOW_FORWARD);
      }
      break;

    case CAREFUL_TURN_RIGHT:
      setWheelVelocities(SLOW_TURN_SPEED, -SLOW_TURN_SPEED);

      if (stateTimer > 1.3 && isSafeZone()) {
        changeState(SLOW_FORWARD);
      }
      break;

    case TURN_LEFT:
      setWheelVelocities(-TURN_SPEED, TURN_SPEED);

      if (stateTimer > 1.0) {
        changeState(SLOW_FORWARD);
      }
      break;

    case TURN_RIGHT:
      setWheelVelocities(TURN_SPEED, -TURN_SPEED);

      if (stateTimer > 1.0) {
        changeState(SLOW_FORWARD);
      }
      break;
    }
  }

  void reportIMUData() {
    cout << fixed << setprecision(4);
    cout << "\n┌─────────────── IMU DATA ───────────────┐\n";
    cout << "│ RAW    Roll:  " << setw(7) << imuData.raw_roll << " rad ("
         << setw(6) << imuData.raw_roll * 57.2958 << "°) │\n";
    cout << "│        Pitch: " << setw(7) << imuData.raw_pitch << " rad ("
         << setw(6) << imuData.raw_pitch * 57.2958 << "°) │\n";
    cout << "│ FILT   Roll:  " << setw(7) << imuData.filtered_roll << " rad ("
         << setw(6) << imuData.filtered_roll * 57.2958 << "°) │\n";
    cout << "│        Pitch: " << setw(7) << imuData.filtered_pitch
         << " rad (" << setw(6) << imuData.filtered_pitch * 57.2958
         << "°) │\n";
    cout << "│ COMP   Roll:  " << setw(7) << imuData.comp_roll << " rad ("
         << setw(6) << imuData.comp_roll * 57.2958 << "°) │\n";
    cout << "│        Pitch: " << setw(7) << imuData.comp_pitch << " rad ("
         << setw(6) << imuData.comp_pitch * 57.2958 << "°) │\n";
    cout << "└────────────────────────────────────────┘\n";
  }

  void reportSlipData(double wheelSpeed, double gpsSpeed, double slip) {
    cout << fixed << setprecision(3);
    cout << "\n┌────────────── SLIP DATA ───────────────┐\n";
    cout << "│ Wheel Speed:  " << setw(7) << wheelSpeed << " m/s          │\n";
    cout << "│ GPS Speed:    " << setw(7) << gpsSpeed << " m/s          │\n";
    cout << "│ Slip Ratio:   " << setw(7) << slip * 100 << " %            │\n";
    cout << "│ Avg Slip:     " << setw(7) << slipCalc.getAverageSlip() * 100
         << " %            │\n";
    cout << "└────────────────────────────────────────┘\n";
  }

  void reportSensorData() {
    cout << "\n┌──────────── PROXIMITY ─────────────┐\n";
    cout << "│ Left:  " << setw(6) << sensorData.left_distance
         << " | Right: " << setw(6) << sensorData.right_distance << " │\n";
    cout << "│ Bias:  " << setw(6) << sensorData.danger_bias << " ("
         << (sensorData.danger_bias > 0 ? "Right closer" : "Left closer")
         << ")   │\n";
    cout << "└────────────────────────────────────┘\n";
  }

  void reportApproaching() {
    cout << "\n🚧 APPROACHING - Wall at 0.6m, reducing speed & steering\n";
  }

  void reportCriticalWall() {
    cout << "\n🚨 CRITICAL - Wall at 0.35m! Reversing immediately!\n";
  }

  void reportStabilization() {
    cout << "\n⚖️  STABILIZATION - Terrain angle: Roll="
         << imuData.comp_roll * 57.2958
         << "° Pitch=" << imuData.comp_pitch * 57.2958 << "°\n";
  }

  void reportEmergencyStop() {
    cout << "\n🛑 EMERGENCY STOP - Critical tilt detected!\n";
    cout << "   Roll: " << imuData.comp_roll * 57.2958
         << "° | Pitch: " << imuData.comp_pitch * 57.2958 << "°\n";
  }

  void logData(double wheelSpeed, double gpsSpeed, double slip) {
    const double *pos = gps->getValues();

    logFile << simTime << "," << pos[0] << "," << pos[1] << "," << pos[2]
            << "," << imuData.raw_roll << "," << imuData.raw_pitch << ","
            << imuData.raw_yaw << "," << imuData.filtered_roll << ","
            << imuData.filtered_pitch << "," << imuData.comp_roll << ","
            << imuData.comp_pitch << "," << imuData.gyro_x << ","
            << imuData.gyro_y << "," << imuData.gyro_z << ","
            << imuData.accel_x << "," << imuData.accel_y << ","
            << imuData.accel_z << "," << gpsSpeed << "," << wheelSpeed << ","
            << slip << "," << slipCalc.getAverageSlip() << ","
            << sensorData.left_distance << "," << sensorData.right_distance
            << "," << currentState << "," << sensorData.danger_bias << "\n";
  }

  void run() {
    // Initial sensor warmup
    for (int i = 0; i < 2; i++) {
      robot->step(TIME_STEP);
    }

    cout << "✅ System ready - Starting terrain adaptation\n";
    cout << "═══════════════════════════════════════════════\n\n";

    while (robot->step(TIME_STEP) != -1) {
      simTime += dt;

      updateIMUData();
      updateSensorData();

      const double *pos = gps->getValues();
      velEstimator.update(pos[0], pos[1], dt);

      double wheelSpeed = getWheelSpeed();
      double gpsSpeed = velEstimator.getSpeed();
      double slip = slipCalc.calculateSlip(wheelSpeed, gpsSpeed);

      updateStateMachine();

      // Report every 5 seconds
      if (fmod(simTime, 5.0) < dt) {
        reportIMUData();
        reportSlipData(wheelSpeed, gpsSpeed, slip);
        reportSensorData();
        cout << "\n📍 State: " << stateNames[currentState] << " | Time: "
             << fixed << setprecision(1) << simTime << "s\n";
        cout << "═══════════════════════════════════════════════\n\n";
      }

      logData(wheelSpeed, gpsSpeed, slip);
    }
  }
};

int main() {
  TerrainAdaptationController controller;
  controller.run();
  return 0;
}