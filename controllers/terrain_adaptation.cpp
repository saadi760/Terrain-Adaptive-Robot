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

#define TIME_STEP 64

using namespace webots;
using namespace std;

// ============================================================
//                 CONFIGURATION CONSTANTS
// ============================================================

// Physical constants
const double WHEEL_RADIUS = 0.045;  // meters
const double WHEEL_BASE = 0.12;     // distance between left and right wheels

// Speed parameters (rad/s)
const double BASE_SPEED = 12.0;      // Normal forward speed
const double TURN_SPEED = 7.0;       // Turning speed
const double REVERSE_SPEED = -8.0;   // Reverse speed
const double SLOW_SPEED = 6.0;       // Slow speed for rough terrain

// Obstacle detection thresholds
const double DETECT_DISTANCE = 700.0;  // Sensor value for 0.7m detection
const double AVOID_DISTANCE = 200.0;   // Sensor value for 0.2m avoidance

// Stabilization thresholds
const double MAX_SAFE_ROLL = 0.35;   // radians (~20 degrees)
const double MAX_SAFE_PITCH = 0.40;  // radians (~23 degrees)

// State machine states
enum RobotState {
  FORWARD,
  SLOW_FORWARD,
  STABILIZING,
  REVERSE,
  TURN_LEFT,
  TURN_RIGHT
};

// ============================================================
//              LOW-PASS FILTER CLASS
// ============================================================

/**
 * @brief Simple exponential smoothing filter
 * Reduces high-frequency noise while maintaining responsiveness
 */
class LowPassFilter {
private:
  double value;
  double alpha;  // Smoothing factor (0-1)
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
//           COMPLEMENTARY FILTER FOR IMU
// ============================================================

/**
 * @brief Fuses gyroscope and accelerometer data
 * Provides stable orientation estimates
 */
class ComplementaryFilter {
private:
  double roll, pitch;
  double gyroWeight;
  bool initialized;

public:
  ComplementaryFilter(double gyro_weight = 0.98) 
    : roll(0), pitch(0), gyroWeight(gyro_weight), initialized(false) {}
  
  void update(double accel_roll, double accel_pitch, 
              double gyro_x, double gyro_y, double dt) {
    if (!initialized) {
      roll = accel_roll;
      pitch = accel_pitch;
      initialized = true;
      return;
    }
    
    // Integrate gyroscope data
    roll += gyro_x * dt;
    pitch += gyro_y * dt;
    
    // Complementary fusion with accelerometer
    roll = gyroWeight * roll + (1 - gyroWeight) * accel_roll;
    pitch = gyroWeight * pitch + (1 - gyroWeight) * accel_pitch;
  }
  
  double getRoll() const { return roll; }
  double getPitch() const { return pitch; }
};

// ============================================================
//              GPS VELOCITY ESTIMATOR
// ============================================================

/**
 * @brief Calculates velocity from GPS position changes
 */
class VelocityEstimator {
private:
  double prev_x, prev_y;
  double vx, vy;
  LowPassFilter filter_vx, filter_vy;
  bool initialized;

public:
  VelocityEstimator() 
    : prev_x(0), prev_y(0), vx(0), vy(0), 
      filter_vx(0.25), filter_vy(0.25), initialized(false) {}
  
  void update(double x, double y, double dt) {
    if (!initialized || dt <= 0) {
      prev_x = x;
      prev_y = y;
      initialized = true;
      return;
    }
    
    // Calculate instantaneous velocity
    vx = (x - prev_x) / dt;
    vy = (y - prev_y) / dt;
    
    // Apply filtering
    vx = filter_vx.update(vx);
    vy = filter_vy.update(vy);
    
    prev_x = x;
    prev_y = y;
  }
  
  double getSpeed() const {
    return sqrt(vx * vx + vy * vy);
  }
  
  double getVX() const { return vx; }
  double getVY() const { return vy; }
};

// ============================================================
//              SLIP CALCULATOR
// ============================================================

/**
 * @brief Calculates wheel slip ratio
 * Slip = (expected_speed - actual_speed) / expected_speed
 */
class SlipCalculator {
private:
  deque<double> slipHistory;
  const size_t windowSize = 20;

public:
  double calculateSlip(double wheelSpeed, double gpsSpeed) {
    double slip = 0.0;
    
    if (wheelSpeed > 0.05) {  // Avoid division by zero
      slip = (wheelSpeed - gpsSpeed) / wheelSpeed;
      slip = max(0.0, min(1.0, slip));  // Clamp to [0, 1]
    }
    
    // Store in history
    slipHistory.push_back(slip);
    if (slipHistory.size() > windowSize) {
      slipHistory.pop_front();
    }
    
    return slip;
  }
  
  double getAverageSlip() const {
    if (slipHistory.empty()) return 0.0;
    return accumulate(slipHistory.begin(), slipHistory.end(), 0.0) 
           / slipHistory.size();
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
  
  // Motors and sensors
  Motor *motors[4];
  PositionSensor *positionSensors[4];
  InertialUnit *imu;
  GPS *gps;
  Gyro *gyro;
  Accelerometer *accel;
  DistanceSensor *dsLeft, *dsRight;
  
  // Filter and estimation objects
  LowPassFilter rollFilter, pitchFilter;
  ComplementaryFilter compFilter;
  VelocityEstimator velEstimator;
  SlipCalculator slipCalc;
  
  // State variables
  RobotState currentState;
  double stateTimer;
  vector<double> prevWheelAngles;
  
  // Data logging
  ofstream logFile;
  double simTime;
  
  // IMU data storage
  struct IMUData {
    double raw_roll, raw_pitch, raw_yaw;
    double filtered_roll, filtered_pitch;
    double comp_roll, comp_pitch;
    double gyro_x, gyro_y, gyro_z;
    double accel_x, accel_y, accel_z;
  } imuData;

public:
  TerrainAdaptationController() 
    : robot(new Robot()), 
      dt(TIME_STEP / 1000.0),
      rollFilter(0.2), 
      pitchFilter(0.2),
      compFilter(0.96),
      currentState(FORWARD),
      stateTimer(0),
      prevWheelAngles(4, 0.0),
      simTime(0) {
    
    initializeDevices();
    initializeDataLogging();
    printStartupMessage();
  }
  
  ~TerrainAdaptationController() {
    logFile.close();
    delete robot;
  }
  
  // ========================================================
  //              DEVICE INITIALIZATION
  // ========================================================
  
  void initializeDevices() {
    // Initialize motors and position sensors
    const char* motorNames[] = {"wheel1", "wheel2", "wheel3", "wheel4"};
    const char* psNames[] = {"ps1", "ps2", "ps3", "ps4"};
    
    for (int i = 0; i < 4; i++) {
      motors[i] = robot->getMotor(motorNames[i]);
      motors[i]->setPosition(INFINITY);  // Velocity control mode
      motors[i]->setVelocity(0);
      
      positionSensors[i] = robot->getPositionSensor(psNames[i]);
      positionSensors[i]->enable(TIME_STEP);
    }
    
    // Initialize IMU and navigation sensors
    imu = robot->getInertialUnit("imu");
    imu->enable(TIME_STEP);
    
    gps = robot->getGPS("gps");
    gps->enable(TIME_STEP);
    
    gyro = robot->getGyro("gyro");
    gyro->enable(TIME_STEP);
    
    accel = robot->getAccelerometer("accel");
    accel->enable(TIME_STEP);
    
    // Initialize distance sensors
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
    logFile << "ds_left,ds_right,state\n";
  }
  
  void printStartupMessage() {
    cout << "\n╔══════════════════════════════════════════════╗\n";
    cout << "║   TERRAIN ADAPTATION CONTROLLER v2.0        ║\n";
    cout << "║   University of Debrecen                     ║\n";
    cout << "║   Student: Saad Bin                          ║\n";
    cout << "╠══════════════════════════════════════════════╣\n";
    cout << "║  Features:                                   ║\n";
    cout << "║  • Raw & Filtered IMU Data                   ║\n";
    cout << "║  • Complementary Filter Fusion               ║\n";
    cout << "║  • Slip Ratio Calculation                    ║\n";
    cout << "║  • Obstacle Detection (0.7m)                 ║\n";
    cout << "║  • Obstacle Avoidance (0.2m)                 ║\n";
    cout << "║  • Terrain Stabilization                     ║\n";
    cout << "╠══════════════════════════════════════════════╣\n";
    cout << "║  Logging: terrain_adaptation_log.csv         ║\n";
    cout << "╚══════════════════════════════════════════════╝\n\n";
  }
  
  // ========================================================
  //              SENSOR DATA ACQUISITION
  // ========================================================
  
  void updateIMUData() {
    // Raw IMU data
    const double *rpy = imu->getRollPitchYaw();
    imuData.raw_roll = rpy[0];
    imuData.raw_pitch = rpy[1];
    imuData.raw_yaw = rpy[2];
    
    // Gyroscope data (angular velocities)
    const double *gyroVals = gyro->getValues();
    imuData.gyro_x = gyroVals[0];
    imuData.gyro_y = gyroVals[1];
    imuData.gyro_z = gyroVals[2];
    
    // Accelerometer data
    const double *accelVals = accel->getValues();
    imuData.accel_x = accelVals[0];
    imuData.accel_y = accelVals[1];
    imuData.accel_z = accelVals[2];
    
    // Low-pass filtered data
    imuData.filtered_roll = rollFilter.update(imuData.raw_roll);
    imuData.filtered_pitch = pitchFilter.update(imuData.raw_pitch);
    
    // Complementary filter fusion
    compFilter.update(imuData.raw_roll, imuData.raw_pitch,
                     imuData.gyro_x, imuData.gyro_y, dt);
    imuData.comp_roll = compFilter.getRoll();
    imuData.comp_pitch = compFilter.getPitch();
  }
  
  double getWheelSpeed() {
    double totalAngularVel = 0;
    
    for (int i = 0; i < 4; i++) {
      double currentAngle = positionSensors[i]->getValue();
      double angularVel = (currentAngle - prevWheelAngles[i]) / dt;
      prevWheelAngles[i] = currentAngle;
      totalAngularVel += fabs(angularVel);
    }
    
    totalAngularVel /= 4.0;  // Average
    return WHEEL_RADIUS * totalAngularVel;  // Linear speed
  }
  
  // ========================================================
  //              OBSTACLE DETECTION
  // ========================================================
  
  bool detectObstacle() {
    double leftDist = dsLeft->getValue();
    double rightDist = dsRight->getValue();
    
    return (leftDist < DETECT_DISTANCE || rightDist < DETECT_DISTANCE);
  }
  
  bool needsAvoidance() {
    double leftDist = dsLeft->getValue();
    double rightDist = dsRight->getValue();
    
    return (leftDist < AVOID_DISTANCE || rightDist < AVOID_DISTANCE);
  }
  
  // ========================================================
  //              STABILIZATION CHECK
  // ========================================================
  
  bool needsStabilization() {
    double roll = fabs(imuData.comp_roll);
    double pitch = fabs(imuData.comp_pitch);
    
    return (roll > MAX_SAFE_ROLL || pitch > MAX_SAFE_PITCH);
  }
  
  // ========================================================
  //              MOTION CONTROL
  // ========================================================
  
  void setWheelVelocities(double left, double right) {
    motors[0]->setVelocity(left);   // Front left
    motors[2]->setVelocity(left);   // Rear left
    motors[1]->setVelocity(right);  // Front right
    motors[3]->setVelocity(right);  // Rear right
  }
  
  void stopRobot() {
    setWheelVelocities(0, 0);
  }
  
  // ========================================================
  //              STATE MACHINE
  // ========================================================
  
  void updateStateMachine() {
    stateTimer += dt;
    
    // Check for critical stabilization need
    if (needsStabilization() && currentState != STABILIZING) {
      changeState(STABILIZING);
      reportStabilization();
      return;
    }
    
    // Check for obstacle avoidance
    if (needsAvoidance()) {
      handleObstacleAvoidance();
      return;
    }
    
    // State-specific behavior
    switch (currentState) {
      case FORWARD:
        setWheelVelocities(BASE_SPEED, BASE_SPEED);
        
        if (detectObstacle()) {
          reportObstacleDetection();
        }
        break;
        
      case SLOW_FORWARD:
        setWheelVelocities(SLOW_SPEED, SLOW_SPEED);
        
        if (stateTimer > 3.0 && !needsStabilization()) {
          changeState(FORWARD);
        }
        break;
        
      case STABILIZING:
        setWheelVelocities(SLOW_SPEED * 0.5, SLOW_SPEED * 0.5);
        
        if (stateTimer > 2.0 && !needsStabilization()) {
          changeState(SLOW_FORWARD);
        }
        break;
        
      case REVERSE:
        setWheelVelocities(REVERSE_SPEED, REVERSE_SPEED);
        
        if (stateTimer > 1.0) {
          // Decide turn direction based on sensor readings
          double leftDist = dsLeft->getValue();
          double rightDist = dsRight->getValue();
          
          changeState(leftDist > rightDist ? TURN_LEFT : TURN_RIGHT);
        }
        break;
        
      case TURN_LEFT:
        setWheelVelocities(-TURN_SPEED, TURN_SPEED);
        
        if (stateTimer > 1.2) {
          changeState(FORWARD);
        }
        break;
        
      case TURN_RIGHT:
        setWheelVelocities(TURN_SPEED, -TURN_SPEED);
        
        if (stateTimer > 1.2) {
          changeState(FORWARD);
        }
        break;
    }
  }
  
  void handleObstacleAvoidance() {
    double leftDist = dsLeft->getValue();
    double rightDist = dsRight->getValue();
    
    if (leftDist < AVOID_DISTANCE && rightDist < AVOID_DISTANCE) {
      changeState(REVERSE);
      reportObstacleAvoidance("BOTH");
    } else if (leftDist < AVOID_DISTANCE) {
      changeState(TURN_RIGHT);
      reportObstacleAvoidance("LEFT");
    } else if (rightDist < AVOID_DISTANCE) {
      changeState(TURN_LEFT);
      reportObstacleAvoidance("RIGHT");
    }
  }
  
  void changeState(RobotState newState) {
    currentState = newState;
    stateTimer = 0;
  }
  
  // ========================================================
  //              REPORTING FUNCTIONS
  // ========================================================
  
  void reportIMUData() {
    cout << fixed << setprecision(4);
    cout << "\n┌─────────────── IMU DATA ───────────────┐\n";
    cout << "│ RAW    Roll:  " << setw(8) << imuData.raw_roll 
         << " rad (" << setw(6) << imuData.raw_roll * 57.2958 << "°) │\n";
    cout << "│        Pitch: " << setw(8) << imuData.raw_pitch 
         << " rad (" << setw(6) << imuData.raw_pitch * 57.2958 << "°) │\n";
    cout << "│ FILT   Roll:  " << setw(8) << imuData.filtered_roll 
         << " rad (" << setw(6) << imuData.filtered_roll * 57.2958 << "°) │\n";
    cout << "│        Pitch: " << setw(8) << imuData.filtered_pitch 
         << " rad (" << setw(6) << imuData.filtered_pitch * 57.2958 << "°) │\n";
    cout << "│ COMP   Roll:  " << setw(8) << imuData.comp_roll 
         << " rad (" << setw(6) << imuData.comp_roll * 57.2958 << "°) │\n";
    cout << "│        Pitch: " << setw(8) << imuData.comp_pitch 
         << " rad (" << setw(6) << imuData.comp_pitch * 57.2958 << "°) │\n";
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
  
  void reportObstacleDetection() {
    cout << "\n⚠️  OBSTACLE DETECTED at 0.7m - Monitoring...\n";
  }
  
  void reportObstacleAvoidance(const string& side) {
    cout << "\n🚨 OBSTACLE AVOIDANCE - " << side 
         << " side at 0.2m - Taking evasive action!\n";
  }
  
  void reportStabilization() {
    cout << "\n⚖️  STABILIZATION MODE - Terrain angle exceeds safe limits\n";
    cout << "   Roll: " << imuData.comp_roll * 57.2958 << "° | "
         << "Pitch: " << imuData.comp_pitch * 57.2958 << "°\n";
  }
  
  // ========================================================
  //              DATA LOGGING
  // ========================================================
  
  void logData(double wheelSpeed, double gpsSpeed, double slip) {
    const double *pos = gps->getValues();
    double leftDist = dsLeft->getValue();
    double rightDist = dsRight->getValue();
    
    logFile << simTime << ","
            << pos[0] << "," << pos[1] << "," << pos[2] << ","
            << imuData.raw_roll << "," << imuData.raw_pitch << "," 
            << imuData.raw_yaw << ","
            << imuData.filtered_roll << "," << imuData.filtered_pitch << ","
            << imuData.comp_roll << "," << imuData.comp_pitch << ","
            << imuData.gyro_x << "," << imuData.gyro_y << "," 
            << imuData.gyro_z << ","
            << imuData.accel_x << "," << imuData.accel_y << "," 
            << imuData.accel_z << ","
            << gpsSpeed << "," << wheelSpeed << "," 
            << slip << "," << slipCalc.getAverageSlip() << ","
            << leftDist << "," << rightDist << "," 
            << currentState << "\n";
  }
  
  // ========================================================
  //              MAIN CONTROL LOOP
  // ========================================================
  
  void run() {
    while (robot->step(TIME_STEP) != -1) {
      simTime += dt;
      
      // Update all sensor data
      updateIMUData();
      
      const double *pos = gps->getValues();
      velEstimator.update(pos[0], pos[1], dt);
      
      double wheelSpeed = getWheelSpeed();
      double gpsSpeed = velEstimator.getSpeed();
      double slip = slipCalc.calculateSlip(wheelSpeed, gpsSpeed);
      
      // Run state machine
      updateStateMachine();
      
      // Periodic reporting (every 5 seconds)
      if (fmod(simTime, 5.0) < dt) {
        reportIMUData();
        reportSlipData(wheelSpeed, gpsSpeed, slip);
      }
      
      // Log data every cycle
      logData(wheelSpeed, gpsSpeed, slip);
    }
  }
};

// ============================================================
//                    MAIN FUNCTION
// ============================================================

int main() {
  TerrainAdaptationController controller;
  controller.run();
  return 0;
}